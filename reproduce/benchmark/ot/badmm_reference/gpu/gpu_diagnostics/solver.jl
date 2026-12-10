
include(joinpath(@__DIR__,"../gpu_optimized/solver.jl"))
struct GPUDiagnostics{M}
 V::M; T::M; W::M; E::M; G::M; B1::M; B2::M; A::M; B::M; dual::M
end
GPUDiagnostics(L)=GPUDiagnostics((CUDA.zeros(Float64,L,L) for _=1:10)...)
# Stable two-pass weighted log-sum-exp, same summation order and guarded tail.
function weighted_kernel!(out,costout,input,costin,bounds,L,scale,tau,stage,epsilon)
 idx=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if idx<=L*L
  p=mod(idx-1,L)+1;line=div(idx-1,L)+1;M=-Inf;largest=0.
  for q=1:L
   @inbounds u=stage==1 ? input[q,line] : input[line,q]
   if isfinite(u);largest=max(largest,abs(u));end
   M=max(M,u-tau*((p-q)^2/scale))
  end
  value=-Inf;weighted=0.;tail=0.
  if isfinite(M)
   window=epsilon>0 ? log(2L/epsilon) : Inf
   guard=128eps(Float64)*(1+largest+tau);acc=0.;val=0.;omitted=0
   for q=1:L
    @inbounds u=stage==1 ? input[q,line] : input[line,q]
    c=(p-q)^2/scale;ex=u-tau*c
    if ex+guard<M-window;omitted+=1
    else
     v=exp(ex-M);acc+=v
     @inbounds val+=v*(stage==1 ? c : costin[line,q]+c)
    end
   end
   value=M+log(acc);weighted=val/acc;tail=log1p(omitted*exp(-window)/acc)
  end
  @inbounds bounds[idx]=tail
  @inbounds if stage==1;out[p,line]=value;costout[p,line]=weighted
  else;out[line,p]=value;costout[line,p]=weighted;end
 end
 return
end
function gpu_weighted_scan!(w,arg,src,dest,L,scale,tau;epsilon=1e-8)
 fill!(w.V,-Inf);w.V[CuArray(src)]=CuArray(arg)
 @cuda threads=128 blocks=cld(L*L,128) weighted_kernel!(w.T,w.E,w.V,w.G,w.B1,L,scale,tau,1,epsilon)
 @cuda threads=128 blocks=cld(L*L,128) weighted_kernel!(w.W,w.G,w.T,w.E,w.B2,L,scale,tau,2,epsilon)
 logs=Array(w.W);costs=Array(w.G);tail=maximum(w.B1)+maximum(w.B2)
 (;logmass=logs[dest],conditional_cost=costs[dest],tail_bound=tail)
end
# One block per (source second coordinate,target first coordinate). Sort in
# shared memory; stable suffix Welford moments; no L^4 plan or L^3 workspace.
function dual_kernel!(out,A,B,L,scale,N)
 t=threadIdx().x;x=mod(blockIdx().x-1,L)+1;l=div(blockIdx().x-1,L)+1
 vals=CuStaticSharedArray(Float64,512);mu=CuStaticSharedArray(Float64,512)
 m2=CuStaticSharedArray(Float64,512);sums=CuStaticSharedArray(Float64,256)
 i=t
 while i<=N
  @inbounds vals[i]=i<=L ? A[i,x]-(i-l)^2/scale : -Inf
  i+=256
 end
 sync_threads()
 width=2
 while width<=N
  stride=width÷2
  while stride>0
   i=t
   while i<=N
    other=xor(i-1,stride)+1
    if other>i
     @inbounds a=vals[i];@inbounds b=vals[other]
     ascending=((i-1)&width)==0
     if (ascending && a>b)||(!ascending && a<b)
      @inbounds vals[i]=b;@inbounds vals[other]=a
     end
    end
    i+=256
   end
   sync_threads();stride÷=2
  end
  width*=2
 end
 if t==1
  mean=0.;ss=0.;count=0
  for h=N:-1:1
   @inbounds v=vals[h]
   if isfinite(v)
    count+=1;delta=v-mean;mean+=delta/count;ss+=delta*(v-mean)
   end
   @inbounds mu[h]=mean;@inbounds m2[h]=ss
  end
 end
 sync_threads();total=0.;j=t
 while j<=L
  @inbounds b=B[l,j]
  if isfinite(b)
   shift=b-(x-j)^2/scale;lo=1;hi=N+1
   while lo<hi
    mid=(lo+hi)÷2
    @inbounds v=vals[mid]
    if v<=-shift;lo=mid+1;else;hi=mid;end
   end
   if lo<=N
    @inbounds total+=m2[lo]+(N-lo+1)*(mu[lo]+shift)^2
   end
  end
  j+=256
 end
 @inbounds sums[t]=total
 sync_threads();stride=128
 while stride>0
  if t<=stride;@inbounds sums[t]+=sums[t+stride];end
  sync_threads();stride÷=2
 end
 if t==1;@inbounds out[blockIdx().x]=sums[1];end
 return
end
function gpu_dual_structured(k,p,cd,w)
 L=k.cost.nx;@assert L<=512
 fill!(w.A,-Inf);fill!(w.B,-Inf)
 w.A[CuArray(k.cost.rows)]=CuArray(k.alpha);w.B[CuArray(k.cost.cols)]=CuArray(k.beta)
 scale=round(Int,1/k.cost.Dx[1,2]);N=nextpow(2,L)
 @cuda threads=256 blocks=L*L dual_kernel!(w.dual,w.A,w.B,L,scale,N)
 sqrt(sum(w.dual))/cd
end
function gpu_pg_structured(k,p,w)
 L=k.cost.nx;scale=round(Int,1/k.cost.Dx[1,2])
 a=gpu_weighted_scan!(w,k.lb,k.cost.cols,k.cost.rows,L,scale,k.tau;epsilon=0.)
 mass=exp.(k.la.+a.logmass);obj=dot(mass,a.conditional_cost)
 c=gpu_weighted_scan!(w,k.la,k.cost.rows,k.cost.cols,L,scale,k.tau;epsilon=0.)
 cols=exp.(k.lb.+c.logmass)
 ep=sqrt(sum(abs2,mass.-p.a)+sum(abs2,cols.-p.b))/(1+norm(vcat(p.a,p.b)))
 shift=k.beta[end];dual=dot(p.a,k.alpha.+shift)+dot(p.b,k.beta.-shift)
 (;eta_p=ep,eta_g=abs(obj-dual)/(1+abs(obj)+abs(dual)),primal_objective=obj,dual_objective=dual)
end
# Reuse exact interval arithmetic and dispatch logic, replacing only kernels.
gate_text=read(joinpath(LOWMEM_ROOT,"screen/gate.jl"),String)
cheap_text="function gpu_cheap_pg("*first(split(last(split(gate_text,"function cheap_pg(")),"\nfunction interval_branch("))
cheap_text=replace(cheap_text,"weighted_scan!("=>"gpu_weighted_scan!(")
include_string(Main,cheap_text,(@__FILE__)*":cheap")
full_text="function gpu_full_gate("*first(split(last(split(gate_text,"function full_gate(")),"\nfunction screened_gate("))
full_text=replace(full_text,"k,p,cd;hint"=>"k,p,cd,cw;hint","pg_structured(k,p)"=>"gpu_pg_structured(k,p,cw)","dual_structured(k,p,cd)"=>"gpu_dual_structured(k,p,cd,cw)")
include_string(Main,full_text,(@__FILE__)*":full")
dual_text=read(joinpath(LOWMEM_ROOT,"dual_screen/dual_gate.jl"),String)
dual_text="function gpu_dual_screen_gate("*last(split(dual_text,"function dual_screen_gate("))
dual_text=replace(dual_text,"cheap_pg("=>"gpu_cheap_pg(","dual_structured(k,p,cd)"=>"gpu_dual_structured(k,p,cd,cw)","full_gate(k,p,cd;"=>"gpu_full_gate(k,p,cd,cw;")
include_string(Main,dual_text,(@__FILE__)*":gate")
diag_loop=replace_once(opt_loop,"function run_gpu_opt(","function run_gpu_diag(")
diag_loop=replace_once(diag_loop,"GateWork(L)","GPUDiagnostics(L)")
diag_loop=replace_once(diag_loop,"dual_screen_gate(k,p,cd,w,cw)","gpu_dual_screen_gate(k,p,cd,w,cw)")
include_string(Main,diag_loop,joinpath(@__DIR__,"generated_loop.jl"))
