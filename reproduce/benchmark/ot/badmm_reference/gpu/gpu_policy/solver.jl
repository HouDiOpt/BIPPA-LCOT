
source_root=get(ENV,"OT_GPU_SOURCE_ROOT",normpath(joinpath(@__DIR__,"..")))
include(joinpath(source_root,"dynamic_shared_memory","solver.jl"))

# Felzenszwalb-Huttenlocher lower-envelope transform, already used in the
# frozen CPU solver. One GPU thread per line; O(L^2) maxima instead of L^3.
# The envelope is only a stabilizing shift. The complete original sum is
# still evaluated (with the same optional guarded 1e-12 omitted tail).
function dtmax_kernel!(M,largest,input,ids,cross,L,scale,tau,stage)
 line=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if line<=L
  k=0;big=0.;weight=tau/scale
  for q=1:L
   @inbounds u=stage==1 ? input[q,line] : input[line,q]
   if !isfinite(u);continue;end
   big=max(big,abs(u))
   if k==0
    k=1;@inbounds ids[line,k]=q;@inbounds cross[line,k]=-Inf
    continue
   end
   @inbounds r=ids[line,k]
   @inbounds ur=stage==1 ? input[r,line] : input[line,r]
   z=(-u+ur+weight*(q*q-r*r))/(2weight*(q-r))
   while k>1 && z<=cross[line,k]
    k-=1;@inbounds r=ids[line,k]
    @inbounds ur=stage==1 ? input[r,line] : input[line,r]
    z=(-u+ur+weight*(q*q-r*r))/(2weight*(q-r))
   end
   k+=1;@inbounds ids[line,k]=q;@inbounds cross[line,k]=z
  end
  j=1
  for p=1:L
   value=-Inf
   if k>0
    while j<k && cross[line,j+1]<p;j+=1;end
    @inbounds r=ids[line,j]
    @inbounds u=stage==1 ? input[r,line] : input[line,r]
    value=u-tau*((p-r)^2/scale)
   end
   @inbounds M[p,line]=value
  end
  @inbounds largest[line]=big
 end
 return
end
function cost_kernel!(D,C,L,scale,tau)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=L*L
  p=mod(i-1,L)+1;q=div(i-1,L)+1
  c=(p-q)^2/scale
  @inbounds D[p,q]=tau*c
  @inbounds C[p,q]=c
 end
 return
end
function fast_lse_kernel!(out,input,bounds,M,largest,D,L,tau,stage,mixed)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=L*L
  p=mod(i-1,L)+1;line=div(i-1,L)+1
  @inbounds m=M[p,line];big=largest[line]
  value=-Inf;tail=0.
  if isfinite(m)
   guard=128eps(Float64)*(1+big+tau);window=log(2L/1e-12)
   threshold=m-window;acc=0.;omitted=0
   for q=1:L
    @inbounds u=stage==1 ? input[q,line] : input[line,q]
    @inbounds v=u-D[p,q]
    if v+guard<threshold;omitted+=1
    else;acc+=mixed ? Float64(exp(Float32(v-m))) : exp(v-m);end
   end
   value=m+log(acc);tail=log1p(omitted*exp(-window)/acc)
  end
  @inbounds bounds[i]=tail
  @inbounds if stage==1;out[p,line]=value;else;out[line,p]=value;end
 end
 return
end
function fast_weighted_kernel!(out,costout,input,costin,bounds,M,largest,D,C,L,tau,stage,epsilon)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=L*L
  p=mod(i-1,L)+1;line=div(i-1,L)+1
  @inbounds m=M[p,line];big=largest[line]
  value=-Inf;weighted=0.;tail=0.
  if isfinite(m)
   window=epsilon>0 ? log(2L/epsilon) : Inf
   guard=128eps(Float64)*(1+big+tau);acc=0.;val=0.;omitted=0
   for q=1:L
    @inbounds u=stage==1 ? input[q,line] : input[line,q]
    @inbounds ex=u-D[p,q];c=C[p,q]
    if ex+guard<m-window;omitted+=1
    else
     e=exp(ex-m);acc+=e
     @inbounds val+=e*(stage==1 ? c : costin[line,q]+c)
    end
   end
   value=m+log(acc);weighted=val/acc;tail=log1p(omitted*exp(-window)/acc)
  end
  @inbounds bounds[i]=tail
  @inbounds if stage==1;out[p,line]=value;costout[p,line]=weighted
  else;out[line,p]=value;costout[line,p]=weighted;end
 end
 return
end
struct TransformWork{M,I,V}
 M::M;D::M;C::M;cross::M;ids::I;largest::V
end
TransformWork(L)=TransformWork((CUDA.zeros(Float64,L,L) for _=1:4)...,
 CUDA.zeros(Int32,L,L),CUDA.zeros(Float64,L))
struct FastGPUWork{Q,T}
 q::Q;t::T;mixed::Bool
end
FastGPUWork(k;mixed=false)=FastGPUWork(OptGPUWork(k),TransformWork(k.cost.nx),mixed)
function transform_max!(t,input,L,scale,tau,stage)
 @cuda threads=128 blocks=cld(L,128) dtmax_kernel!(t.M,t.largest,input,t.ids,t.cross,L,scale,tau,stage)
end
function fast_apply!(f,L,scale,tau)
 q=f.q;g=q.g;t=f.t
 transform_max!(t,g.V,L,scale,tau,1)
 @cuda threads=128 blocks=cld(L*L,128) fast_lse_kernel!(g.T,g.V,q.b1,t.M,t.largest,t.D,L,tau,1,f.mixed)
 transform_max!(t,g.T,L,scale,tau,2)
 @cuda threads=128 blocks=cld(L*L,128) fast_lse_kernel!(g.W,g.T,q.b2,t.M,t.largest,t.D,L,tau,2,f.mixed)
end
function fast_step!(k,f,w)
 q=f.q;g=q.g;k.tau+=1/k.rho;L=k.cost.nx;scale=round(Int,1/k.cost.Dx[1,2])
 @cuda threads=128 blocks=cld(L*L,128) cost_kernel!(f.t.D,f.t.C,L,scale,k.tau)
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.cols),128) scatter_sum!(g.V,g.lb,g.ell,g.cols,length(g.cols))
 fast_apply!(f,L,scale,k.tau)
 @cuda threads=128 blocks=cld(length(g.rows),128) row_update!(g.la,g.alpha,g.loga,g.W,g.rows,k.rho,length(g.rows))
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.rows),128) scatter_kernel!(g.V,g.la,g.rows,length(g.rows))
 fast_apply!(f,L,scale,k.tau)
 @cuda threads=128 blocks=cld(length(g.cols),128) col_update!(g.lb,g.beta,g.ell,g.logb,g.W,g.cols,k.rho,k.s,length(g.cols))
 @cuda threads=256 blocks=1 ell_max!(q.maxell,g.ell,length(g.cols))
 @cuda threads=128 blocks=cld(length(g.cols),128) ell_normalize!(g.ell,q.maxell,length(g.cols))
 w.tau=k.tau;w.scale=scale
 nothing
end
struct FastDiagnostics{G,T}
 g::G;t::T
end
FastDiagnostics(L)=FastDiagnostics(GPUDiagnostics(L),TransformWork(L))
function gpu_weighted_scan!(f::FastDiagnostics,arg,src,dest,L,scale,tau;epsilon=1e-8)
 w=f.g;t=f.t
 fill!(w.V,-Inf);w.V[CuArray(src)]=CuArray(arg)
 @cuda threads=128 blocks=cld(L*L,128) cost_kernel!(t.D,t.C,L,scale,tau)
 transform_max!(t,w.V,L,scale,tau,1)
 @cuda threads=128 blocks=cld(L*L,128) fast_weighted_kernel!(w.T,w.E,w.V,w.G,w.B1,t.M,t.largest,t.D,t.C,L,tau,1,epsilon)
 transform_max!(t,w.T,L,scale,tau,2)
 @cuda threads=128 blocks=cld(L*L,128) fast_weighted_kernel!(w.W,w.G,w.T,w.E,w.B2,t.M,t.largest,t.D,t.C,L,tau,2,epsilon)
 logs=Array(w.W);costs=Array(w.G);tail=maximum(w.B1)+maximum(w.B2)
 (;logmass=logs[dest],conditional_cost=costs[dest],tail_bound=tail)
end
gpu_dual_structured(k,p,cd,w::FastDiagnostics)=gpu_dual_structured(k,p,cd,w.g)
fast_loop=replace_once(diag_loop,"function run_gpu_diag(","function run_gpu_fast(")
fast_loop=replace_once(fast_loop,";oracle=nothing,maxit=20000",";oracle=nothing,mixed=false,maxit=20000")
fast_loop=replace_once(fast_loop,"qwork=OptGPUWork(k)","qwork=FastGPUWork(k;mixed)")
fast_loop=replace_once(fast_loop,"GPUDiagnostics(L)","FastDiagnostics(L)")
fast_loop=replace_once(fast_loop,"opt_step!(k,qwork,w)","fast_step!(k,qwork,w)")
fast_loop=replace_once(fast_loop,"opt_sync!(k,qwork,w)","opt_sync!(k,qwork.q,w)")
fast_loop=replace_once(fast_loop,"copyto!(qwork.g.ell,k.ell)","copyto!(qwork.q.g.ell,k.ell)")
include_string(Main,fast_loop,joinpath(@__DIR__,"generated_fast_loop.jl"))
