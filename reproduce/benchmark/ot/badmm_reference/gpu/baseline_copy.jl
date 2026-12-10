module GeneralBADMM
using CUDA, LinearAlgebra
CUDA.allowscalar(false)

# General-C contract: the numerical entry receives only a, b, C. No geometry,
# separability, distance transform, support screening or cost reconstruction.
# Both orientations of the given FP64 matrix are resident for coalesced scans.
mutable struct State{M,V}
 C::M; Ct::M
 a::V; b::V; la::V; lb::V; ell::V; alpha::V; beta::V; loga::V; logb::V
 arg::V; rowout::V; colout::V; rowcost::V; colcost::V; dualpart::V; scratch::V
 tau::Float64; rho::Float64; s::Float64; cd::Float64; pd::Float64
end

function State(a::Vector{Float64},b::Vector{Float64},C::Matrix{Float64};rho=.1,s=1.5)
 @assert size(C)==(length(a),length(b)) && all(isfinite,C)
 @assert all(>(0),a) && all(>(0),b) && abs(sum(a)-1)<1e-12 && abs(sum(b)-1)<1e-12
 m,n=size(C); dC=CuArray(C); dCt=permutedims(dC)
 da,db=CuArray(a),CuArray(b);la,lb=CuArray(log.(a)),CuArray(log.(b))
 State(dC,dCt,da,db,la,lb,CUDA.zeros(Float64,n),CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),copy(la),copy(lb),
  CUDA.zeros(Float64,n),CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),CUDA.zeros(Float64,n),CUDA.zeros(Float64,1),
  0.,rho,s,1+norm(C),1+norm(vcat(a,b)))
end

# Matrix columns are contiguous. Each block performs a stable full logsumexp;
# every cost entry participates. FP32 exp is used only in update mode.
function lse_kernel!(out,moment,dualpart,C,input,al,be,tau,nin,mixed,mode)
 j=blockIdx().x;t=threadIdx().x
 sm=CuStaticSharedArray(Float64,256); ss=CuStaticSharedArray(Float64,256)
 sc=CuStaticSharedArray(Float64,256);sd=CuStaticSharedArray(Float64,256)
 mx=-Inf;dn=0.;i=t
 while i<=nin
  @inbounds c=C[i,j];v=input[i]-tau*c
  mx=max(mx,v)
  if mode==2;@inbounds u=max(al[i]+be[j]-c,0.);dn+=u*u;end
  i+=256
 end
 @inbounds sm[t]=mx;sd[t]=dn
 sync_threads();stride=128
 while stride>0
  if t<=stride;@inbounds sm[t]=max(sm[t],sm[t+stride]);sd[t]+=sd[t+stride];end
  sync_threads();stride÷=2
 end
 @inbounds mx=sm[1]
 acc=0.;cost=0.;i=t
 while i<=nin
  @inbounds c=C[i,j];v=input[i]-tau*c-mx
  e=mixed ? Float64(exp(Float32(v))) : exp(v)
  acc+=e
  if mode==1;cost+=e*c;end
  i+=256
 end
 @inbounds ss[t]=acc;sc[t]=cost
 sync_threads();stride=128
 while stride>0
  if t<=stride;@inbounds ss[t]+=ss[t+stride];sc[t]+=sc[t+stride];end
  sync_threads();stride÷=2
 end
 if t==1
  @inbounds out[j]=mx+log(ss[1])
  if mode==1;@inbounds moment[j]=sc[1]/ss[1];end
  if mode==2;@inbounds dualpart[j]=sd[1];end
 end
 return
end
function ellmax!(dest,ell,n)
 t=threadIdx().x;sm=CuStaticSharedArray(Float64,256);v=-Inf;i=t
 while i<=n;@inbounds v=max(v,ell[i]);i+=256;end
 @inbounds sm[t]=v
 sync_threads();stride=128
 while stride>0
  if t<=stride;@inbounds sm[t]=max(sm[t],sm[t+stride]);end
  sync_threads();stride÷=2
 end
 if t==1;@inbounds dest[1]=sm[1];end
 return
end
function subtractmax!(ell,v,n)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=n;@inbounds ell[i]-=v[1];end
 return
end
function step!(k;mixed=true)
 m,n=size(k.C);k.tau+=1/k.rho
 k.arg .= k.lb .+ k.ell
 @cuda threads=256 blocks=m lse_kernel!(k.rowout,k.rowcost,k.dualpart,k.Ct,k.arg,k.alpha,k.beta,k.tau,n,mixed,0)
 k.alpha .= k.rho .* ((k.loga .- k.rowout) .- k.la)
 k.la .= k.loga .- k.rowout
 @cuda threads=256 blocks=n lse_kernel!(k.colout,k.colcost,k.dualpart,k.C,k.la,k.alpha,k.beta,k.tau,m,mixed,0)
 k.beta .= k.rho .* ((k.logb .- k.colout) .- k.lb)
 k.ell .= (1-k.s) .* k.ell .+ k.s .* ((k.logb .- k.colout) .- k.lb)
 k.lb .= k.logb .- k.colout
 @cuda threads=256 blocks=1 ellmax!(k.scratch,k.ell,n)
 @cuda threads=256 blocks=cld(n,256) subtractmax!(k.ell,k.scratch,n)
 nothing
end
function metrics(k)
 m,n=size(k.C)
 @cuda threads=256 blocks=m lse_kernel!(k.rowout,k.rowcost,k.dualpart,k.Ct,k.lb,k.alpha,k.beta,k.tau,n,false,1)
 @cuda threads=256 blocks=n lse_kernel!(k.colout,k.colcost,k.dualpart,k.C,k.la,k.alpha,k.beta,k.tau,m,false,2)
 # Only O(m+n) vectors reach the host; every reduction/exp above is FP64.
 la,lb=Array(k.la),Array(k.lb);al,be=Array(k.alpha),Array(k.beta)
 rows=exp.(la.+Array(k.rowout));cols=exp.(lb.+Array(k.colout))
 a,b=Array(k.a),Array(k.b);po=dot(rows,Array(k.rowcost))
 shift=be[end];du=dot(a,al.+shift)+dot(b,be.-shift)
 ep=hypot(norm(rows.-a),norm(cols.-b))/k.pd
 ed=sqrt(sum(k.dualpart))/k.cd;eg=abs(po-du)/(1+abs(po)+abs(du))
 (;eta_p=ep,eta_d=ed,eta_g=eg,emax=max(ep,ed,eg),primal_objective=po,dual_objective=du)
end
function change_rho!(k,d)
 opt=max(d.eta_d,d.eta_g);old=k.rho
 new=d.eta_p>5opt ? min(.3,1.2old) : d.eta_p<opt/5 ? max(.003,old/1.2) : old
 if new!=old;k.ell .*= old/new;k.rho=new;end
end
function point(k)
 (;la=Array(k.la),lb=Array(k.lb),ell=Array(k.ell),alpha=Array(k.alpha),beta=Array(k.beta),tau=k.tau,rho=k.rho,s=k.s)
end
function solve(a,b,C;mixed=true,maxit=1000000000,limit=3600.,tol=1e-5,period=5)
 start=time_ns();k=State(a,b,C);CUDA.synchronize();setup=(time_ns()-start)/1e9
 updates=0.;checks=0.;hist=NamedTuple[];status="iteration_limit";d=nothing;it=0
 for iter=1:maxit
  t=time_ns();step!(k;mixed);CUDA.synchronize();updates+=(time_ns()-t)/1e9;it=iter
  if iter==1 || iter%period==0 || iter==maxit
   t=time_ns();d=metrics(k);checks+=(time_ns()-t)/1e9
   push!(hist,(;iteration=iter,rho=k.rho,elapsed=(time_ns()-start)/1e9,d...))
   if !isfinite(d.emax);status="nonfinite";break;end
   if d.emax<=tol;status="converged";break;end
   if (time_ns()-start)/1e9>=limit;status="time_limit";break;end
   if iter%period==0;change_rho!(k,d);end
  end
 end
 pt=point(k);CUDA.synchronize()
 (;point=pt,hist,iterations=it,status,main_seconds=(time_ns()-start)/1e9,setup_seconds=setup,
   update_seconds=updates,check_seconds=checks,internal_metrics=d)
end

# Independent original-point audit, direct FP64 scalar accumulation, no CUDA
# kernel, logsumexp workspace, geometry, or internal residual reused.
function audit(pt,a,b,C)
 m,n=size(C);rr=zeros(m);cc=zeros(n);po=0.;dn=0.
 @inbounds for j=1:n,i=1:m
  cij=C[i,j];p=exp(pt.la[i]+pt.lb[j]-pt.tau*cij)
  rr[i]+=p;cc[j]+=p;po+=cij*p
  v=max(pt.alpha[i]+pt.beta[j]-cij,0.);dn+=v*v
 end
 shift=pt.beta[end];du=dot(a,pt.alpha.+shift)+dot(b,pt.beta.-shift)
 ep=hypot(norm(rr.-a),norm(cc.-b))/(1+norm(vcat(a,b)))
 ed=sqrt(dn)/(1+norm(C));eg=abs(po-du)/(1+abs(po)+abs(du))
 (;eta_p=ep,eta_d=ed,eta_g=eg,emax=max(ep,ed,eg),primal_objective=po,dual_objective=du)
end
end
