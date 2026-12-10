
include("structured_dependencies.jl")
if !isdefined(Main,:SharedPolicy);include("SharedPolicy.jl");end
struct StructuredFactory{I}
 input::I;L::Int
end
mutable struct StructuredBackend{K,P,W,F,D,Q}
 k::K;problem::P;cache::W;work::F;diagnostics::D;policy::Q;cd::Float64
 epoch::Int;cached_epoch::Int;cached_pg::Any;cached_dual::Float64
end
function SharedPolicy.init_backend(f::StructuredFactory,p)
 problem,k,cd,pd,w=structured_setup(f.input,f.L)
 SharedPolicy.initialize_state!(k,problem.a,problem.b,p)
 StructuredBackend(k,problem,w,FastGPUWork(k;mixed=p.mixed),FastDiagnostics(f.L),p,cd,0,-1,nothing,NaN)
end
function policy_structured_lse!(out,input,bounds,M,largest,D,L,tau,stage,mixed,epsilon)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=L*L
  p=mod(i-1,L)+1;line=div(i-1,L)+1
  @inbounds m=M[p,line];big=largest[line]
  value=-Inf;tail=0.
  if isfinite(m)
   guard=128eps(Float64)*(1+big+tau);window=epsilon>0 ? log(2L/epsilon) : Inf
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
function policy_structured_apply!(f,L,scale,tau,epsilon)
 q=f.q;g=q.g;t=f.t
 transform_max!(t,g.V,L,scale,tau,1)
 @cuda threads=128 blocks=cld(L*L,128) policy_structured_lse!(g.T,g.V,q.b1,t.M,t.largest,t.D,L,tau,1,f.mixed,epsilon)
 transform_max!(t,g.T,L,scale,tau,2)
 @cuda threads=128 blocks=cld(L*L,128) policy_structured_lse!(g.W,g.T,q.b2,t.M,t.largest,t.D,L,tau,2,f.mixed,epsilon)
end
function structured_policy_step!(k,f,w,epsilon)
 q=f.q;g=q.g;k.tau+=1/k.rho;L=k.cost.nx;scale=round(Int,1/k.cost.Dx[1,2])
 @cuda threads=128 blocks=cld(L*L,128) cost_kernel!(f.t.D,f.t.C,L,scale,k.tau)
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.cols),128) scatter_sum!(g.V,g.lb,g.ell,g.cols,length(g.cols))
 policy_structured_apply!(f,L,scale,k.tau,epsilon)
 @cuda threads=128 blocks=cld(length(g.rows),128) row_update!(g.la,g.alpha,g.loga,g.W,g.rows,k.rho,length(g.rows))
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.rows),128) scatter_kernel!(g.V,g.la,g.rows,length(g.rows))
 policy_structured_apply!(f,L,scale,k.tau,epsilon)
 @cuda threads=128 blocks=cld(length(g.cols),128) col_update!(g.lb,g.beta,g.ell,g.logb,g.W,g.cols,k.rho,k.s,length(g.cols))
 @cuda threads=256 blocks=1 ell_max!(q.maxell,g.ell,length(g.cols))
 @cuda threads=128 blocks=cld(length(g.cols),128) ell_normalize!(g.ell,q.maxell,length(g.cols))
 w.tau=k.tau;w.scale=scale
 nothing
end
function SharedPolicy.step_backend!(x::StructuredBackend)
 structured_policy_step!(x.k,x.work,x.cache,x.policy.tail_budget)
 x.epoch+=1;x.cached_epoch=-1;x.cached_dual=NaN;nothing
end
function SharedPolicy.sync_backend!(x::StructuredBackend)
 opt_sync!(x.k,x.work.q,x.cache)
end
SharedPolicy.pg_bounds(x::StructuredBackend)=gpu_cheap_pg(x.k,x.problem,x.cache,x.diagnostics)
function SharedPolicy.dual_bounds(x::StructuredBackend)
 d=cheap_dual_bounds(x.k,x.cd,x.cache.scale);d.lo,d.hi
end
function SharedPolicy.exact_pg(x::StructuredBackend)
 if x.cached_epoch!=x.epoch
  x.cached_pg=gpu_pg_structured(x.k,x.problem,x.diagnostics);x.cached_epoch=x.epoch
 end
 x.cached_pg
end
function SharedPolicy.exact_dual(x::StructuredBackend)
 if isnan(x.cached_dual);x.cached_dual=gpu_dual_structured(x.k,x.problem,x.cd,x.diagnostics);end
 x.cached_dual
end
function SharedPolicy.set_rho!(x::StructuredBackend,r)
 if r!=x.k.rho
  SeparableKernel.change_rho!(x.k,r);copyto!(x.work.q.g.ell,x.k.ell)
 end
end
SharedPolicy.get_rho(x::StructuredBackend)=x.k.rho
function SharedPolicy.return_point(x::StructuredBackend)
 k=x.k
 (;la=copy(k.la),lb=copy(k.lb),ell=copy(k.ell),alpha=copy(k.alpha),beta=copy(k.beta),tau=k.tau,rho=k.rho,s=k.s)
end
