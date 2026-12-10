if !isdefined(Main,:GeneralBADMM);include("accelerated.jl");end
if !isdefined(Main,:SharedPolicy);include("SharedPolicy.jl");end
include("native_row.jl")
struct GeneralFactory
 a::Vector{Float64};b::Vector{Float64};C::Matrix{Float64};update::Symbol;checker::Symbol
end
GeneralFactory(a,b,C)=GeneralFactory(a,b,C,:launch,:fused)
mutable struct GeneralBackend{K,W,P}
 k::K;w::W;p::P;update::Symbol;checker::Symbol;epoch::Int;cached_epoch::Int;cached_pg::Any;cached_dual::Float64
end
function SharedPolicy.init_backend(f::GeneralFactory,p)
 f.update==:native && @assert f.checker==:fused
 k=f.update==:native ? native_state(f.a,f.b,f.C;rho=p.rho0,s=p.s) : GeneralBADMM.State(f.a,f.b,f.C;rho=p.rho0,s=p.s)
 SharedPolicy.initialize_state!(k,f.a,f.b,p)
 GeneralBackend(k,AccelWork(f.a,f.b;epsilon=p.tail_budget),p,f.update,f.checker,0,-1,nothing,NaN)
end
function SharedPolicy.step_backend!(x::GeneralBackend)
 if x.update==:native;native_matrix_step!(x.k,x.w;mixed=x.p.mixed,tail=x.p.tail_budget>0)
 elseif x.update==:launch;fused_update_step!(x.k,x.w;mixed=x.p.mixed,tail=x.p.tail_budget>0)
 elseif x.p.tail_budget>0;tail_step!(x.k,x.w;mixed=x.p.mixed)
 else;GeneralBADMM.step!(x.k;mixed=x.p.mixed);end
 x.epoch+=1;x.cached_epoch=-1;x.cached_dual=NaN;nothing
end
SharedPolicy.sync_backend!(x::GeneralBackend)=CUDA.synchronize()
function cache_pg!(x::GeneralBackend;partial=true)
 if x.cached_epoch!=x.epoch
  x.cached_pg=x.checker==:baseline ? GeneralBADMM.metrics(x.k) : fused_metrics(x.k,x.w;partial);x.cached_epoch=x.epoch
  if !partial || x.checker==:baseline;x.cached_dual=x.cached_pg.eta_d;end
 end
 x.cached_pg
end
function SharedPolicy.pg_bounds(x::GeneralBackend)
 d=cache_pg!(x);pad=1e-9
 (;p_lo=max(0.,d.eta_p-pad),p_hi=d.eta_p+pad,g_lo=max(0.,d.eta_g-pad),g_hi=d.eta_g+pad)
end
function SharedPolicy.dual_bounds(x::GeneralBackend)
 d=cache_pg!(x);max(0.,d.eta_d),Inf
end
function SharedPolicy.exact_pg(x::GeneralBackend)
 d=cache_pg!(x;partial=false)
 (;eta_p=d.eta_p,eta_g=d.eta_g,primal_objective=d.primal_objective,dual_objective=d.dual_objective)
end
function SharedPolicy.exact_dual(x::GeneralBackend)
 if isnan(x.cached_dual)
  m,n=size(x.k.C)
  @cuda threads=256 blocks=n dual_only!(x.w.dualcols,x.k.C,x.k.alpha,x.k.beta,m)
  x.cached_dual=sqrt(sum(x.w.dualcols))/x.k.cd
 end
 x.cached_dual
end
function SharedPolicy.set_rho!(x::GeneralBackend,r)
 if r!=x.k.rho;x.k.ell .*=x.k.rho/r;x.k.rho=r;end
end
SharedPolicy.get_rho(x::GeneralBackend)=x.k.rho
SharedPolicy.return_point(x::GeneralBackend)=GeneralBADMM.point(x.k)
