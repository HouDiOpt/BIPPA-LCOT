module SharedPolicy
# The sole production outer policy for both GPU cost backends. Backend methods
# implement algebraic products/statistics, never their own stopping/rho loop.
Base.@kwdef struct Policy
 rho0::Float64=.1
 s::Float64=1.5
 tol::Float64=1e-5
 period::Int=5
 maxit::Int=1000000000
 limit::Float64=180.
 mixed::Bool=true
 tail_budget::Float64=0. # Candidate tails remain opt-in until validated.
 screen::Bool=true
 profile_sync::Bool=false
end
function initialize_state!(k,a,b,p)
 @assert all(>(0),a) && all(>(0),b) && abs(sum(a)-1)<1e-12 && abs(sum(b)-1)<1e-12
 la=log.(a);lb=log.(b)
 for (field,value) in ((:loga,la),(:logb,lb),(:la,la),(:lb,lb),(:ell,zeros(length(b))),(:alpha,zeros(length(a))),(:beta,zeros(length(b))))
  copyto!(getproperty(k,field),value)
 end
 k.tau=0.;k.rho=p.rho0;k.s=p.s;nothing
end
for name in (:init_backend,:step_backend!,:sync_backend!,:pg_bounds,:dual_bounds,:exact_pg,:exact_dual,:set_rho!,:get_rho,:return_point)
 @eval function $name end
end
branch(d)=d.eta_p>5max(d.eta_d,d.eta_g) ? :increase : d.eta_p<max(d.eta_d,d.eta_g)/5 ? :decrease : :hold
function interval_branch(b,dl,dh)
 ol=max(dl,b.g_lo);oh=max(dh,b.g_hi)
 b.p_lo>5oh+1e-9 && return :increase
 b.p_hi<ol/5-1e-9 && return :decrease
 b.p_lo>oh/5+1e-9 && b.p_hi<5ol-1e-9 && return :hold
 :unknown
end
function full_check(x;dual_hint=NaN)
 p=exact_pg(x);ed=isnan(dual_hint) ? exact_dual(x) : dual_hint
 d=(;p...,eta_d=ed,emax=max(p.eta_p,p.eta_g,ed))
 (;screened=false,branch=branch(d),metrics=d)
end
function check(x,p;force_full=false)
 (force_full || !p.screen) && return full_check(x)
 b=pg_bounds(x);br=interval_branch(b,0.,Inf);fail=max(b.p_lo,b.g_lo)>p.tol+1e-9;ed=NaN
 if !(fail && br!=:unknown)
  dl,dh=dual_bounds(x);br=interval_branch(b,dl,dh);fail=max(b.p_lo,b.g_lo,dl)>p.tol+1e-9
  if !(fail && br!=:unknown)
   ed=exact_dual(x);de=1e-12*(1+abs(ed));br=interval_branch(b,max(0.,ed-de),ed+de)
   fail=max(b.p_lo,b.g_lo,ed-de)>p.tol+1e-9
  end
 end
 fail && br!=:unknown ? (;screened=true,branch=br,metrics=nothing) : full_check(x;dual_hint=ed)
end
function next_rho(r,br)
 br==:increase ? min(.3,1.2r) : br==:decrease ? max(.003,r/1.2) : r
end
function solve(factory,p::Policy=Policy())
 @assert p.period>0 && p.maxit>0 && p.tail_budget>=0
 start=time_ns();x=init_backend(factory,p);sync_backend!(x);setup=(time_ns()-start)/1e9
 hist=NamedTuple[];it=0;updates=checks=0.;last=nothing;state="iteration_limit"
 for iter=1:p.maxit
  t=time_ns();step_backend!(x);p.profile_sync && sync_backend!(x);updates+=(time_ns()-t)/1e9;it=iter
  if iter==1 || iter%p.period==0 || iter==p.maxit
   sync_backend!(x);t=time_ns();last=check(x,p;force_full=iter==1 || iter==p.maxit);checks+=(time_ns()-t)/1e9
   r=get_rho(x);push!(hist,(;iteration=iter,rho=r,screened=last.screened,branch=string(last.branch),elapsed=(time_ns()-start)/1e9,metrics=last.metrics))
   if !last.screened && !isfinite(last.metrics.emax);state="nonfinite";break;end
   if !last.screened && last.metrics.emax<=p.tol;state="converged";break;end
   if (time_ns()-start)/1e9>=p.limit;state="time_limit";break;end
   if iter%p.period==0;set_rho!(x,next_rho(r,last.branch));end
  end
 end
 # A screened rejection is never reused as acceptance/final reported residual.
 t=time_ns();final=last===nothing || last.screened ? full_check(x).metrics : last.metrics;checks+=(time_ns()-t)/1e9
 point=return_point(x);sync_backend!(x)
 (;point,history=hist,iterations=it,status=state,main_seconds=(time_ns()-start)/1e9,setup_seconds=setup,update_seconds=updates,check_seconds=checks,
  update_timing_scope=p.profile_sync ? "synchronized" : "enqueue only; main time synchronized",internal_metrics=final,policy=p)
end
end
