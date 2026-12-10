module UnifiedSolver

using LinearAlgebra
include("UnifiedOuter.jl")
include("PolicyLoop.jl")
const G = PolicyLoop.G



const structured_source = joinpath(@__DIR__, "../structured_lowmem/solver.jl")
# The frozen source uses include_string(Main, ...) internally to reconstruct
# its earlier script chain. Load it at Main as originally designed, then bind


Base.include(Main, structured_source)
const SquaredGridInput=Main.SquaredGridInput
const run_lowmem=Main.run_lowmem
const structured_setup=Main.structured_setup
const GateWork=Main.GateWork
const cached_step! = Main.cached_step!
const dual_screen_gate=Main.dual_screen_gate
const apply_branch! = Main.apply_branch!
const structured_final=Main.structured_final

export solve_general, solve_structured

"""One production-candidate loop with a dense-C update/check backend.

`tail` is experimental and off by default. Both values use the same common
check schedule, stop, adaptive-ρ dispatch, and final full original-OT check.
"""
function solve_general(p::G.Problem; screen=true, tail=false, maxit=3000,
                       limit=Inf, tol=1e-5, record_events=false)
    started=time_ns()/1e9
    k=G.State(p;rho=.1,s=1.5)
    work=PolicyLoop.GuardedGeneralCPU.ScreenWork(p)
    update! = tail ? ()->PolicyLoop.GuardedGeneralCPU.step_guarded!(k,p) :
                     ()->G.step!(k,p)
    gate! = screen ? ()->begin
        q=PolicyLoop.GuardedGeneralCPU.screened_check!(k,p,work;tol)
        (;screened=q.screened,branch=q.branch,emax=q.screened ? NaN : q.full.emax)
    end : ()->begin
        d=G.check(k,p)
        (;screened=false,branch=PolicyLoop.GuardedGeneralCPU.exact_branch(d),
          emax=d.emax)
    end
    adapt! = branch -> begin
        rho=branch==:increase ? min(.3,1.2k.rho) :
            branch==:decrease ? max(.003,k.rho/1.2) : k.rho
        if rho!=k.rho;G.change_rho!(k,rho);end
    end
    remaining=isfinite(limit) ? max(.01,limit-(time_ns()/1e9-started)) : limit
    UnifiedOuter.run_outer!(k;update!,gate!,adapt!,
                            final! = ()->G.check(k,p),maxit,limit=remaining,tol,
                            record_events)
end

"""Same outer loop with the frozen 2D C backend and its safe check screen."""
function solve_structured(inp,L;maxit=3000,limit=Inf,tol=1e-5,
                          record_events=false)
    tol==1e-5 || throw(ArgumentError("frozen structured gate requires tol=1e-5"))
    started=time_ns()/1e9
    p,k,cd,pd,w=structured_setup(inp,L)
    cw=GateWork(L)
    update! = ()->cached_step!(k,w)
    gate! = ()->begin
        q=dual_screen_gate(k,p,cd,w,cw)
        (;screened=q.screened,branch=Symbol(q.branch),emax=q.eta)
    end
    adapt! = branch -> apply_branch!(k,String(branch))
    remaining=isfinite(limit) ? max(.01,limit-(time_ns()/1e9-started)) : limit
    UnifiedOuter.run_outer!(k;update!,gate!,adapt!,
                            final! = ()->structured_final(k,p,cd),maxit,
                            limit=remaining,tol,record_events)
end

end
