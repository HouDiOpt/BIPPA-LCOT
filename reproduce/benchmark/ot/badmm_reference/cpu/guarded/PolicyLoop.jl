module PolicyLoop

include("GuardedGeneralCPU.jl")
const G=GuardedGeneralCPU.GeneralKernel

export ExactC, ScreenOnlyC, TailOnlyC, GuardedC, solve_policy

abstract type AbstractCBackend end
struct ExactC <: AbstractCBackend end
struct ScreenOnlyC <: AbstractCBackend end
struct TailOnlyC <: AbstractCBackend end
struct GuardedC <: AbstractCBackend end

function update!(::ExactC,k,p)
    G.step!(k,p)
    nothing
end
update!(::ScreenOnlyC,k,p)=update!(ExactC(),k,p)
update!(::TailOnlyC,k,p)=GuardedGeneralCPU.step_guarded!(k,p)
update!(::GuardedC,k,p)=GuardedGeneralCPU.step_guarded!(k,p)

function gate!(::ExactC,k,p,w)
    d=G.check(k,p)
    (;screened=false,branch=GuardedGeneralCPU.exact_branch(d),full=d)
end
gate!(::GuardedC,k,p,w)=GuardedGeneralCPU.screened_check!(k,p,w)
gate!(::ScreenOnlyC,k,p,w)=GuardedGeneralCPU.screened_check!(k,p,w)
gate!(::TailOnlyC,k,p,w)=gate!(ExactC(),k,p,w)

"""One General-C BADMM policy loop; only C evaluation backend differs.

Frequency, rho branch, outer stop, final full check and state transition order
match the frozen General-C driver. This isolated revision is not a formal run.
"""
function solve_policy(p,backend::AbstractCBackend;
                      maxit=3000,limit=Inf,rho=.1,s=1.5,tol=1e-5)
    k=G.State(p;rho,s)
    w=GuardedGeneralCPU.ScreenWork(p)
    events=NamedTuple[]
    status=:iteration_limit;screened=0;full=0;rho_changes=0
    started=time_ns()/1e9
    for iter in 1:maxit
        update!(backend,k,p)
        if iter==1 || iter%5==0 || iter==maxit
            g=gate!(backend,k,p,w)
            screened+=g.screened
            full+=!g.screened
            accepted=!g.screened && g.full.emax<=tol
            push!(events,(;iter,branch=g.branch,screened=g.screened,accepted,rho=k.rho))
            if accepted
                status=:converged;break
            end
            if time_ns()/1e9-started>=limit
                status=:time_limit;break
            end
            if iter%5==0
                newrho=g.branch==:increase ? min(.3,1.2k.rho) :
                       g.branch==:decrease ? max(.003,k.rho/1.2) : k.rho
                if newrho!=k.rho
                    G.change_rho!(k,newrho);rho_changes+=1
                end
            end
        end
    end
    final=G.check(k,p)
    (;k,final,status,events,screened,full,rho_changes)
end

end
