module UnifiedOuter

export run_outer!

"""One BADMM stop/check/rho control loop for either cost backend.

The callbacks must perform one existing backend update, one backend check,
the approved rho decision, and a final *full* original-OT check. A screened
check may reject only; it must supply a determined branch. This isolated loop
is validated against the frozen General-C and structured loops before use.
"""
function run_outer!(k; update!,gate!,adapt!,final!,maxit=3000,limit=Inf,tol=1e-5,
                    record_events=true)
    events=NamedTuple[];screened=0;full_count=0;rho_changes=0
    check_count=0;last_iter=0
    status=:iteration_limit
    started=time_ns()/1e9
    for iter in 1:maxit
        update!()
        if iter==1 || iter%5==0 || iter==maxit
            g=gate!()
            branch=Symbol(g.branch)
            branch in (:increase,:decrease,:hold) || error("undetermined branch")
            screened+=g.screened
            full_count+=!g.screened
            check_count+=1;last_iter=iter
            accepted=!g.screened && g.emax<=tol
            if record_events
                push!(events,(;iter,branch,screened=g.screened,accepted,rho=k.rho))
            end
            if accepted
                status=:converged;break
            end
            if time_ns()/1e9-started>=limit
                status=:time_limit;break
            end
            if iter%5==0
                before=k.rho
                adapt!(branch)
                rho_changes+=k.rho!=before
            end
        end
    end
    final=final!()
    (;k,iterations=last_iter,events,check_count,screened,full_count,
      rho_changes,status,final)
end

end
