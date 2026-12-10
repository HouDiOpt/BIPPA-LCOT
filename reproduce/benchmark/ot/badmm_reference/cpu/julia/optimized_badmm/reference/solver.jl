using LinearAlgebra
include("algorithm/BregmanADMM.jl")
using .BregmanADMM

function measure_state(state, p)
    # Same potential gauge and raw dual slack as the verified MATLAB/Julia oracle.
    alpha = state.alpha .+ state.beta[end]
    beta = state.beta .- state.beta[end]
    slack = p.C .- reshape(alpha,:,1) .- reshape(beta,1,:)
    Y = exp.(state.logY)
    d = relative_kkt(Y, alpha, beta, slack, p)
    X = exp.(state.logX)
    split_relative = norm(X-Y)/(1+norm(X)+norm(Y))
    # Additional reporting only, preserving the original comparator denominator.
    rr = vec(sum(Y,dims=2))-p.a
    cr = vec(sum(Y,dims=1))-p.b
    lp_primal_relative = norm(vcat(rr,cr[1:end-1]))/(1+norm(p.a)+norm(p.b))
    return (; d..., split_relative, lp_primal_relative,
        materialized_zeros=count(iszero,Y))
end

function solve_badmm(p; tolerance, max_iterations, max_seconds, check_every)
    @assert tolerance > 0 && isfinite(tolerance)
    @assert max_iterations > 0 && max_seconds > 0 && isfinite(max_seconds)
    @assert check_every == 1 "This entry checks KKT at every iteration"
    history = NamedTuple[]
    start = time_ns()
    state = initialize(p)
    update_seconds = 0.0
    diagnostic_seconds = 0.0
    status = "iteration_limit"
    for k in 1:max_iterations
        stamp = time_ns()
        state = BregmanADMM.step(state,p)
        update_seconds += (time_ns()-stamp)/1e9
        stamp = time_ns()
        d = measure_state(state,p)
        diagnostic_seconds += (time_ns()-stamp)/1e9
        elapsed = (time_ns()-start)/1e9
        push!(history, (; iteration=k, elapsed_seconds=elapsed,
            update_seconds, diagnostic_seconds, d...))
        if d.eta_all <= tolerance
            status = "converged"
            break
        elseif elapsed >= max_seconds
            status = "time_limit"
            break
        end
    end
    return (; state, history, status, seconds=(time_ns()-start)/1e9,
        update_seconds, diagnostic_seconds)
end
