module BregmanADMM

using LinearAlgebra
export PreparedProblem, initialize, step, relative_kkt

"""Fixed OT data. Never normalize or repair input marginals implicitly."""
struct PreparedProblem
    C::Matrix{Float64}
    a::Vector{Float64}
    b::Vector{Float64}
    rho::Float64
    s::Float64
    loga::Matrix{Float64}
    logb::Matrix{Float64}
end

function PreparedProblem(C::Matrix{Float64}, a::Vector{Float64},
                         b::Vector{Float64}, rho::Float64, s::Float64)
    @assert size(C) == (length(a), length(b)) && !isempty(C)
    @assert all(isfinite, C) && all(isfinite, a) && all(isfinite, b)
    @assert all(a .> 0) && all(b .> 0)
    @assert abs(sum(a)-1) <= 1e-12 && abs(sum(b)-1) <= 1e-12
    @assert isfinite(rho) && rho > 0 && isfinite(s) && s > 0
    PreparedProblem(copy(C), copy(a), copy(b), rho, s,
                    reshape(log.(a), :, 1), reshape(log.(b), 1, :))
end

function initialize(p::PreparedProblem)
    logP = p.loga .+ p.logb
    (logX=copy(logP), logY=copy(logP), Z=zeros(1, length(p.b)),
     iteration=0, dual_available=false)
end

"""Translation of MATLAB step_prepared, including its normalizer multiplier update."""
function step(state, p::PreparedProblem)
    @assert size(state.logX) == size(p.C) && size(state.logY) == size(p.C)
    @assert size(state.Z) == size(p.C) || size(state.Z) == (1, length(p.b))
    @assert all(isfinite, state.logX) && all(isfinite, state.logY)
    @assert all(isfinite, state.Z) && state.iteration >= 0
    U = state.logY .- (p.C .+ state.Z) ./ p.rho
    @assert all(isfinite, U) "Nonfinite row log kernel"
    row_shift = maximum(U, dims=2)
    U = U .- row_shift
    row_logsum = log.(sum(exp.(U), dims=2))
    logX = U .- row_logsum .+ p.loga
    log_row_normalizer = p.loga .- row_shift .- row_logsum
    V = logX .+ state.Z ./ p.rho
    @assert all(isfinite, V) "Nonfinite column log kernel"
    column_shift = maximum(V, dims=1)
    V = V .- column_shift
    column_logsum = log.(sum(exp.(V), dims=1))
    logY = V .- column_logsum .+ p.logb
    log_column_normalizer = vec(p.logb .- column_shift .- column_logsum)
    alpha = p.rho .* vec(log_row_normalizer)
    beta = p.rho .* log_column_normalizer
    Z = p.s == 1 ? -reshape(beta, 1, :) :
        (1-p.s) .* state.Z .- p.s .* reshape(beta, 1, :)
    @assert all(isfinite, logX) && all(isfinite, logY) && all(isfinite, Z)
    @assert all(isfinite, alpha) && all(isfinite, beta)
    (logX=logX, logY=logY, Z=Z, iteration=state.iteration+1,
     dual_available=true, log_row_normalizer=vec(log_row_normalizer),
     log_column_normalizer=log_column_normalizer, alpha=alpha, beta=beta)
end

"""Same reduced SQSN relative KKT diagnostics as the existing MATLAB helper.
S is LP dual slack, not BADMM's split multiplier. Gauge conversion is explicit.
"""
function relative_kkt(P, alpha, beta, S, p::PreparedProblem)
    @assert size(P) == size(S) == size(p.C)
    @assert length(alpha) == length(p.a) && length(beta) == length(p.b)
    @assert beta[end] == 0
    @assert all(isfinite, P) && all(isfinite, S)
    @assert all(isfinite, alpha) && all(isfinite, beta)
    rr = vec(sum(P, dims=2)) - p.a
    cr = vec(sum(P, dims=1)) - p.b
    eta_p = norm(vcat(rr, cr[1:end-1])) / (1+norm(vcat(p.a, p.b[1:end-1])))
    stationarity = reshape(alpha, :, 1) .+ reshape(beta, 1, :) .+ S .- p.C
    eta_d = norm(stationarity) / (1+norm(p.C))
    eta_c = norm(P .- max.(P .- S, 0)) / (1+norm(P)+norm(S))
    primal_objective = dot(p.C, P)
    dual_objective = dot(p.a, alpha)+dot(p.b[1:end-1], beta[1:end-1])
    eta_g = abs(primal_objective-dual_objective) /
        (1+abs(primal_objective)+abs(dual_objective))
    eta_max = max(eta_p, eta_d, eta_c)
    eta_all = max(eta_max, eta_g)
    full_marginal_relative = norm(vcat(rr, cr)) / (1+norm(vcat(p.a, p.b)))
    @assert all(isfinite, (eta_p, eta_d, eta_c, eta_g, eta_all))
    (; eta_p, eta_d, eta_c, eta_g, eta_max, eta_all,
       primal_objective, dual_objective, full_marginal_relative)
end
end
