# PDOT (Lu and Yang, GPU PDHG for OT; comparator in the BADMM paper (hou2026otbadmm)) on a plain-OT instance.
# julia --threads=1 --project=env_gpu pdot_run.jl WORK TOL LIMIT
# WORK holds a.bin b.bin (Float64) and C.bin (column-major Float64 m x n). Author source PDOT.jl commit 7e1d762
# This harness makes two process-local compatibility adaptations:
#  (1) the Julia 1.13 / CUDA 6 aliases CUDA.dot/norm = LinearAlgebra.dot/norm (compatibility code for the BADMM paper);
#  (2) StructTypes, used only for three JSON serialization traits in solve_log.jl, is replaced by a two-line stub
#      module from the supplied PDOT source tree.
# PDOT settings: L2 optimality norm, eps_abs = eps_rel = TOL,
# adaptive-KKT restarts (1000, .36, .1, .9, .5), PdhgParameters(1., false, 2, true, 128, ...), adaptive step (2, 1),
# iteration limit typemax(Int32), time_sec_limit = LIMIT - 5; 100-iteration warm-up on a 2 x 2 fixture.
using CUDA, LinearAlgebra
for name in (:dot, :norm)
    isdefined(CUDA, name) || @eval CUDA const $name = $(getfield(LinearAlgebra, name))
    @assert getfield(CUDA, name) === getfield(LinearAlgebra, name)
end
const SRC = joinpath(ENV["BIPPA_PDOT_ROOT"], "src", "PDOT.jl")
let s = read(SRC, String)
    @assert count("import StructTypes\n", s) == 1
    s = replace(s, "import StructTypes\n" => "module StructTypes\nfunction StructType end\nstruct Mutable end\nend\n")
    task_local_storage(:SOURCE_PATH, SRC) do      # the module's relative include("io.jl") etc. resolve in src/
        Base.include_string(Main, s, SRC)
    end
end
CUDA.device!(0); BLAS.set_num_threads(1)
function pdot_params(tol, seconds; warmup=false)
    restart = PDOT.construct_restart_parameters(PDOT.ADAPTIVE_KKT, PDOT.KKT_GREEDY, 1000, .36, .1, .9, .5)
    stop = PDOT.construct_termination_criteria(optimality_norm=PDOT.L_2, eps_optimal_absolute=tol, eps_optimal_relative=tol,
        time_sec_limit=warmup ? Inf : seconds, iteration_limit=warmup ? 100 : typemax(Int32), kkt_matrix_pass_limit=Inf)
    PDOT.PdhgParameters(1., false, warmup ? 0 : 2, true, 128, stop, restart, PDOT.AdaptiveStepsizeParams(2, 1))
end
work, tol, limit = ARGS[1], parse(Float64, ARGS[2]), parse(Float64, ARGS[3])
rd(f) = (v = Vector{Float64}(undef, filesize(joinpath(work, f)) ÷ 8); read!(joinpath(work, f), v); v)
a = rd("a.bin"); b = rd("b.bin"); m, n = length(a), length(b); C = reshape(rd("C.bin"), m, n)
PDOT.optimize(pdot_params(tol, 60.), PDOT.OptimalTransportProblem(C, a, b)); CUDA.synchronize()   # warm-up = the same call on the actual case, 60 s cap, discarded
GC.gc(); CUDA.reclaim(); CUDA.synchronize()
t = time_ns()
model = PDOT.OptimalTransportProblem(C, a, b)
result = PDOT.optimize(pdot_params(tol, max(.01, limit - 5.)), model); CUDA.synchronize()
P = Array(result.primal_solution); al = Array(result.dual_source_solution); be = Array(result.dual_target_solution)
sec = (time_ns() - t) / 1e9
write(joinpath(work, "P.bin"), Vector{Float64}(vec(P))); write(joinpath(work, "alpha.bin"), Vector{Float64}(al))
write(joinpath(work, "beta.bin"), Vector{Float64}(be))
open(joinpath(work, "result.json"), "w") do io
    print(io, "{\"seconds\": ", sec, ", \"status\": \"", result.termination_string, "\", \"iterations\": ", result.iteration_count,
          ", \"source_commit\": \"7e1d762854dda732c78c02b66fe6a300a469486e\", \"julia\": \"", VERSION, "\", \"cuda\": \"",
          Base.pkgversion(CUDA), "\", \"device\": \"", CUDA.name(CUDA.device()), "\"}")
end
