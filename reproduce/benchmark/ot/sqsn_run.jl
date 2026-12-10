# SqSN (Hou et al., smoothing Newton; comparator in the BADMM paper (hou2026otbadmm)) on a plain-OT instance.
# julia --threads=1 --project=env_cpu sqsn_run.jl WORK TOL
# WORK holds a.bin b.bin (Float64) and C.bin (column-major Float64 m x n). Benchmark call: the archived author
# source through its SHA-checked adapter (mode internal1e8: only the line-search cutoff is 1e-8, MKL backend),
# SmoothingNewton(a, b, vec(C); const_r=.75, expon=1.25, stop_tol=TOL, max_iter=1e6), after a tiny warm-up.
# Writes x.bin (vec(P), column-major), y.bin (dual), result.json; the time is the wall time of the solve call.
using LinearAlgebra
include(ENV["BIPPA_SQSN_ADAPTER"])
BLAS.set_num_threads(1)
work, tol = ARGS[1], parse(Float64, ARGS[2])
rd(f) = (v = Vector{Float64}(undef, filesize(joinpath(work, f)) ÷ 8); read!(joinpath(work, f), v); v)
a = rd("a.bin"); b = rd("b.bin"); c = rd("C.bin")
@assert length(c) == length(a) * length(b)
solver = SqSNTolModes.load_solver("internal1e8"; backend="mkl")
Base.invokelatest(solver.author.SmoothingNewton, [.4, .6], [.5, .5], [0., 1., 1., 0.]; const_r=.75, expon=1.25, stop_tol=tol, max_iter=1000000)
GC.gc(); t = time_ns()
r = Base.invokelatest(solver.author.SmoothingNewton, a, b, c; const_r=.75, expon=1.25, stop_tol=tol, max_iter=1000000)
sec = (time_ns() - t) / 1e9
x = r isa Tuple ? r[1] : r.x; y = r isa Tuple ? r[2] : r.y
write(joinpath(work, "x.bin"), Vector{Float64}(x)); write(joinpath(work, "y.bin"), Vector{Float64}(y))
open(joinpath(work, "result.json"), "w") do io
    print(io, "{\"seconds\": ", sec, ", \"source_sha256\": \"", solver.source_sha, "\", \"executed_sha256\": \"", solver.executed_sha,
          "\", \"mode\": \"internal1e8\", \"blas\": \"mkl\", \"threads\": ", BLAS.get_num_threads(), ", \"julia\": \"", VERSION, "\"}")
end
