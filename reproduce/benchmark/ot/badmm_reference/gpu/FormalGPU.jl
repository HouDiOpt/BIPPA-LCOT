
# General-C uses a,b,C only; the structured entry explicitly accepts grid input.
# Both use this exact SharedPolicy.jl; no size-dependent candidate selection.
@assert VERSION==v"1.13.1"
include("Arithmetic.jl")
const FORMAL_GPU_CONFIGURATION=(general=:scaled,structured=:blocked,mixed=true,tail_budget=0.,screen=true,rho0=.1,s=1.5,period=5,tol=1e-5)
function _formal_gpu_solve(factory;limit=3600.,maxit=1000000000)
 start=time_ns()
 p=SharedPolicy.Policy(limit=Float64(limit),maxit=Int(maxit),mixed=true,tail_budget=0.,screen=true)
 v=SharedPolicy.solve(factory,p)
 fb,ev=fallback(LAST_BACKEND[])
 LAST_BACKEND[]=nothing
 CUDA.synchronize()
 elapsed=(time_ns()-start)/1e9
 (;v...,main_seconds=elapsed,solver_main_seconds=v.main_seconds,fallback_rows=fb,evaluated_rows=ev,configuration=FORMAL_GPU_CONFIGURATION)
end
function badmm_gpu_general(a::Vector{Float64},b::Vector{Float64},C::Matrix{Float64};limit=3600.,maxit=1000000000)
 _formal_gpu_solve(ArithmeticFactory(GeneralFactory(a,b,C,:native,:fused),:scaled);limit,maxit)
end
function badmm_gpu_structured(input::SquaredGridInput,L::Int;limit=3600.,maxit=1000000000)
 _formal_gpu_solve(ArithmeticFactory(StructuredFactory(input,L),:blocked);limit,maxit)
end
