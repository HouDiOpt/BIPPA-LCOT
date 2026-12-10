
const FORMAL_GPU_EXPERIMENT_ROOT=@__DIR__
withenv("OT_GPU_SOURCE_ROOT"=>FORMAL_GPU_EXPERIMENT_ROOT) do
 include(joinpath(FORMAL_GPU_EXPERIMENT_ROOT,"gpu_policy","policy.jl"))
end
include("native/dual_native.jl")
gpu_dual_structured(k,p,cd,w::FastDiagnostics)=native_dual(k,p,cd,w.g)
