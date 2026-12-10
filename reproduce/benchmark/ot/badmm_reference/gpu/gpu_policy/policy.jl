include("solver.jl");include("dual_parallel.jl")
# Explicit algorithm-policy variants; default values preserve the old policy.
policy_loop=replace_once(fast_loop,"function run_gpu_fast(","function run_gpu_policy(")
policy_loop=replace_once(policy_loop,"mixed=false,maxit=20000","mixed=false,rho0=.1,s0=1.5,period=5,maxit=20000")
policy_loop=replace_once(policy_loop,"p,k,cd,pd,w=structured_setup(inp,L)",
 "p,k,cd,pd,w=structured_setup(inp,L);SeparableKernel.change_rho!(k,rho0);k.s=s0")
policy_loop=replace(policy_loop,"iter%5"=>"iter%period")
include_string(Main,policy_loop,joinpath(@__DIR__,"generated_policy_loop.jl"))
