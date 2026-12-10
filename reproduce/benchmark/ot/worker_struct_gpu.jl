# GPU BADMM-2D uses FP32 exponentials and a 60-second untimed warm-up on the same input.
include(joinpath(get(ENV,"OT_GPU_FORMAL",joinpath(@__DIR__,"badmm_reference","gpu")),"FormalGPU.jl"))
using LinearAlgebra
BLAS.set_num_threads(1);CUDA.device!(0)
const TOL=parse(Float64,ARGS[4]);const L=parse(Int,ARGS[5])
const POLICY=get(ENV,"BADMM_POLICY","adaptive")
POLICY in ("adaptive","fixed") || error("BADMM_POLICY must be adaptive or fixed")
POLICY=="fixed" && @eval SharedPolicy next_rho(r,br)=r
rd(T,p)=(x=Vector{T}(undef,filesize(p)÷sizeof(T));read!(p,x);x)
function solve(inp;limit,maxit)
    start=time_ns()
    p=SharedPolicy.Policy(limit=Float64(limit),maxit=Int(maxit),mixed=true,tail_budget=0.,screen=true,profile_sync=false,tol=TOL)
    v=SharedPolicy.solve(ArithmeticFactory(StructuredFactory(inp,L),:blocked),p)
    fb,ev=fallback(LAST_BACKEND[]);LAST_BACKEND[]=nothing;CUDA.synchronize()
    (;v...,main_seconds=(time_ns()-start)/1e9,solver_main_seconds=v.main_seconds,fallback_rows=fb)
end
function main(folder,out,run_id)
    mkpath(out);prefix=joinpath(out,run_id)
    limit=parse(Float64,get(ENV,"OT_LIMIT","3598"))
    a=rd(Float64,joinpath(folder,"a.bin"));b=rd(Float64,joinpath(folder,"b.bin"))
    rows=rd(Int64,joinpath(folder,"rows.bin")).+1;cols=rd(Int64,joinpath(folder,"cols.bin")).+1
    solve(SquaredGridInput(L,a,b,rows,cols);limit=60.,maxit=1_000_000_000);GC.gc();CUDA.reclaim();CUDA.synchronize()
    start=time_ns()
    v=solve(SquaredGridInput(L,a,b,rows,cols);limit=limit,maxit=1_000_000_000)
    total=(time_ns()-start)/1e9
    pt=v.point
    for name in (:la,:lb,:alpha,:beta)
        open(prefix*".$(name).bin","w") do io;write(io,Vector{Float64}(Array(getproperty(pt,name))));end
    end
    atomic_json(prefix*".solver.json",(;policy=POLICY,method="BADMM-2D GPU",tol=TOL,L,
        main_seconds=total,solver_main_seconds=v.solver_main_seconds,status=v.status,iterations=v.iterations,tau=pt.tau,rho=pt.rho,
        internal_emax=v.internal_metrics.emax,fallback_rows=v.fallback_rows,device=CUDA.name(CUDA.device())))
    println("BADMM2D_GPU ",L," ",total," ",v.iterations," ",v.status," ",v.internal_metrics.emax," tau ",pt.tau);flush(stdout)
end
main(ARGS[1],ARGS[2],ARGS[3])
