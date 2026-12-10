# GPU BADMM for a general cost with an untimed warm-up.
include(joinpath(get(ENV,"OT_GPU_FORMAL",joinpath(@__DIR__,"badmm_reference","gpu")),"FormalGPU.jl"))
using LinearAlgebra
BLAS.set_num_threads(1);CUDA.device!(0)
const TOL=parse(Float64,ARGS[4]);const L=parse(Int,ARGS[5]);const MIXED=get(ENV,"BADMM_MIXED","1")=="1"
const POLICY=get(ENV,"BADMM_POLICY","adaptive")
POLICY in ("adaptive","fixed") || error("BADMM_POLICY must be adaptive or fixed")
POLICY=="fixed" && @eval SharedPolicy next_rho(r,br)=r
rd(T,p)=(x=Vector{T}(undef,filesize(p)÷sizeof(T));read!(p,x);x)
function dense_cost(rows,cols,L)
    C=Matrix{Float64}(undef,length(rows),length(cols));scale=0.0
    @inbounds for j in eachindex(cols),i in eachindex(rows)
        x,y=divrem(rows[i],L);u,v=divrem(cols[j],L)
        c=Float64((x-u)^2+(y-v)^2);C[i,j]=c;scale=max(scale,c)
    end
    C./=scale;C
end
function solve(a,b,C;limit,maxit)
    start=time_ns()
    p=SharedPolicy.Policy(limit=Float64(limit),maxit=Int(maxit),mixed=MIXED,tail_budget=0.,screen=true,tol=TOL)
    v=SharedPolicy.solve(ArithmeticFactory(GeneralFactory(a,b,C,:native,:fused),:scaled),p)
    fb,ev=fallback(LAST_BACKEND[]);LAST_BACKEND[]=nothing;CUDA.synchronize()
    (;v...,main_seconds=(time_ns()-start)/1e9,solver_main_seconds=v.main_seconds)
end
function main(folder,out,run_id)
    mkpath(out);prefix=joinpath(out,run_id)
    a=rd(Float64,joinpath(folder,"a.bin"));b=rd(Float64,joinpath(folder,"b.bin"))
    rows=rd(Int64,joinpath(folder,"rows.bin"));cols=rd(Int64,joinpath(folder,"cols.bin"))
    C=dense_cost(rows,cols,L)
    solve(a,b,C;limit=60.,maxit=1_000_000_000);GC.gc();CUDA.reclaim();CUDA.synchronize()   # full-path warm-up on the actual case, discarded
    v=solve(a,b,C;limit=3600.,maxit=1_000_000_000)
    pt=v.point
    for name in (:la,:lb,:alpha,:beta)
        open(prefix*".$(name).bin","w") do io;write(io,Vector{Float64}(getproperty(pt,name)));end
    end
    atomic_json(prefix*".solver.json",(;policy=POLICY,method="BADMM GPU (general cost)",mixed=MIXED,tol=TOL,L,
        main_seconds=v.main_seconds,status=v.status,iterations=v.iterations,tau=pt.tau,rho=pt.rho,
        internal_emax=v.internal_metrics.emax,device=CUDA.name(CUDA.device())))
    println("BADMM_GPU ",L," ",v.main_seconds," ",v.iterations," ",v.status," ",v.internal_metrics.emax," tau ",pt.tau);flush(stdout)
end
main(ARGS[1],ARGS[2],ARGS[3])
