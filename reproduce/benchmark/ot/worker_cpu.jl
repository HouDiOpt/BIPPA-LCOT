# CPU BADMM for a general cost. Use FP64 MKL exponentials and retain zero-pixel grid indices.
const TOL=parse(Float64,ARGS[4])
const POLICY=get(ENV,"BADMM_POLICY","adaptive")
POLICY in ("adaptive","fixed") || error("BADMM_POLICY must be adaptive or fixed")
# General-cost CPU BADMM (hou2026otbadmm): contiguous screen and exact-zero
# masked FP64 MKL VML exponentials. No 1e-12 update-tail omission.
using MKL, LinearAlgebra, SHA

const FROZEN = get(ENV,"OT_FROZEN_CPU",joinpath(@__DIR__,"badmm_reference","cpu","guarded"))
const ACCEL = get(ENV,"OT_ACCEL_DIR",joinpath(@__DIR__,"badmm_reference","cpu_accel"))
include(joinpath(FROZEN,"UnifiedSolver.jl"))
const U = UnifiedSolver
const G = U.G
const GG = U.PolicyLoop.GuardedGeneralCPU
# MKL artifact relocation: the frozen file hard-codes the original depot path of the same MKL artifact (27edf953...)
const MASK_SOURCE_ORIGINAL = read(joinpath(ACCEL,"step_vml_mask.jl"),String)
const MASK_SOURCE = replace(MASK_SOURCE_ORIGINAL, r"(?<=\")[^\"]+/depot(?=/artifacts/)" => first(DEPOT_PATH))
const SCREEN_SOURCE = read(joinpath(ACCEL,"screen_contiguous.jl"),String)
Base.include_string(G,MASK_SOURCE,joinpath(ACCEL,"step_vml_mask.jl"))
Base.include_string(GG,SCREEN_SOURCE,joinpath(ACCEL,"screen_contiguous.jl"))
BLAS.set_num_threads(1)
@assert VERSION==v"1.13.1" && Threads.nthreads()==1 && BLAS.get_num_threads()==1
@assert exp(-746.0)==0.0 && exp(-745.13)>0.0

jsonstr(x)="\""*replace(string(x),'\\'=>"\\\\",'"'=>"\\\"",'\n'=>"\\n")*"\""
jsonval(::Nothing)="null"
jsonval(x::Bool)=x ? "true" : "false"
jsonval(x::Real)=isfinite(x) ? string(x) : "null"
jsonval(x)=jsonstr(x)
function atomicjson(path,fields)
    tmp=path*".tmp"
    open(tmp,"w") do io
        print(io,"{\n")
        for (i,(key,val)) in enumerate(fields)
            print(io,"  ",jsonstr(key),": ",jsonval(val),
                  i==length(fields) ? "\n" : ",\n")
        end
        print(io,"}\n")
    end
    mv(tmp,path;force=true)
end

function readbin(::Type{T},path,count) where T
    x=Vector{T}(undef,count)
    open(path,"r") do io
        read!(io,x)
        eof(io) || error("extra bytes in $path")
    end
    x
end

function dense_cost(rows,cols,L)
    C=Matrix{Float64}(undef,length(rows),length(cols));scale=0.0
    @inbounds for j in eachindex(cols),i in eachindex(rows)
        x,y=divrem(rows[i],L);u,v=divrem(cols[j],L)
        c=Float64((x-u)^2+(y-v)^2)
        C[i,j]=c;scale=max(scale,c)
    end
    scale>0 || error("zero C scale")
    C./=scale
    C,scale
end

function warm()
    a=[.4,.6];b=[.5,.5];C=[0. 1.;1. 0.]
    p=G.Problem(a,b,C);k=G.State(p;rho=.1,s=1.5)
    w=GG.ScreenWork(p);xin=Vector{Float64}(undef,2)
    xout=similar(xin);mask=Vector{Bool}(undef,2)
    G.step_vml_mask!(k,p,xin,xout,mask)
    GG.screened_check_contiguous!(k,p,w;tol=1e-5)
    G.check(k,p);G.compact_point(k)
    nothing
end

function main(folder,out,run_id)
    mkpath(out);prefix=joinpath(out,run_id)
    L=parse(Int,ARGS[5])
    # Input sizes are fixed by the DOTmark resolution, but read from files.
    a=readbin(Float64,joinpath(folder,"a.bin"),filesize(joinpath(folder,"a.bin"))÷8)
    b=readbin(Float64,joinpath(folder,"b.bin"),filesize(joinpath(folder,"b.bin"))÷8)
    rows=readbin(Int64,joinpath(folder,"rows.bin"),filesize(joinpath(folder,"rows.bin"))÷8)
    cols=readbin(Int64,joinpath(folder,"cols.bin"),filesize(joinpath(folder,"cols.bin"))÷8)
    limit=parse(Float64,get(ENV,"OT_LIMIT","3570"))
    warm();GC.gc()
    start=time_ns()/1e9
    atomicjson(prefix*".window_start.json",["monotonic_seconds"=>start,"pid"=>getpid()])
    result=nothing;point=nothing;C=nothing;scale=nothing;setup=nothing;pure=nothing;err=nothing
    try
        C,scale=dense_cost(rows,cols,L)
        p=G.Problem(a,b,C);k=G.State(p;rho=.1,s=1.5)
        work=GG.ScreenWork(p)
        xin=Vector{Float64}(undef,length(a));xout=similar(xin)
        mask=Vector{Bool}(undef,length(a))
        setup=time_ns()/1e9-start
        solve_start=time_ns()/1e9
        update! = ()->G.step_vml_mask!(k,p,xin,xout,mask)
        gate! = ()->begin
            q=GG.screened_check_contiguous!(k,p,work;tol=TOL)
            (;screened=q.screened,branch=q.branch,emax=q.screened ? NaN : q.full.emax)
        end
        adapt! = POLICY=="fixed" ? (branch->nothing) : branch -> begin
            rho=branch==:increase ? min(.3,1.2k.rho) :
                branch==:decrease ? max(.003,k.rho/1.2) : k.rho
            if rho!=k.rho;G.change_rho!(k,rho);end
        end
        result=U.UnifiedOuter.run_outer!(k;update!,gate!,adapt!,
                    final! = ()->G.check(k,p),maxit=1_000_000_000,
                    limit=max(.01,limit-setup),tol=TOL,record_events=true)
        point=G.compact_point(k)
        pure=time_ns()/1e9-solve_start
    catch e
        err=sprint(showerror,e)
    end
    finish=time_ns()/1e9
    atomicjson(prefix*".window_end.json",["monotonic_seconds"=>finish,"pid"=>getpid()])
    deadline=time()+30.0
    
    if point!==nothing
        for name in (:la,:lb,:alpha,:beta)
            path=prefix*".$(name).bin";tmp=path*".tmp"
            open(tmp,"w") do io;write(io,Vector{Float64}(getproperty(point,name)));end
            mv(tmp,path;force=true)
        end
    end
    Csha=C===nothing ? nothing : bytes2hex(sha256(reinterpret(UInt8,vec(C))))
    atomicjson(prefix*".solver.json",[
        "policy"=>POLICY,"method"=>"BADMM (general cost)","L"=>L,"run_id"=>run_id,
        "julia_version"=>string(VERSION),"threads"=>Threads.nthreads(),
        "blas_threads"=>BLAS.get_num_threads(),"main_seconds"=>finish-start,
        "model_setup_seconds"=>setup,"solver_seconds"=>pure,
        "native_status"=>(result===nothing ? nothing : string(result.status)),
        "native_iterations"=>(result===nothing ? nothing : result.iterations),
        "screened_checks"=>(result===nothing ? nothing : result.screened),
        "rho_changes"=>(result===nothing ? nothing : result.rho_changes),
        "internal_emax"=>(result===nothing ? nothing : result.final.emax),
        "returned_point"=>point!==nothing,"error"=>err,
        "tau"=>(point===nothing ? nothing : point.tau),
        "native_tol"=>TOL,"outer_max_iter"=>1_000_000_000,
        "tail_budget"=>0.0,"exact_zero_mask_cutoff"=>-746.0,
        "cost_scale"=>scale,"canonical_cost_sha256"=>Csha,
        "general_source_sha256"=>bytes2hex(sha256(read(joinpath(dirname(FROZEN),"GeneralKernel.jl")))),
        "mask_source_sha256"=>bytes2hex(sha256(MASK_SOURCE_ORIGINAL)),
        "screen_source_sha256"=>bytes2hex(sha256(SCREEN_SOURCE)),
        "outer_source_sha256"=>bytes2hex(sha256(read(joinpath(FROZEN,"UnifiedOuter.jl"))))
    ])
    println("BADMM_OFFICIAL ",L," ",finish-start," ",
            result===nothing ? "none" : result.iterations," ",
            result===nothing ? "none" : result.final.emax);flush(stdout)
end

main(ARGS[1],ARGS[2],ARGS[3])
