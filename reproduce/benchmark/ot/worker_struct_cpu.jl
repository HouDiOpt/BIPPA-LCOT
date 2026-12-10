# CPU BADMM-2D with a separable kernel and an FP64 check at the requested tolerance.
const TOL=parse(Float64,ARGS[4])
const POLICY=get(ENV,"BADMM_POLICY","adaptive")
POLICY in ("adaptive","fixed") || error("BADMM_POLICY must be adaptive or fixed")
using LinearAlgebra, SHA
const FROZEN = get(ENV,"OT_FROZEN_CPU",joinpath(@__DIR__,"badmm_reference","cpu","guarded"))
include(joinpath(FROZEN,"UnifiedSolver.jl"))
const U = UnifiedSolver
BLAS.set_num_threads(1)
@assert VERSION==v"1.13.1" && Threads.nthreads()==1 && BLAS.get_num_threads()==1
const NATIVE_LIMIT_DEFAULT=3570.0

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
            print(io,"  ",jsonstr(key),": ",jsonval(val),i==length(fields) ? "\n" : ",\n")
        end
        print(io,"}\n")
    end
    mv(tmp,path;force=true)
end
rd(T,p)=(x=Vector{T}(undef,filesize(p)÷sizeof(T));read!(p,x);x)

# Body of the frozen UnifiedSolver.solve_structured, with tol forwarded (change (1)).
function solve_structured_tol(inp,L;maxit,limit,tol)
    started=time_ns()/1e9
    p,k,cd,pd,w=U.structured_setup(inp,L)
    cw=U.GateWork(L)
    update! = ()->U.cached_step!(k,w)
    gate! = ()->begin
        q=U.dual_screen_gate(k,p,cd,w,cw)
        (;screened=q.screened,branch=Symbol(q.branch),emax=q.eta)
    end
    adapt! = POLICY=="fixed" ? (branch->nothing) : branch -> U.apply_branch!(k,String(branch))
    remaining=isfinite(limit) ? max(.01,limit-(time_ns()/1e9-started)) : limit
    U.UnifiedOuter.run_outer!(k;update!,gate!,adapt!,
                              final! = ()->U.structured_final(k,p,cd),maxit,
                              limit=remaining,tol,record_events=false)
end

function main(folder,out,run_id)
    mkpath(out);prefix=joinpath(out,run_id);L=parse(Int,ARGS[5])
    limit=parse(Float64,get(ENV,"OT_LIMIT",string(NATIVE_LIMIT_DEFAULT)))
    a=rd(Float64,joinpath(folder,"a.bin"));b=rd(Float64,joinpath(folder,"b.bin"))
    rows=rd(Int64,joinpath(folder,"rows.bin")).+1;cols=rd(Int64,joinpath(folder,"cols.bin")).+1
    # Warm-up (as unified_cpu_window.jl warm("structured")) plus a short solve of the same size, discarded.
    w=U.SquaredGridInput(2,[.1,.2,.3,.4],[.4,.3,.2,.1],collect(1:4),collect(1:4))
    solve_structured_tol(w,2;maxit=2,limit=Inf,tol=TOL)
    solve_structured_tol(U.SquaredGridInput(L,a,b,rows,cols),L;maxit=1_000_000_000,limit=60.,tol=TOL);GC.gc()
    start=time_ns()/1e9
    result=nothing;point=nothing;err="";setup=NaN
    try
        inp=U.SquaredGridInput(L,a,b,rows,cols)
        setup=time_ns()/1e9-start
        result=solve_structured_tol(inp,L;maxit=1_000_000_000,limit=max(.01,limit-setup),tol=TOL)
        point=Main.compact_point((;k=result.k),inp)
    catch e
        err=sprint(showerror,e)
    end
    finish=time_ns()/1e9
    if point!==nothing
        for name in ("la","lb","alpha","beta")
            open(prefix*".$(name).bin","w") do io;write(io,Vector{Float64}(getproperty(point,Symbol(name))));end
        end
    end
    atomicjson(prefix*".solver.json",[
        "policy"=>POLICY,"method"=>"BADMM-2D CPU","precision"=>"float64","julia_version"=>string(VERSION),
        "status"=>(result===nothing ? "exception" : string(result.status)),
        "main_seconds"=>finish-start,"model_setup_seconds"=>setup,
        "iterations"=>(result===nothing ? 0 : result.iterations),
        "check_count"=>(result===nothing ? 0 : result.check_count),
        "screened_checks"=>(result===nothing ? 0 : result.screened),
        "cached_eta_p"=>(result===nothing ? NaN : result.final.eta_p),
        "cached_eta_d"=>(result===nothing ? NaN : result.final.eta_d),
        "cached_eta_g"=>(result===nothing ? NaN : result.final.eta_g),
        "tau"=>(point===nothing ? nothing : point.tau),"rho_final"=>(result===nothing ? NaN : result.k.rho),
        "tol"=>TOL,"rho_initial"=>0.1,"s"=>1.5,"check_frequency"=>5,
        "solver_source_md5_note"=>"UnifiedSolver.jl frozen, solve_structured body reproduced with tol",
        "solver_source_sha256"=>bytes2hex(sha256(read(joinpath(FROZEN,"UnifiedSolver.jl")))),
        "error"=>err])
end
main(ARGS[1],ARGS[2],ARGS[3])
