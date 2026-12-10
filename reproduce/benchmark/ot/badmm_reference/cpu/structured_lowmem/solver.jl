# Same frozen dual_screen numerical loop for every square-grid resolution.
# This file defines functions only: no data are loaded and no solve is started.
const LOWMEM_ROOT=normpath(joinpath(@__DIR__,".."))
const DUAL_FILE=joinpath(LOWMEM_ROOT,"dual_screen/benchmark.jl")

using SHA, TOML
function verify_frozen_sources()
    lock=TOML.parsefile(joinpath(@__DIR__,"sources.toml"))
    for (relative,expected) in lock["sha256"]
        path=normpath(joinpath(LOWMEM_ROOT,relative))
        bytes2hex(sha256(read(path)))==expected || error("Frozen source changed: $relative")
    end
    nothing
end
verify_frozen_sources()
defs=first(split(read(DUAL_FILE,String),"\nfunction preflight_dual()"))
defs=replace(defs,"include(\"dual_gate.jl\")"=>"include(joinpath(dirname(DUAL_FILE),\"dual_gate.jl\"))")
include_string(Main,defs,DUAL_FILE)

function structured_final(k,p,cd)
    g=pg_structured(k,p)
    (;g...,eta_d=dual_structured(k,p,cd))
end

# Capture a COMPLETE accepted gate, never a cheap rejection. In the frozen
# full_gate, skipping the dual evaluation implies eta_g>1e-5 and cannot accept.
# For TL/iteration-limit returns, check the actual returned state separately:
# the last loop check can precede a final rho change.
lowmem_loop=replace(dual_loop,"function run_dualscreen("=>"function run_lowmem(")
function replace_once(source,old,new)
    count(old,source)==1 || error("Unexpected frozen loop anchor: $old")
    replace(source,old=>new)
end
lowmem_loop=replace_once(lowmem_loop,";oracle,maxit=20000", ";oracle=nothing,maxit=20000")
lowmem_loop=replace_once(lowmem_loop,"t0=time_ns();p,k,cd,pd,w=structured_setup(inp,L)",
    "final_metrics=nothing; t0=time_ns();p,k,cd,pd,w=structured_setup(inp,L)")
lowmem_loop=replace_once(lowmem_loop,
    "if !d.screened && eta<=1e-5;state=\"converged\";break;end",
    "if !d.screened && eta<=1e-5;final_metrics=d.d;state=\"converged\";break;end")
lowmem_loop=replace_once(lowmem_loop,"audit=dense_pdg(k,oracle,1+norm(oracle.C))",
    "audit=final_metrics===nothing ? structured_final(k,p,cd) : final_metrics")
lowmem_loop=replace_once(lowmem_loop,"external_pass=pass,", "pdg_pass=pass,metrics_from_stopping_gate=final_metrics!==nothing,")
lowmem_loop=replace_once(lowmem_loop,"audit_seconds_excluded=auditsec,", "final_check_seconds_excluded=auditsec,")
include_string(Main,lowmem_loop,joinpath(@__DIR__,"generated_lowmem_loop.jl"))

# Same author preprocessing as load_sqsn_case: column-major vectorization,
# normalization, >1e-14 filtering and renormalization. structured_setup uses
# the exact maximum squared distance on the retained supports.
function load_grid_input(L::Int,file1::String,file2::String)
    2<=L<=4096 || throw(ArgumentError("Unsupported square-grid resolution"))
    function read_mass(file)
        img=readdlm(file,',',Float64)
        size(img)==(L,L) || throw(ArgumentError("Expected an L by L image: $file"))
        all(isfinite,img) && all(>=(0),img) && sum(img)>0 ||
            throw(ArgumentError("Images must have finite nonnegative entries and positive total mass"))
        # Exactly the author's image_2_prob arithmetic; inspect shape without
        # reading the file twice. vec shares the L by L image buffer.
        p=vec(img);p./=sum(p);p
    end
    a=read_mass(file1);b=read_mass(file2)
    rows=findall(>(1e-14),a);cols=findall(>(1e-14),b)
    a=a[rows];b=b[cols];a./=sum(a);b./=sum(b)
    SquaredGridInput(L,a,b,rows,cols)
end

function compact_point(v,inp)
    k=v.k
    (;la=k.la,lb=k.lb,ell=k.ell,alpha=k.alpha,beta=k.beta,tau=k.tau,
      rho=k.rho,s=k.s,rows=k.cost.rows,cols=k.cost.cols,a=inp.a,b=inp.b,L=inp.L)
end

function warm_lowmem()
    inp=SquaredGridInput(2,[.1,.2,.3,.4],[.4,.3,.2,.1],collect(1:4),collect(1:4))
    # Compile both normal convergence and nonconverged-return paths. No dense
    # oracle and no full-size reference state remain resident for measurement.
    run_lowmem(inp,2,"dual_screen";maxit=2000,limit=Inf)
    run_lowmem(inp,2,"dual_screen";maxit=1,limit=Inf)
    nothing
end
