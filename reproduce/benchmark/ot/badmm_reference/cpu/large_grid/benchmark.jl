# Frozen dual-screen loop. Only final untimed audit dispatch is adapted.
const DUAL_FILE=normpath(joinpath(@__DIR__,"../dual_screen/benchmark.jl"))
defs=first(split(read(DUAL_FILE,String),"\nfunction preflight_dual()"))
defs=replace(defs,"include(\"dual_gate.jl\")"=>"include(joinpath(dirname(DUAL_FILE),\"dual_gate.jl\"))")
include_string(Main,defs,DUAL_FILE)

function structured_final(k,p,cd)
 g=pg_structured(k,p);(;g...,eta_d=dual_structured(k,p,cd))
end
anchor="audit=dense_pdg(k,oracle,1+norm(oracle.C))"
@assert count(anchor,dual_loop)==1
large_loop=replace(dual_loop,"function run_dualscreen("=>"function run_large(",anchor=>"audit=structured_final(k,p,cd)")
include_string(Main,large_loop,joinpath(@__DIR__,"executed_loop.jl"))

function input_grid(cls,L)
 root=joinpath(@__DIR__, "inputs")
 f1=joinpath(root,cls,"data$(L)_1001.csv");f2=joinpath(root,cls,"data$(L)_1002.csv")
 a=image_2_prob(f1);b=image_2_prob(f2)
 rows=findall(>(1e-14),a);cols=findall(>(1e-14),b)
 a=a[rows];b=b[cols];a./=sum(a);b./=sum(b)
 inp=SquaredGridInput(L,a,b,rows,cols)
 (inp,Dict(f1=>bytes2hex(sha256(read(f1))),f2=>bytes2hex(sha256(read(f2)))))
end

function validate_and_warm()
 inp,_=input_grid("WhiteNoise",32)
 root=joinpath(@__DIR__, "inputs", "WhiteNoise")
 old=load_sqsn_case(32,joinpath(root,"data32_1001.csv"),joinpath(root,"data32_1002.csv"))
 ref=run_dualscreen(inp,32,"dual_screen";oracle=old,maxit=200,limit=30.)
 new=run_large(inp,32,"dual_screen";oracle=nothing,maxit=200,limit=30.)
 equalstate(ref.k,new.k)
 @assert [(h.iteration,h.rho,h.branch) for h in ref.hist]==[(h.iteration,h.rho,h.branch) for h in new.hist]
 @assert ref.r.iterations==new.r.iterations && ref.r.status==new.r.status
 @assert maximum(abs(getproperty(ref.r,f)-getproperty(new.r,f)) for f in (:eta_p,:eta_d,:eta_g))<1e-10
 (;same_state=true,same_history=true,iterations=ref.r.iterations)
end

function main()
 cls=ARGS[1];L=parse(Int,ARGS[2]);out=abspath(ARGS[3]);limit=parse(Float64,ARGS[4])
 @assert L in (256,512) && !ispath(out);mkpath(out)
 validation=validate_and_warm()
 open(joinpath(out,"warmup_validation.toml"),"w") do io;TOML.print(io,Dict(string(k)=>v for (k,v) in pairs(validation)));end
 inp,hashes=input_grid(cls,L)
 write(joinpath(out,"executed_loop.jl"),large_loop)
 open(joinpath(out,"input.toml"),"w") do io
  TOML.print(io,Dict("files"=>hashes,"rho0"=>.1,"s"=>1.5,"frequency"=>5,"threshold"=>1e-5,"schema"=>"ot_pdg_v1","L"=>L))
 end
 GC.gc();println("START_LARGE ",cls," ",L);flush(stdout)
 v=run_large(inp,L,"dual_screen";oracle=nothing,limit=limit)
 # Persist candidate and numerical status before the independent external audit.
 point=(;la=v.k.la,lb=v.k.lb,alpha=v.k.alpha,beta=v.k.beta,tau=v.k.tau,rho=v.k.rho,s=v.k.s,
     rows=v.k.cost.rows,cols=v.k.cost.cols,a=inp.a,b=inp.b,L)
 serialize(joinpath(out,"point.jls"),point)
 open(joinpath(out,"point.toml"),"w") do io;TOML.print(io,Dict(string(k)=>x for (k,x) in pairs(point)));end
 CSV.write(joinpath(out,"history.csv"),DataFrame(v.hist))
 CSV.write(joinpath(out,"summary.csv"),DataFrame([(;class=cls,repetitions=1,audit_kind="structured_pending_independent",v.r...)]))
 println("LARGE_RESULT ",v.r);flush(stdout)
end
main()
