
const DUAL_FILE=normpath(joinpath(@__DIR__,"../dual_screen/benchmark.jl"))
definitions=first(split(read(DUAL_FILE,String),"\nfunction main_dual()"))
definitions=replace(definitions,"include(\"dual_gate.jl\")"=>"include(joinpath(dirname(DUAL_FILE),\"dual_gate.jl\"))")
include_string(Main,definitions,DUAL_FILE)

function main_representative()
 cls=ARGS[1];L=parse(Int,ARGS[2]);out=abspath(ARGS[3]);@assert !ispath(out);mkpath(out)
 @assert preflight_dual();println("FROZEN_PREFLIGHT_OK");flush(stdout)
 root=normpath(joinpath(@__DIR__,"../structured/inputs"))
 f1=joinpath(root,cls,"data$(L)_1001.csv");f2=joinpath(root,cls,"data$(L)_1002.csv")
 problem=load_sqsn_case(L,f1,f2);inp=SquaredGridInput(L,problem.a,problem.b,problem.rows,problem.columns)
 open(joinpath(out,"input.toml"),"w") do io
  TOML.print(io,Dict("file1"=>f1,"file2"=>f2,"sha256_1"=>bytes2hex(sha256(read(f1))),"sha256_2"=>bytes2hex(sha256(read(f2))),"rho0"=>.1,"s"=>1.5,"frequency"=>5,"metric"=>"ot_pdg_v1","threshold"=>1e-5))
 end
 write(joinpath(out,"executed_loop.jl"),dual_loop)

 warm=run_dualscreen(inp,L,"dual_screen";oracle=problem)
 CSV.write(joinpath(out,"warmup.csv"),DataFrame([warm.r]))
 reference=nothing;reference_hist=nothing;rowsout=NamedTuple[]
 for rep=1:4
  GC.gc();v=run_dualscreen(inp,L,"dual_screen";oracle=problem)
  dest=joinpath(out,"dual_screen-r$(rep)");mkpath(dest)
  r=(;class=cls,repeat=rep,v.r...);push!(rowsout,r)
  CSV.write(joinpath(dest,"history.csv"),DataFrame(v.hist))
  point=(;la=v.k.la,lb=v.k.lb,alpha=v.k.alpha,beta=v.k.beta,tau=v.k.tau,rho=v.k.rho,s=v.k.s,rows=v.k.cost.rows,cols=v.k.cost.cols,a=problem.a,b=problem.b,L)
  serialize(joinpath(dest,"point.jls"),point)
  open(joinpath(dest,"point.toml"),"w") do io;TOML.print(io,Dict(string(k)=>val for (k,val) in pairs(point)));end
  CSV.write(joinpath(out,"summary.csv.tmp"),DataFrame(rowsout));mv(joinpath(out,"summary.csv.tmp"),joinpath(out,"summary.csv");force=true)
  println("REPRESENTATIVE_RESULT ",r);flush(stdout)
  if v.r.status!="converged" || !v.r.external_pass;break;end
  if reference===nothing
   reference=deepcopy(v.k);reference_hist=v.hist
  else
   equalstate(reference,v.k)
   @assert [(h.iteration,h.rho,h.branch) for h in reference_hist]==[(h.iteration,h.rho,h.branch) for h in v.hist]
  end
 end
 open(joinpath(out,"validation.toml"),"w") do io
  TOML.print(io,Dict("frozen_solver_unmodified"=>true,"repetitions"=>length(rowsout),"identical_converged_core_and_history"=>true,"warmup_excluded"=>true))
 end
 println("CASE_COMPLETE");flush(stdout)
end
main_representative()
