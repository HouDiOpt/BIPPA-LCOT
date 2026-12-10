const SCREEN_FILE=normpath(joinpath(@__DIR__,"../screen/benchmark.jl"))
dual_base_text=first(split(read(SCREEN_FILE,String),"\nfunction preflight_screen()"))
dual_base_text=replace(dual_base_text,"include(\"gate.jl\")"=>"include(joinpath(dirname(SCREEN_FILE),\"gate.jl\"))")
include_string(Main,dual_base_text,SCREEN_FILE)
include("dual_gate.jl")

# Same loop, replace only checker dispatch and add counters/validation.
dual_loop="function run_dualscreen("*last(split(dual_base_text,"function run_screen("))
dual_loop=replace(dual_loop,"variant==\"cheap_screen\""=>"variant!=\"full_check\"",
 "maxpgerror=0."=>"maxpgerror=0.;btime=0.;bcalls=0;ecalls=0;dsaved=0",
 "d=screened_gate(k,p,cd,w,cw);cheap+="=>"d=variant==\"dual_screen\" ? dual_screen_gate(k,p,cd,w,cw) : screened_gate(k,p,cd,w,cw);cheap+=")
@assert count("if d.screened;skipped+=1;else;fullcount+=1;end",dual_loop)==1
dual_loop=replace(dual_loop,"if d.screened;skipped+=1;else;fullcount+=1;end"=>"""
if d.screened;skipped+=1;else;fullcount+=1;end
    if variant=="dual_screen"
     btime+=d.cheap_dual_seconds;bcalls+=d.bound_used;ecalls+=d.exact_dual_called;dsaved+=d.dual_saved
    else
     ecalls+=d.dual_seconds>0.
    end""")
dual_loop=replace(dual_loop,"f=full_gate(k,p,cd)\n    @assert f.branch==branch"=>"""
if variant=="dual_screen" && d.bound_used
     @assert d.bounds.lo<=ed<=d.bounds.hi (iter,d.bounds,ed)
    end
    f=full_gate(k,p,cd)
    @assert f.branch==branch""")
dual_loop=replace(dual_loop,"screened=d.screened,eta,"=>"""screened=d.screened,eta,
     dual_bound_used=variant=="dual_screen" && d.bound_used,
     dual_saved=variant=="dual_screen" && d.dual_saved,
     dual_lower=variant=="dual_screen" ? d.bounds.lo : NaN,
     dual_upper=variant=="dual_screen" ? d.bounds.hi : NaN,""")
dual_loop=replace(dual_loop,"screened_checks=skipped,"=>"cheap_dual_seconds=btime,dual_bound_calls=bcalls,exact_dual_calls=ecalls,avoided_dual_calls=dsaved,screened_checks=skipped,")
include_string(Main,dual_loop,joinpath(@__DIR__,"generated_dual_loop.jl"))

function preflight_dual()
 rng=MersenneTwister(250927)
 for L in (2,5,9),filtered in (false,true)
  rows=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷2)]) : collect(1:L^2)
  cols=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷3)]) : collect(1:L^2)
  scale=fastscale(rows,cols,L)
  C=[Float64((div(i-1,L)-div(j-1,L))^2+(mod(i-1,L)-mod(j-1,L))^2)/scale for i in rows,j in cols]
  a=rand(rng,length(rows));a/=sum(a);b=rand(rng,length(cols));b/=sum(b)
  oracle=(;C,a,b,rows,columns=cols);inp=SquaredGridInput(L,a,b,rows,cols)
  p,k,cd,pd,w=structured_setup(inp,L)
  for factor in (1e-8,1.,100.),rep=1:5
   k.alpha.=factor.*randn(rng,length(a));k.beta.=factor.*randn(rng,length(b))
   bounds=cheap_dual_bounds(k,cd,scale);ed=dense_pdg(k,oracle,cd).eta_d
   @assert bounds.lo<=ed<=bounds.hi (L,filtered,factor,bounds,ed)
  end
  base=run_dualscreen(inp,L,"pg_screen";oracle,maxit=100)
  trial=run_dualscreen(inp,L,"dual_screen";oracle,maxit=100,shadow=true)
  equalstate(base.k,trial.k)
  @assert [h.rho for h in base.hist]==[h.rho for h in trial.hist]
 end
 true
end

function main_dual()
 cls=ARGS[1];L=parse(Int,ARGS[2]);out=abspath(ARGS[3]);@assert !ispath(out);mkpath(out)
 write(joinpath(out,"executed_loop.jl"),dual_loop)
 @assert preflight_dual();println("DUAL_PREFLIGHT_OK");flush(stdout)
 f1=joinpath(STUDY,"data",cls,"data$(L)_1001.csv");f2=joinpath(STUDY,"data",cls,"data$(L)_1002.csv")
 problem=load_sqsn_case(L,f1,f2);inp=SquaredGridInput(L,problem.a,problem.b,problem.rows,problem.columns)
 open(joinpath(out,"input.toml"),"w") do io
  TOML.print(io,Dict("file1"=>f1,"file2"=>f2,"sha256_1"=>bytes2hex(sha256(read(f1))),"sha256_2"=>bytes2hex(sha256(read(f2))),"frequency"=>5))
 end
 # Frozen previous best is an independent reference, not the measured baseline.
 frozen=run_screen(inp,L,"cheap_screen";oracle=problem)
 rowsout=NamedTuple[]
 for rep=1:4,variant in (isodd(rep) ? ("pg_screen","dual_screen") : ("dual_screen","pg_screen"))
  GC.gc();v=run_dualscreen(inp,L,variant;oracle=problem)
  @assert v.r.status=="converged" && v.r.external_pass
  equalstate(frozen.k,v.k)
  @assert [h.iteration for h in frozen.hist]==[h.iteration for h in v.hist]
  @assert [h.rho for h in frozen.hist]==[h.rho for h in v.hist]
  dest=joinpath(out,"$(variant)-r$(rep)");mkpath(dest)
  r=(;class=cls,repeat=rep,v.r...);push!(rowsout,r)
  CSV.write(joinpath(dest,"history.csv"),DataFrame(v.hist))
  point=(;la=v.k.la,lb=v.k.lb,alpha=v.k.alpha,beta=v.k.beta,tau=v.k.tau,rho=v.k.rho,s=v.k.s,rows=v.k.cost.rows,cols=v.k.cost.cols,a=problem.a,b=problem.b,L)
  serialize(joinpath(dest,"point.jls"),point)
  open(joinpath(dest,"point.toml"),"w") do io;TOML.print(io,Dict(string(k)=>val for (k,val) in pairs(point)));end
  CSV.write(joinpath(out,"summary.csv.tmp"),DataFrame(rowsout));mv(joinpath(out,"summary.csv.tmp"),joinpath(out,"summary.csv");force=true)
  println("DUAL_RESULT ",r);flush(stdout)
 end
 shadow=run_dualscreen(inp,L,"dual_screen";oracle=problem,shadow=true);equalstate(frozen.k,shadow.k)
 CSV.write(joinpath(out,"shadow.csv"),DataFrame([shadow.r]))
 CSV.write(joinpath(out,"shadow_history.csv"),DataFrame(shadow.hist))
 open(joinpath(out,"validation.toml"),"w") do io
  TOML.print(io,Dict("same_frozen_core_state"=>true,"same_rho_stop_history"=>true,"all_shadow_intervals_contain_full_values"=>true,"all_dual_bounds_contain_full_values"=>true,"all_screened_rejections_and_rho_branches_match_full"=>true,"repetitions_per_arm"=>4))
 end
 println("DUAL_COMPARISON_COMPLETE");flush(stdout)
end
main_dual()
