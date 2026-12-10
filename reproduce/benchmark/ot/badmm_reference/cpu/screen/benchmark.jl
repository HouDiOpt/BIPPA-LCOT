const INIT_FILE=normpath(joinpath(@__DIR__,"../structured_init/benchmark.jl"))
screen_base_text=first(split(read(INIT_FILE,String),"\nfunction check_cost("))
screen_base_text=replace(screen_base_text,"include(\"structured_init.jl\")"=>"include(joinpath(dirname(INIT_FILE),\"structured_init.jl\"))")
include_string(Main,screen_base_text,INIT_FILE)
include("gate.jl")

function run_screen(inp,L,variant;oracle,maxit=20000,limit=1800.,shadow=false)
 t0=time_ns();p,k,cd,pd,w=structured_setup(inp,L)
 cw=variant=="cheap_screen" ? GateWork(L) : nothing
 setup=(time_ns()-t0)/1e9;updates=0.;checks=0.;cheap=0.;dual=0.;full=0.;adapt=0.
 skipped=0;fullcount=0;hist=NamedTuple[];state="iteration_limit";maxpgerror=0.
 for iter=1:maxit
  t=time_ns();cached_step!(k,w);updates+=(time_ns()-t)/1e9
  if iter==1 || iter%5==0 || iter==maxit
   t=time_ns();rho=k.rho
   if variant=="cheap_screen"
    d=screened_gate(k,p,cd,w,cw);cheap+=d.cheap_seconds;dual+=d.dual_seconds;full+=d.full_seconds
    if d.screened;skipped+=1;else;fullcount+=1;end
    branch=d.branch;eta=d.eta
   else
    f=full_gate(k,p,cd);d=(;screened=false,branch=f.branch,eta=f.eta,d=f.d)
    branch=f.branch;eta=f.eta;fullcount+=1;full+=(time_ns()-t)/1e9
   end
   checks+=(time_ns()-t)/1e9
   if shadow && variant=="cheap_screen"
    # Validation run only, NEVER a reported timing sample.
    g=pg_structured(k,p);ed=dual_structured(k,p,cd);b=d.band
    @assert b.p_lo<=g.eta_p<=b.p_hi (iter,b,g)
    @assert b.g_lo<=g.eta_g<=b.g_hi (iter,b,g)
    f=full_gate(k,p,cd)
    @assert f.branch==branch (iter,f.branch,branch)
    if d.screened;@assert f.eta>1e-5;end
    maxpgerror=max(maxpgerror,abs(g.eta_p-b.eta_p),abs(g.eta_g-b.eta_g))
   end
   push!(hist,(;iteration=iter,rho,branch,screened=d.screened,eta,
     eta_p=d.screened ? NaN : d.d.eta_p,eta_d=d.screened ? NaN : d.d.eta_d,eta_g=d.screened ? NaN : d.d.eta_g))
   if !d.screened && eta<=1e-5;state="converged";break;end
   if (time_ns()-t0)/1e9>limit;state="time_limit";break;end
   if iter%5==0;t=time_ns();apply_branch!(k,branch);adapt+=(time_ns()-t)/1e9;end
  end
 end
 sec=(time_ns()-t0)/1e9
 t=time_ns();audit=dense_pdg(k,oracle,1+norm(oracle.C));auditsec=(time_ns()-t)/1e9
 pass=max(audit.eta_p,audit.eta_d,audit.eta_g)<=1e-5
 if state=="converged";@assert pass;end
 r=(;variant,size=L,iterations=last(hist).iteration,seconds=sec,setup_seconds=setup,update_seconds=updates,
  check_seconds=checks,cheap_seconds=cheap,exact_dual_seconds=dual,full_check_seconds=full,
  screened_checks=skipped,full_checks=fullcount,adapt_seconds=adapt,status=state,external_pass=pass,
  audit_seconds_excluded=auditsec,max_shadow_pg_error=maxpgerror,audit...)
 (;r,k,hist)
end

function preflight_screen()
 rng=MersenneTwister(250926)
 for L in (2,5,9),filtered in (false,true)
  rows=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷2)]) : collect(1:L^2)
  cols=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷3)]) : collect(1:L^2)
  scale=fastscale(rows,cols,L)
  C=[Float64((div(i-1,L)-div(j-1,L))^2+(mod(i-1,L)-mod(j-1,L))^2)/scale for i in rows,j in cols]
  a=rand(rng,length(rows));a/=sum(a);b=rand(rng,length(cols));b/=sum(b)
  oracle=(;C,a,b,rows,columns=cols);inp=SquaredGridInput(L,a,b,rows,cols)
  p,k,cd,pd,w=structured_setup(inp,L);cw=GateWork(L)
  for iter=1:60
   cached_step!(k,w);s=cheap_pg(k,p,w,cw);g=pg_structured(k,p);d=dense_pdg(k,p,cd)
   @assert s.p_lo<=g.eta_p<=s.p_hi && s.g_lo<=g.eta_g<=s.g_hi
   @assert s.p_lo<=d.eta_p<=s.p_hi && s.g_lo<=d.eta_g<=s.g_hi
  end
  base=run_screen(inp,L,"full_check";oracle,maxit=100)
  trial=run_screen(inp,L,"cheap_screen";oracle,maxit=100,shadow=true)
  equalstate(base.k,trial.k)
  @assert [h.rho for h in base.hist]==[h.rho for h in trial.hist]
 end
 true
end

function main_screen()
 cls=ARGS[1];L=parse(Int,ARGS[2]);out=abspath(ARGS[3]);@assert !ispath(out);mkpath(out)
 @assert preflight_screen();println("SCREEN_PREFLIGHT_OK");flush(stdout)
 f1=joinpath(STUDY,"data",cls,"data$(L)_1001.csv");f2=joinpath(STUDY,"data",cls,"data$(L)_1002.csv")
 problem=load_sqsn_case(L,f1,f2);inp=SquaredGridInput(L,problem.a,problem.b,problem.rows,problem.columns)
 open(joinpath(out,"input.toml"),"w") do io
  TOML.print(io,Dict("file1"=>f1,"file2"=>f2,"sha256_1"=>bytes2hex(sha256(read(f1))),"sha256_2"=>bytes2hex(sha256(read(f2))),"frequency"=>5,"screen_epsilon"=>1e-8))
 end
 # Frozen reference verifies that the extracted full-check driver matches.
 frozen=run_init(inp,L,"structured_pdg";setupfn=structured_setup,oracle=problem)
 rowsout=NamedTuple[]
 for rep=1:4,variant in (isodd(rep) ? ("full_check","cheap_screen") : ("cheap_screen","full_check"))
  GC.gc();v=run_screen(inp,L,variant;oracle=problem)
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
  println("SCREEN_RESULT ",r);flush(stdout)
 end
 # Separate shadow run audits every interval/branch/rejection at current points.
 shadow=run_screen(inp,L,"cheap_screen";oracle=problem,shadow=true);equalstate(frozen.k,shadow.k)
 CSV.write(joinpath(out,"shadow.csv"),DataFrame([shadow.r]))
 open(joinpath(out,"validation.toml"),"w") do io
  TOML.print(io,Dict("same_frozen_core_state"=>true,"same_rho_stop_history"=>true,"all_shadow_intervals_contain_full_values"=>true,"all_screened_rejections_and_rho_branches_match_full"=>true,"max_shadow_pg_error"=>shadow.r.max_shadow_pg_error,"repetitions_per_arm"=>4))
 end
 println("SCREEN_COMPARISON_COMPLETE");flush(stdout)
end
main_screen()
