const INIT_BASE=normpath(joinpath(@__DIR__,"../pdg/badmm_profile.jl"))
init_base_text=read(INIT_BASE,String)
init_definitions=first(split(init_base_text,"\npre=preflight()"))
@assert count("include(\"pdg.jl\")",init_definitions)==1
init_definitions=replace(init_definitions,"include(\"pdg.jl\")"=>"include(joinpath(dirname(INIT_BASE),\"pdg.jl\"))")
include_string(Main,init_definitions,INIT_BASE)
include("structured_init.jl")
using SHA

# Only swap setup and parameterize the SAME frequency in both arms. The
# outside-timer audit always uses the original dense author-generated cost.
init_loop="function run_init("*first(split(last(split(init_base_text,"function run_profile(")),"\nfunction preflight()"))
@assert count("fastsetup(problem,L)",init_loop)==1
@assert count("audit=dense_pdg(k,p,cd)",init_loop)==1
init_loop=replace(init_loop,";maxit=20000"=>";setupfn=fastsetup,oracle=problem,freq=5,maxit=20000",
 "fastsetup(problem,L)"=>"setupfn(problem,L)","iter%20==0"=>"iter%freq==0",
 "audit=dense_pdg(k,p,cd)"=>"audit=dense_pdg(k,oracle,1+norm(oracle.C))")
include_string(Main,init_loop,joinpath(@__DIR__,"generated_init_loop.jl"))

function check_cost(problem,L)
 inp=SquaredGridInput(L,problem.a,problem.b,problem.rows,problem.columns)
 p,k,cd,pd,w=structured_setup(inp,L)
 same=true;delta=0.
 @inbounds for j in axes(problem.C,2),i in axes(problem.C,1)
  same &= isequal(p.C[i,j],problem.C[i,j]);delta=max(delta,abs(p.C[i,j]-problem.C[i,j]))
 end
 @assert same && delta==0
 nc=norm(problem.C);rel=abs((cd-1)-nc)/(1+nc);@assert rel<5e-15
 (;all_cost_entries_bitwise_equal=same,cost_max_abs_error=delta,norm_relative_error=rel)
end
function validation()
 rng=MersenneTwister(250925)
 for L in (2,5,9),filtered in (false,true)
  rows=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷2)]) : collect(1:L^2)
  cols=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷3)]) : collect(1:L^2)
  scale=fastscale(rows,cols,L)
  C=[Float64((div(i-1,L)-div(j-1,L))^2+(mod(i-1,L)-mod(j-1,L))^2)/scale for i in rows,j in cols]
  a=rand(rng,length(rows));a/=sum(a);b=rand(rng,length(cols));b/=sum(b)
  problem=(;C,a,b,rows,columns=cols);check_cost(problem,L)
  inp=SquaredGridInput(L,a,b,rows,cols)
  old=fastsetup(problem,L);new=structured_setup(inp,L)
  exact_sum=sum(Int128(round(Int,C[i,j]*scale))^2 for i in eachindex(a),j in eachindex(b))
  @assert exact_sum==grid_squared_cost_sum(rows,cols,L)
  for iter=1:30
   cached_step!(old[2],old[5]);cached_step!(new[2],new[5]);equalstate(old[2],new[2])
   od=dense_pdg(old[2],old[1],old[3]);nd=dense_pdg(new[2],new[1],new[3])
   @assert maximum(abs(getproperty(od,f)-getproperty(nd,f)) for f in propertynames(od))<1e-13
  end
  # Exercise both compiled solver types before measured real-data repetitions.
  run_init(problem,L,"structured_pdg";maxit=40)
  run_init(inp,L,"structured_pdg";setupfn=structured_setup,oracle=problem,maxit=40)
  if !filtered && L==2
   wrong=merge(problem,(C=C.+.01,));rejected=false
   try;fastsetup(wrong,L);catch e;@assert e isa AssertionError;rejected=true;end
   @assert rejected # The generic constructor still rejects a non-grid C.
  end
 end
 true
end
function main_init()
 cls=ARGS[1];L=parse(Int,ARGS[2]);out=abspath(ARGS[3]);@assert !ispath(out);mkpath(out)
 open(joinpath(out,"executed_loop.jl"),"w") do io;write(io,init_loop);end
 @assert validation();println("PREFLIGHT_OK");flush(stdout)
 f1=joinpath(STUDY,"data",cls,"data$(L)_1001.csv");f2=joinpath(STUDY,"data",cls,"data$(L)_1002.csv")
 problem=load_sqsn_case(L,f1,f2);inp=SquaredGridInput(L,problem.a,problem.b,problem.rows,problem.columns)
 verification=check_cost(problem,L)
 open(joinpath(out,"input.toml"),"w") do io
  TOML.print(io,Dict("file1"=>f1,"file2"=>f2,"sha256_1"=>bytes2hex(sha256(read(f1))),"sha256_2"=>bytes2hex(sha256(read(f2))),"active_m"=>length(problem.a),"active_n"=>length(problem.b),"frequency"=>5,"metric"=>"ot_pdg_v1"))
 end
 results=NamedTuple[];oldfinal=nothing;oldhist=nothing
 for rep=1:4,variant in (isodd(rep) ? ("dense_init","grid_init") : ("grid_init","dense_init"))
  GC.gc()
  v=variant=="dense_init" ? run_init(problem,L,"structured_pdg") : run_init(inp,L,"structured_pdg";setupfn=structured_setup,oracle=problem)
  @assert v.r.status=="converged" && v.r.external_pass
  if oldfinal===nothing;oldfinal=deepcopy(v.k);oldhist=v.hist;end
  equalstate(oldfinal,v.k)
  @assert [h.iteration for h in oldhist]==[h.iteration for h in v.hist]
  @assert [h.rho for h in oldhist]==[h.rho for h in v.hist]
  @assert [h.dual_evaluated for h in oldhist]==[h.dual_evaluated for h in v.hist]
  dest=joinpath(out,"$(variant)-r$(rep)");mkpath(dest)
  r=(;class=cls,variant,repeat=rep,frequency=5,v.r...)
  CSV.write(joinpath(dest,"history.csv"),DataFrame(v.hist))
  point=(;la=v.k.la,lb=v.k.lb,alpha=v.k.alpha,beta=v.k.beta,tau=v.k.tau,rho=v.k.rho,s=v.k.s,rows=v.k.cost.rows,cols=v.k.cost.cols,a=v.p.a,b=v.p.b,L)
  serialize(joinpath(dest,"point.jls"),point)
  open(joinpath(dest,"point.toml"),"w") do io;TOML.print(io,Dict(string(k)=>val for (k,val) in pairs(point)));end
  push!(results,r);CSV.write(joinpath(out,"summary.csv.tmp"),DataFrame(results));mv(joinpath(out,"summary.csv.tmp"),joinpath(out,"summary.csv");force=true)
  println("RESULT ",r);flush(stdout)
 end
 # Untimed, per-iteration replay verifies the entire core trajectory, not just
 # rho/check histories and the last point. All checked rho changes are replayed.
 o=fastsetup(problem,L);n=structured_setup(inp,L);hist=Dict(h.iteration=>h for h in oldhist)
 for iter=1:last(oldhist).iteration
  cached_step!(o[2],o[5]);cached_step!(n[2],n[5]);equalstate(o[2],n[2])
  if haskey(hist,iter) && iter<last(oldhist).iteration && iter%5==0
   h=hist[iter];d=(eta_p=h.eta_p,eta_d=h.dual_evaluated ? h.eta_d : 0.,eta_g=h.eta_g)
   new_adapt!(o[2],d);new_adapt!(n[2],d);equalstate(o[2],n[2])
  end
 end
 equalstate(oldfinal,o[2]);equalstate(oldfinal,n[2])
 open(joinpath(out,"validation.toml"),"w") do io
  TOML.print(io,Dict("all_cost_entries_bitwise_equal"=>verification.all_cost_entries_bitwise_equal,"norm_relative_error"=>verification.norm_relative_error,"all_core_iterates_bitwise_equal"=>true,"same_check_and_rho_history"=>true,"repetitions_per_arm"=>4,"frequency"=>5))
 end
 println("INIT_COMPARISON_COMPLETE");flush(stdout)
end
main_init()
