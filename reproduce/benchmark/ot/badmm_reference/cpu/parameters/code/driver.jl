using MKL,LinearAlgebra,CSV,DataFrames,TOML,Serialization,Random,SHA,Statistics
include("../../julia/optimized_badmm/reference/solver.jl")
include("../../julia/optimized_badmm/OptimizedBADMM.jl")
include("../../julia/optimized_badmm/inputs/sqsn_data.jl")
include("FastKernel.jl")
using .FastKernel
BLAS.set_num_threads(1)
const ROOT=dirname(@__DIR__)
function validate()
 Random.seed!(123);a=rand(6);a/=sum(a);b=rand(9);b/=sum(b);C=rand(6,9)
 rows=NamedTuple[]
 for s in (.5,1.,1.5,1.8), adaptive in (false,true)
  p=PreparedProblem(C,a,b,.03,s);k=Kernel(p);st=OptimizedBADMM.State(p);w=OptimizedBADMM.Workspace(p,st)
  for j=1:100
   if adaptive && j in (25,60)
    rho=j==25 ? .06 : .03;setrho!(k,p,rho);p=PreparedProblem(C,a,b,rho,s)
   end
   advance!(k,p);OptimizedBADMM.step!(st,p,w,OptimizedBADMM.normalize_columns!,OptimizedBADMM.normalize_columns!)
   d=measure!(k,p);ref=OptimizedBADMM.measure!(st,p,w)
   e=max(norm(k.P-exp.(st.logY)),norm(k.alpha-(st.alpha.+st.beta[end])),norm(k.beta-(st.beta.-st.beta[end])),abs(d.eta_all-ref.eta_all))
   # Check the relaxed unscaled split multiplier modulo its constant gauge too.
   z=-k.rho*k.lt;zr=vec(st.Z);e=max(e,norm((z.-z[end])-(zr.-zr[end])))
   @assert e<1e-9
   push!(rows,(;s,adaptive,j,error=e))
  end
 end
 CSV.write(joinpath(ROOT,"reports/validation.csv"),DataFrame(rows));println("VALIDATION_PASS");flush(stdout)
end
function loadcase(cfg)
 cls=cfg["class"];size=cfg["size"];ids=cfg["ids"]
 load_sqsn_case(size,joinpath(ROOT,"data",cls,"data$(size)_$(ids[1]).csv"),joinpath(ROOT,"data",cls,"data$(size)_$(ids[2]).csv"))
end
function solve(problem,cfg,out)
 start=time_ns();p=PreparedProblem(problem.C,problem.a,problem.b,cfg["rho"],cfg["s"]);k=Kernel(p)
 restart=get(cfg,"restart",false);adaptive=get(cfg,"adaptive",false)
 anchor=restart ? deepcopy(k) : nothing;candidate=restart ? deepcopy(k) : nothing
 hist=NamedTuple[];events=NamedTuple[];lastscore=Inf;status="iteration_limit";maxit=get(cfg,"max_iterations",20000)
 for j=1:maxit
  advance!(k,p)
  if j==1 || j%20==0 || j==maxit || (time_ns()-start)/1e9>=cfg["max_seconds"]
   d=measure!(k,p);sec=(time_ns()-start)/1e9
   push!(hist,(;iteration=j,seconds=sec,rho=k.rho,d...))
   if d.eta_all<=1e-5;status="converged";break;end
   if sec>=cfg["max_seconds"];status="time_limit";break;end
   if j==maxit;break;end
   if j%100==0
    score=mean(x.eta_all for x in hist if x.iteration>j-100)
    accepted=restart && isfinite(lastscore) && score>.8lastscore && restart!(k,p,anchor,candidate,d.eta_all)
    if restart
     for f in (:P,:alpha,:beta,:lt,:t);copyto!(getfield(anchor,f),getfield(k,f));end
     anchor.rho=k.rho
    end
    push!(events,(;iteration=j,event="restart_check",rho=k.rho,accepted));lastscore=score
   end
   if adaptive && j%20==0
    opt=max(d.eta_c,d.eta_g);rho=k.rho
    if d.eta_p>5opt;rho=min(.3,1.2rho);elseif d.eta_p<opt/5;rho=max(.003,rho/1.2);end
    if rho!=k.rho
     push!(events,(;iteration=j,event="rho_change",rho,accepted=true));setrho!(k,p,rho)
    end
   end
  end
 end
 seconds=(time_ns()-start)/1e9
 S=p.C.-reshape(k.alpha,:,1).-reshape(k.beta,1,:)
 audit=relative_kkt(k.P,k.alpha,k.beta,S,p)
 @assert abs(audit.eta_all-last(hist).eta_all)<1e-12
 @assert status!="converged" || audit.eta_all<=1e-5
 if out!==nothing
  CSV.write(joinpath(out,"history.csv"),DataFrame(hist))
  if !isempty(events);CSV.write(joinpath(out,"events.csv"),DataFrame(events));end
  serialize(joinpath(out,"point.jls"),(;P=k.P,alpha=k.alpha,beta=k.beta,audit))
 end
 (;seconds,iterations=last(hist).iteration,status,final_rho=k.rho,audit...)
end
function main()
 if ARGS==["validate"];validate();return;end
 cfg=TOML.parsefile(ARGS[1]);out=abspath(ARGS[2]);@assert !ispath(out);mkpath(out);cp(ARGS[1],joinpath(out,"config.toml"));cp(@__FILE__,joinpath(out,"driver.jl"));cp(joinpath(@__DIR__,"FastKernel.jl"),joinpath(out,"FastKernel.jl"))
 warm=Dict("rho"=>.03,"s"=>1.,"max_seconds"=>10.,"max_iterations"=>2)
 solve((C=[0. 1.;1. 0.],a=[.4,.6],b=[.5,.5]),warm,nothing)
 rows=NamedTuple[]
 for t in cfg["trial"]
  c=merge(cfg["defaults"],t);name=c["name"];d=joinpath(out,name);mkpath(d)
  problem=loadcase(c);GC.gc();println("START ",name);flush(stdout)
  result=solve(problem,c,d)
  row=(;name,class=c["class"],size=c["size"],ids=join(c["ids"],"/"),m=length(problem.a),n=length(problem.b),rho=c["rho"],s=c["s"],adaptive=get(c,"adaptive",false),restart=get(c,"restart",false),result...)
  push!(rows,row);CSV.write(joinpath(out,"summary.csv"),DataFrame(rows));println("DONE ",row);flush(stdout)
 end
end
if abspath(PROGRAM_FILE)==@__FILE__;main();end
