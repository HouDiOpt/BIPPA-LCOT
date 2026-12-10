include(joinpath(@__DIR__,"../optimized/implementation.jl"))
include("pdg.jl")
using Statistics
function run_profile(problem,L,mode;maxit=20000,limit=1800.)
 t0=time_ns();p,k,cd,pd,w=fastsetup(problem,L);setup=(time_ns()-t0)/1e9
 updates=0.;checks=0.;pgtime=0.;dualtime=0.;adapt=0.;skipped=0;hist=NamedTuple[];state="iteration_limit"
 for iter=1:maxit
  t=time_ns();cached_step!(k,w);updates+=(time_ns()-t)/1e9
  if iter==1 || iter%20==0 || iter==maxit
   t=time_ns();rho=k.rho;dual_evaluated=true
   if mode=="legacy"
    d=zero_check(k,p,cd,pd);eta=d.eta_all
   elseif mode=="dense_pdg"
    d=dense_pdg(k,p,cd);eta=max(d.eta_p,d.eta_d,d.eta_g)
   else
    g=pg_structured(k,p);pgtime+=(time_ns()-t)/1e9
    # A failed gap precludes stopping. ep<eg/5 also proves the unchanged
    # decrease-rho branch for every ed>=0. No need to evaluate ed here.
    dual_evaluated=!(g.eta_g>1e-5+1e-9 && g.eta_p<g.eta_g/5-1e-9)
    td=time_ns();ed=dual_evaluated ? dual_structured(k,p,cd) : 0.;dualtime+=(time_ns()-td)/1e9
    skipped+=!dual_evaluated
    d=(;g...,eta_d=ed);eta=max(d.eta_p,d.eta_d,d.eta_g)
    # Dense fallback near either termination boundary or an adaptive-rho
    # branch boundary. This numerical guard is not interval certification.
    opt=max(ed,g.eta_g)
    if abs(eta-1e-5)<1e-9 || min(abs(g.eta_p-5opt),abs(g.eta_p-opt/5))<1e-10
     d=dense_pdg(k,p,cd);eta=max(d.eta_p,d.eta_d,d.eta_g)
    end
   end
   ct=(time_ns()-t)/1e9;checks+=ct
   push!(hist,(;iteration=iter,rho,eta,eta_p=d.eta_p,eta_d=dual_evaluated ? d.eta_d : NaN,eta_g=d.eta_g,dual_evaluated,check_seconds=ct))
   if eta<=1e-5;state="converged";break;end
   if (time_ns()-t0)/1e9>limit;state="time_limit";break;end
   if iter%20==0
    t=time_ns();mode=="legacy" ? adapt!(k,d) : new_adapt!(k,d);adapt+=(time_ns()-t)/1e9
   end
  end
 end
 sec=(time_ns()-t0)/1e9
 # Independent Float64 dense common oracle is excluded from solver timing.
 t=time_ns();audit=dense_pdg(k,p,cd);auditsec=(time_ns()-t)/1e9
 if mode!="legacy" && state=="converged";@assert max(audit.eta_p,audit.eta_d,audit.eta_g)<=1e-5;end
 r=(;method="badmm_"*mode,size=L,iterations=last(hist).iteration,seconds=sec,setup_seconds=setup,update_seconds=updates,
   check_seconds=checks,pg_seconds=pgtime,dual_seconds=dualtime,skipped_dual_checks=skipped,adapt_seconds=adapt,check_fraction=checks/sec,status=state,
   external_pass=max(audit.eta_p,audit.eta_d,audit.eta_g)<=1e-5,audit_seconds_excluded=auditsec,audit...)
 (;r,k,p,cd,hist)
end

function preflight()
 rng=MersenneTwister(250925);maxerr=0.
 for L in (2,5,9),filtered in (false,true)
  rows=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷2)]) : collect(1:L^2)
  cols=filtered ? sort(randperm(rng,L^2)[1:max(2,L^2÷3)]) : collect(1:L^2)
  scale=fastscale(rows,cols,L)
  C=[Float64((div(i-1,L)-div(j-1,L))^2+(mod(i-1,L)-mod(j-1,L))^2)/scale for i in rows,j in cols]
  a=rand(rng,length(rows));a/=sum(a);b=rand(rng,length(cols));b/=sum(b)
  problem=(;C,a,b,rows,columns=cols);p,k,cd,pd,w=fastsetup(problem,L)
  for iter=1:40
   cached_step!(k,w);g=pg_structured(k,p);ed=dual_structured(k,p,cd);d=dense_pdg(k,p,cd)
   err=max(abs(g.eta_p-d.eta_p),abs(g.eta_g-d.eta_g),abs(ed-d.eta_d));maxerr=max(maxerr,err);@assert err<1e-10
  end
  for factor in (1e-8,1.,100.)
   k.alpha.=factor.*randn(rng,length(a));k.beta.=factor.*randn(rng,length(b))
   @assert abs(dual_structured(k,p,cd)-dense_pdg(k,p,cd).eta_d)<1e-10
  end
  for mode in ("legacy","dense_pdg","structured_pdg");run_profile(problem,L,mode;maxit=40);end
 end
 maxerr
end
pre=preflight();println("PREFLIGHT ",pre);flush(stdout)
function experiment_main()
cls=ARGS[1];L=parse(Int,ARGS[2]);out=abspath(ARGS[3]);@assert !ispath(out);mkpath(out)
problem=load_sqsn_case(L,joinpath(STUDY,"data",cls,"data$(L)_1001.csv"),joinpath(STUDY,"data",cls,"data$(L)_1002.csv"))
results=NamedTuple[];densehist=nothing;densefinal=nothing
for mode in ("legacy","dense_pdg","structured_pdg")
 GC.gc();v=run_profile(problem,L,mode);r=(;class=cls,v.r...);push!(results,r)
 d=joinpath(out,mode);mkpath(d);CSV.write(joinpath(d,"history.csv"),DataFrame(v.hist))
 serialize(joinpath(d,"point.jls"),(;la=v.k.la,lb=v.k.lb,alpha=v.k.alpha,beta=v.k.beta,tau=v.k.tau,rho=v.k.rho,s=v.k.s,rows=v.k.cost.rows,cols=v.k.cost.cols,a=v.p.a,b=v.p.b,L,audit=r))
 if mode=="dense_pdg";densehist=v.hist;densefinal=v.k;end
 if mode=="structured_pdg"
  @assert length(densehist)==length(v.hist) "Different stop count: inspect numerical branch"
  @assert [h.rho for h in densehist]==[h.rho for h in v.hist]
  equalstate(densefinal,v.k)
  bench=NamedTuple[]
  for rep=1:3
   t=time_ns();a=dense_pdg(v.k,v.p,v.cd);td=(time_ns()-t)/1e9
   t=time_ns();g=pg_structured(v.k,v.p);pg=(time_ns()-t)/1e9
   t=time_ns();ed=dual_structured(v.k,v.p,v.cd);du=(time_ns()-t)/1e9
   @assert maximum((abs(g.eta_p-a.eta_p),abs(g.eta_g-a.eta_g),abs(ed-a.eta_d)))<1e-9
   push!(bench,(;rep,dense_seconds=td,pg_seconds=pg,dual_seconds=du))
  end
  CSV.write(joinpath(out,"microbench.csv"),DataFrame(bench))
 end
 CSV.write(joinpath(out,"summary.csv"),DataFrame(results));println("CASE ",r);flush(stdout)
end
TOML.print(open(joinpath(out,"validation.toml"),"w"),Dict("preflight_error"=>pre,"same_rho_history"=>true,"same_final_iterates"=>true,"common_metric"=>"ot_pdg_v1"))
end
experiment_main()
