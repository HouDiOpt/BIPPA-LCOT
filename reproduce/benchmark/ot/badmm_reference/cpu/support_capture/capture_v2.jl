# Read the original driver definitions, suppressing only its CLI entry point.
const BASEFILE=normpath(joinpath(@__DIR__,"../structured/code/badmm.jl"))
source=read(BASEFILE,String)
marker="\ncls=ARGS[1];"
@assert length(findall(marker,source))==1
definitions=let text=String(first(split(source,marker)))
# include_string keeps its caller's include context. Make only these two
# dependency paths explicit; solver definitions and original file stay intact.
for dependency in ("SeparableKernel.jl", "FusedCheck.jl")
 oldinclude="include(\"../../separable_kernel/code/$(dependency)\")"
 newinclude="include(joinpath(@__DIR__, \"../../separable_kernel/code/$(dependency)\"))"
 @assert length(findall(oldinclude,text))==1
 text=replace(text,oldinclude=>newinclude)
end
text
end
include_string(Main,definitions,BASEFILE)
using DelimitedFiles

function snapshot(out,j,k,d,seconds)
 dest=joinpath(out,"checkpoints",lpad(j,6,'0'));mkpath(dest)
 writedlm(joinpath(dest,"rows.csv"),hcat(k.la,k.alpha),',')
 writedlm(joinpath(dest,"columns.csv"),hcat(k.lb,k.ell,k.beta),',')
 CSV.write(joinpath(dest,"meta.csv"),DataFrame([(;iteration=j,tau=k.tau,rho=k.rho,s=k.s,replay_seconds=seconds,d...)]))
end

function capture(problem,L,out;maxit=20000)
 mkpath(out)
 base=run_case(problem,L,"separable_fused",joinpath(out,"baseline");maxit,limit=3600.)
 CSV.write(joinpath(out,"baseline.csv"),DataFrame([base]))
 p=PreparedProblem(problem.C,problem.a,problem.b,.1,1.5)
 k=State(p,squared_grid_cost(problem,L))
 cden=1+norm(p.C);pden=1+norm(vcat(p.a,p.b[1:end-1]))
 open(joinpath(out,"cost_f64_column_major.bin"),"w") do f;write(f,p.C);end
 writedlm(joinpath(out,"a.csv"),p.a,',');writedlm(joinpath(out,"b.csv"),p.b,',')
 writedlm(joinpath(out,"rows.csv"),problem.rows,',');writedlm(joinpath(out,"columns.csv"),problem.columns,',')
 grid=Set([1,20,40,80,160,320,640,1280,2560,5120,10000,20000])
 crossed=falses(3);thresholds=[1e-2,1e-3,1e-4]
 hist=NamedTuple[];start=time_ns();record_seconds=0.
 for j=1:base.iterations
  SeparableKernel.step!(k)
  if j==1 || j%20==0 || j==base.iterations
   d=fused_check(k,p,cden,pden);sec=(time_ns()-start)/1e9-record_seconds
   push!(hist,(;iteration=j,seconds=sec,rho=k.rho,d...))
   hit=any((.!crossed).&(d.eta_all.<=thresholds))
   crossed .|= d.eta_all.<=thresholds
   if j in grid || hit || j==base.iterations
    t=time_ns();snapshot(out,j,k,d,sec);record_seconds+=(time_ns()-t)/1e9
   end
   if j==base.iterations;break;end
   @assert d.eta_all>1e-5 "Replay reached stopping criterion before baseline"
   if j%20==0
    opt=max(d.eta_c,d.eta_g);rho=k.rho
    if d.eta_p>5opt;rho=min(.3,1.2rho);elseif d.eta_p<opt/5;rho=max(.003,rho/1.2);end
    if rho!=k.rho;SeparableKernel.change_rho!(k,rho);end
   end
  end
 end
 diag=Kernel(p);evaluate!(diag,k,p)
 ref=deserialize(joinpath(out,"baseline/point.jls"))
 err=max(maximum(abs,diag.P-ref.P),maximum(abs,diag.alpha-ref.alpha),maximum(abs,diag.beta-ref.beta),abs(last(hist).eta_all-ref.oracle.eta_all))
 @assert err<1e-11 "Instrumented trajectory differs from original BADMM"
 CSV.write(joinpath(out,"replay_history.csv"),DataFrame(hist))
 CSV.write(joinpath(out,"summary.csv"),DataFrame([(;base...,replay_max_error=err,record_seconds,checkpoints=length(readdir(joinpath(out,"checkpoints"))))]))
 println("CAPTURE_PASS ",base.status," error=",err);flush(stdout)
end

out=abspath(ARGS[end]);@assert !ispath(out);mkpath(out)
C=[Float64((div(i-1,2)-div(j-1,2))^2+(mod(i-1,2)-mod(j-1,2))^2)/2 for i=1:4,j=1:4]
warm=(;C,a=[.1,.2,.3,.4],b=[.4,.3,.2,.1],rows=collect(1:4),columns=collect(1:4))
run_case(warm,2,"separable_fused",nothing;maxit=40)
if ARGS[1]=="validate"
 capture(warm,2,joinpath(out,"validation");maxit=120)
else
 cls=ARGS[1];L=parse(Int,ARGS[2])
 problem=load_sqsn_case(L,joinpath(STUDY,"data",cls,"data$(L)_1001.csv"),joinpath(STUDY,"data",cls,"data$(L)_1002.csv"))
 GC.gc();capture(problem,L,joinpath(out,"capture"))
end
