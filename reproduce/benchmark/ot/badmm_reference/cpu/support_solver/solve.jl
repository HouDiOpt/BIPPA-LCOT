const SCANFILE=normpath(joinpath(@__DIR__,"../support_scan/scan.jl"))
text=read(SCANFILE,String);include_string(Main,first(split(text,"\nout=abspath(ARGS[end]);")),SCANFILE)
const MAXBOUND=Ref(0.);const EXP_COUNT=Ref(0);const SCAN_COUNT=Ref(0)
function scan_step!(k)
 k.tau+=1/k.rho;@. k.arg=k.lb+k.ell
 L=k.cost.nx;@assert L==k.cost.ny && L>=2
 scale=round(Int,1/k.cost.Dx[1,2])
 r=scanapply(k.arg,k.cost.cols,k.cost.rows,L,scale,k.tau)
 @assert r.boundmax<=1.01e-12
 @inbounds for i in eachindex(k.la)
  new=k.loga[i]-r.out[i];k.alpha[i]=k.rho*(new-k.la[i]);k.la[i]=new
 end
 c=scanapply(k.la,k.cost.rows,k.cost.cols,L,scale,k.tau)
 @assert c.boundmax<=1.01e-12
 @inbounds for j in eachindex(k.lb)
  new=k.logb[j]-c.out[j];lv=new-k.lb[j];k.beta[j]=k.rho*lv;k.lb[j]=new
  k.ell[j]=(1-k.s)*k.ell[j]+k.s*lv
 end
 k.ell .-=maximum(k.ell)
 MAXBOUND[]=max(MAXBOUND[],r.boundmax,c.boundmax);EXP_COUNT[]+=r.leaves+c.leaves;SCAN_COUNT[]+=r.visits+c.visits
 @assert all(isfinite,k.la) && all(isfinite,k.lb) && all(isfinite,k.ell)
end
# Keep the original function's initialization, checks, adaptation, limits and audit.
# This independently named definition replaces only step! and returns saved variables.
base=read(BASEFILE,String);body=first(split(last(split(base,"function run_case(")),"\ncls=ARGS[1];"))
body="function run_scan_case("*body
@assert length(findall("SeparableKernel.step!(k)",body))==1
body=replace(body,"SeparableKernel.step!(k)"=>"scan_step!(k)")
@assert length(findall("(;backend,m=",body))==1
body=replace(body,"(;backend,m="=>"(;point=(P=diag.P,alpha=diag.alpha,beta=diag.beta,oracle=oracle),backend=\"separable_guarded\",m=")
include_string(Main,body,joinpath(@__DIR__,"generated_scan_case.jl"))
out=abspath(ARGS[end]);@assert !ispath(out);mkpath(out)
open(joinpath(out,"executed_scan_case.jl"),"w") do io;write(io,body);end
validate_scan()
C=[Float64((div(i-1,2)-div(j-1,2))^2+(mod(i-1,2)-mod(j-1,2))^2)/2 for i=1:4,j=1:4]
warm=(;C,a=[.1,.2,.3,.4],b=[.4,.3,.2,.1],rows=collect(1:4),columns=collect(1:4))
run_case(warm,2,"separable_fused",nothing;maxit=40)
run_scan_case(warm,2,"separable_fused",nothing;maxit=40)
rowsout=NamedTuple[]
for (cls,L) in (("CauchyDensity",32),("MicroscopyImages",32),("CauchyDensity",64),("WhiteNoise",64))
 problem=load_sqsn_case(L,joinpath(STUDY,"data",cls,"data$(L)_1001.csv"),joinpath(STUDY,"data",cls,"data$(L)_1002.csv"))
 GC.gc();t=time_ns();b=run_case(problem,L,"separable_fused",nothing;limit=3600.);bt=(time_ns()-t)/1e9
 MAXBOUND[]=0.;EXP_COUNT[]=0;SCAN_COUNT[]=0
 GC.gc();t=time_ns();full=run_scan_case(problem,L,"separable_fused",nothing;limit=3600.);st=(time_ns()-t)/1e9
 r=(;(k=>v for (k,v) in pairs(full) if k!=:point)...)
 @assert b.status=="converged" && r.status=="converged" && b.eta_all<=1e-5 && r.eta_all<=1e-5
 # Original captured point is an additional diagnostic, not the new timing baseline.
 path=joinpath(@__DIR__, "../support_capture/inputs/cases/$(cls)_$(L)/attempt-001/output/capture/baseline/point.jls")
 old=deserialize(path)
 difference=max(norm(full.point.P-old.P)/(1+norm(old.P)),norm(full.point.alpha-old.alpha)/(1+norm(old.alpha)),norm(full.point.beta-old.beta)/(1+norm(old.beta)))
 d=joinpath(out,"$(cls)_$(L)");mkpath(d)
 serialize(joinpath(d,"point.jls"),full.point)
 CSV.write(joinpath(d,"baseline.csv"),DataFrame([b]));CSV.write(joinpath(d,"variant.csv"),DataFrame([r]))
 push!(rowsout,(;class=cls,size=L,baseline_total_seconds=bt,variant_total_seconds=st,baseline_solver_seconds=b.seconds,variant_solver_seconds=r.seconds,baseline_updates=b.update_seconds,variant_updates=r.update_seconds,baseline_checks=b.kkt_seconds,variant_checks=r.kkt_seconds,baseline_iterations=b.iterations,variant_iterations=r.iterations,eta_p=r.eta_p,eta_d=r.eta_d,eta_c=r.eta_c,eta_g=r.eta_g,eta_all=r.eta_all,point_relative_difference=difference,max_product_tail_bound=MAXBOUND[],exp_evaluations=EXP_COUNT[],scanned_terms=SCAN_COUNT[],status=r.status))
 CSV.write(joinpath(out,"results.csv"),DataFrame(rowsout));println(last(rowsout));flush(stdout)
end
println("SOLVER_PROBE_COMPLETE");flush(stdout)
