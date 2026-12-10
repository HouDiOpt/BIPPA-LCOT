include(joinpath(@__DIR__,"../../parameters/code/driver.jl"))
include("../../separable_kernel/code/SeparableKernel.jl")
using .SeparableKernel
include("../../separable_kernel/code/FusedCheck.jl")
const STUDY=dirname(@__DIR__)
function evaluate!(d,k,p)
 SeparableKernel.materialize!(d.P,k,p.C)
 copyto!(d.alpha,k.alpha);copyto!(d.beta,k.beta)
 FastKernel.measure!(d,p)
end
function audit_small()
 Random.seed!(20260920);rowsout=NamedTuple[]
 for kind in ("squared","manhattan","asymmetric"), filtered in (false,true), s in (.5,1.,1.5,1.8)
  nx=5;ny=4;N=nx*ny
  D1=kind=="asymmetric" ? .2rand(nx,nx) : [Float64(kind=="squared" ? (i-j)^2 : abs(i-j))/20 for i=1:nx,j=1:nx]
  D2=kind=="asymmetric" ? .2rand(ny,ny) : [Float64(kind=="squared" ? (i-j)^2 : abs(i-j))/20 for i=1:ny,j=1:ny]
  rows=filtered ? [1,2,7,11,16,20] : collect(1:N);cols=filtered ? [3,4,8,13,18] : collect(1:N)
  C=[D1[div(i-1,ny)+1,div(j-1,ny)+1]+D2[mod(i-1,ny)+1,mod(j-1,ny)+1] for i in rows,j in cols]
  a=rand(length(rows));a/=sum(a);b=rand(length(cols));b/=sum(b)
  p=PreparedProblem(C,a,b,.1,s);cost=SeparableCost(C,nx,ny,D1,D2,rows,cols)
  k=State(p,cost);dense=Kernel(p);diag=Kernel(p);emax=0.
  for j=1:120
   if j in (30,70)
    rho=j==30 ? .05 : .1
    SeparableKernel.change_rho!(k,rho);FastKernel.setrho!(dense,p,rho)
   end
   SeparableKernel.step!(k);FastKernel.advance!(dense,p)
   ds=evaluate!(diag,k,p);dd=FastKernel.measure!(dense,p)
   fused=fused_check(k,p)
   @assert maximum(abs(getproperty(fused,f)-getproperty(ds,f)) for f in (:eta_p,:eta_d,:eta_c,:eta_g,:primal_objective,:dual_objective))<1e-11
   err=max(norm(diag.P-dense.P),norm(diag.alpha-dense.alpha),norm(diag.beta-dense.beta),abs(ds.eta_all-dd.eta_all),norm((k.ell.-k.ell[end])-(dense.lt.-dense.lt[end])))
   @assert err<2e-9 "Separable recurrence disagrees with original dense solver"
   emax=max(emax,err)
  end
  push!(rowsout,(;kind,filtered,s,steps=120,max_error=emax))
 end
 # Nonseparable distance must be rejected by this backend. It remains a valid
 # input to the explicitly selected original dense backend.
 L=4;D=[Float64((i-j)^2)/18 for i=1:L,j=1:L];rows=collect(1:L^2)
 C=[sqrt(D[div(i-1,L)+1,div(j-1,L)+1]+D[mod(i-1,L)+1,mod(j-1,L)+1]) for i in rows,j in rows]
 rejected=false
 try
  SeparableCost(C,L,L,D,D,rows,rows)
 catch e
  @assert e isa AssertionError
  rejected=true
 end
 @assert rejected
 p=PreparedProblem(C,fill(1/L^2,L^2),fill(1/L^2,L^2),.1,1.5)
 k=Kernel(p);for j=1:10;FastKernel.advance!(k,p);end
 @assert isfinite(FastKernel.measure!(k,p).eta_all)
 CSV.write(joinpath(STUDY,"reports/validation_fused.csv"),DataFrame(rowsout))
 println("VALIDATION_PASS 24 trajectories; nonseparable Euclidean rejected by separable backend and accepted by explicit dense backend");flush(stdout)
end
function run_case(problem,L,backend,out;maxit=20000,limit=180.)
 @assert backend=="separable_fused" "Unknown backend, no implicit fallback"
 total=time_ns();ts=zeros(4);hist=NamedTuple[]
 p=PreparedProblem(problem.C,problem.a,problem.b,.1,1.5)
 k=State(p,squared_grid_cost(problem,L))
 cden=1+norm(p.C);pden=1+norm(vcat(p.a,p.b[1:end-1]))
 setup=(time_ns()-total)/1e9;status="iteration_limit"
 for j=1:maxit
  t=time_ns()
  SeparableKernel.step!(k)
  ts[1]+=(time_ns()-t)/1e9
  if j==1 || j%20==0 || j==maxit || (time_ns()-total)/1e9>=limit
   t=time_ns();d=fused_check(k,p,cden,pden);ts[3]+=(time_ns()-t)/1e9
   rho=k.rho
   push!(hist,(;iteration=j,seconds=(time_ns()-total)/1e9,rho,d...))
   if d.eta_all<=1e-5;status="converged";break;end
   if (time_ns()-total)/1e9>=limit;status="time_limit";break;end
   if j==maxit;break;end
   opt=max(d.eta_c,d.eta_g);newrho=rho
   if j%20==0
    if d.eta_p>5opt;newrho=min(.3,1.2rho);elseif d.eta_p<opt/5;newrho=max(.003,rho/1.2);end
    if newrho!=rho
     t=time_ns()
     SeparableKernel.change_rho!(k,newrho)
     ts[4]+=(time_ns()-t)/1e9
    end
   end
  end
 end
 seconds=(time_ns()-total)/1e9
 diag=Kernel(p);evaluate!(diag,k,p)
 S=p.C.-reshape(diag.alpha,:,1).-reshape(diag.beta,1,:)
 oracle=relative_kkt(diag.P,diag.alpha,diag.beta,S,p)
 @assert abs(oracle.eta_all-last(hist).eta_all)<1e-12
 if out!==nothing
  mkpath(out);CSV.write(joinpath(out,"history.csv"),DataFrame(hist))
  serialize(joinpath(out,"point.jls"),(;P=diag.P,alpha=diag.alpha,beta=diag.beta,oracle))
 end
 (;backend,m=length(p.a),n=length(p.b),iterations=last(hist).iteration,seconds,status,setup_seconds=setup,update_seconds=ts[1],materialize_seconds=ts[2],kkt_seconds=ts[3],rho_seconds=ts[4],eta_p=oracle.eta_p,eta_d=oracle.eta_d,eta_c=oracle.eta_c,eta_g=oracle.eta_g,eta_all=oracle.eta_all,primal_objective=oracle.primal_objective)
end

cls=ARGS[1];L=parse(Int,ARGS[2]);id1=parse(Int,ARGS[4]);id2=parse(Int,ARGS[5]);out=abspath(ARGS[3]);@assert !ispath(out);mkpath(out)
C=[Float64((div(i-1,2)-div(j-1,2))^2+(mod(i-1,2)-mod(j-1,2))^2)/2 for i=1:4,j=1:4]
warm=(;C,a=[.1,.2,.3,.4],b=[.4,.3,.2,.1],rows=collect(1:4),columns=collect(1:4))
run_case(warm,2,"separable_fused",nothing;maxit=40)
problem=load_sqsn_case(L,joinpath(STUDY,"data",cls,"data$(L)_$(id1).csv"),joinpath(STUDY,"data",cls,"data$(L)_$(id2).csv"))
GC.gc();println("START BADMM $cls $L");flush(stdout)
r=run_case(problem,L,"separable_fused",joinpath(out,"point");limit=3600.)
CSV.write(joinpath(out,"summary.csv"),DataFrame([(;class=cls,size=L,ids=string(id1,"/",id2),r...)]))
println("DONE ",r)
