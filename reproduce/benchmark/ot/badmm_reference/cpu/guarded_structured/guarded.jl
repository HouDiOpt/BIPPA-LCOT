
const ORIGINAL=normpath(joinpath(@__DIR__,"../support_solver/solve.jl"))
source=read(ORIGINAL,String)
include_string(Main,first(split(source,"\nout=abspath(ARGS[end]);")),ORIGINAL)
function save_compact(out,k,diag,p,oracle)
    # Serialization/audit are outside the original solver timing.
    compact=(;la=copy(k.la),lb=copy(k.lb),ell=copy(k.ell),tau=k.tau,rho=k.rho,s=k.s,
        alpha=copy(diag.alpha),beta=copy(diag.beta),a=copy(p.a),b=copy(p.b),
        rows=k.cost.rows,columns=k.cost.cols,L=k.cost.nx,oracle,
        cost_sha256=bytes2hex(sha256(reinterpret(UInt8,vec(p.C)))),
        point_sha256=bytes2hex(sha256(reinterpret(UInt8,vec(diag.P)))))
    path=joinpath(out,"compact.jls");serialize(path,compact)
    restored=deserialize(path)
    @assert restored.la==k.la && restored.lb==k.lb && restored.alpha==diag.alpha && restored.beta==diag.beta
    for j in axes(p.C,2),i in axes(p.C,1)
        @assert exp(restored.la[i]+restored.lb[j]-restored.tau*p.C[i,j])==diag.P[i,j]
    end
end
base=read(BASEFILE,String)
body="function run_guarded_case("*first(split(last(split(base,"function run_case(")),"\ncls=ARGS[1];"))
@assert count("SeparableKernel.step!(k)",body)==1
body=replace(body,"SeparableKernel.step!(k)"=>"scan_step!(k)")
old="serialize(joinpath(out,\"point.jls\"),(;P=diag.P,alpha=diag.alpha,beta=diag.beta,oracle))"
@assert count(old,body)==1
body=replace(body,old=>"save_compact(out,k,diag,p,oracle)")
body=replace(body,"(;backend,m="=>"(;backend=\"separable_guarded\",m=")
include_string(Main,body,joinpath(@__DIR__,"generated_guarded_case.jl"))
cls=ARGS[1];L=parse(Int,ARGS[2]);id1=parse(Int,ARGS[3]);id2=parse(Int,ARGS[4]);out=abspath(ARGS[5])
@assert !ispath(out);mkpath(out)
write(joinpath(out,"executed_case.jl"),body)
validate_scan()
C=[Float64((div(i-1,2)-div(j-1,2))^2+(mod(i-1,2)-mod(j-1,2))^2)/2 for i=1:4,j=1:4]
warm=(;C,a=[.1,.2,.3,.4],b=[.4,.3,.2,.1],rows=collect(1:4),columns=collect(1:4))
run_guarded_case(warm,2,"separable_fused",nothing;maxit=40)
f1=joinpath(STUDY,"data",cls,"data$(L)_$(id1).csv");f2=joinpath(STUDY,"data",cls,"data$(L)_$(id2).csv")
problem=load_sqsn_case(L,f1,f2)
MAXBOUND[]=0.;EXP_COUNT[]=0;SCAN_COUNT[]=0
GC.gc();println("START guarded ",cls," ",L," ",id1," ",id2);flush(stdout)
r=run_guarded_case(problem,L,"separable_fused",joinpath(out,"point");limit=3600.)
CSV.write(joinpath(out,"summary.csv"),DataFrame([(;class=cls,size=L,ids=string(id1,"/",id2),method="badmm_guarded",native_tol=1e-5,epsilon_kernel=1e-12,max_product_tail_bound=MAXBOUND[],exp_evaluations=EXP_COUNT[],scanned_terms=SCAN_COUNT[],r...)]))
TOML.print(open(joinpath(out,"input_hashes.toml"),"w"),Dict("image1"=>bytes2hex(sha256(read(f1))),"image2"=>bytes2hex(sha256(read(f2)))))
println("DONE ",r);flush(stdout)
