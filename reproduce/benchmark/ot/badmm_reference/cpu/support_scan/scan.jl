const PARENT=normpath(joinpath(@__DIR__,"../support_structure/probe.jl"))
text=read(PARENT,String);include_string(Main,first(split(text,"\nout=abspath(ARGS[end]);")),PARENT)
function scanapply(arg,src,dest,L,scale,tau;epsilon=1e-12)
 V=fill(-Inf,L,L);V[src]=arg;T=fill(-Inf,L,L);W=similar(T)
 f=zeros(L);d=zeros(L);ids=zeros(Int,L);v=zeros(Int,L);z=zeros(L+1)
 weight=tau/scale;D=[tau*((i-j)^2/scale) for i=1:L,j=1:L]
 window=log(2L/epsilon);leaves=0;visits=0;stagebounds=zeros(2)
 for stage=1:2
  input=stage==1 ? V : T;output=stage==1 ? T : W
  for line=1:L
   largest=0.
   for q=1:L
    u=stage==1 ? input[q,line] : input[line,q]
    f[q]=-u;if isfinite(u);largest=max(largest,abs(u));end
   end
   dt1!(d,ids,f,weight,v,z)
   guard=128eps(Float64)*(1+largest+tau)
   for p=1:L
    M=-d[p]
    if !isfinite(M)
     if stage==1;output[p,line]=-Inf;else;output[line,p]=-Inf;end
     continue
    end
    threshold=M-window;acc=0.;omitted=0
    for q=1:L
     u=stage==1 ? input[q,line] : input[line,q];value=u-D[p,q];visits+=1
     if value+guard<threshold;omitted+=1
     else;acc+=exp(value-M);leaves+=1
     end
    end
    @assert acc>0
    value=M+log(acc)
    if stage==1;output[p,line]=value;else;output[line,p]=value;end
    stagebounds[stage]=max(stagebounds[stage],log1p(omitted*exp(-window)/acc))
   end
  end
 end
 (;out=W[dest],leaves,visits,boundmax=sum(stagebounds),bytes=Base.summarysize((V,T,W,D,f,d,ids,v,z)))
end
function validate_scan()
 rng=MersenneTwister(718);maxerr=0.
 for L in (2,5,9),case=1:8
  src=sort(unique(vcat(1,rand(rng,1:L^2,L^2))));dest=sort(unique(vcat(L^2,rand(rng,1:L^2,L^2))))
  arg=10randn(rng,length(src));scale=max(1,gridscale(dest,src,L));tau=case==1 ? .01 : 10.0^case
  r=scanapply(arg,src,dest,L,scale,tau)
  for (i,p) in enumerate(dest)
   q=[arg[j]-tau*gcost(i,j,dest,src,L,scale) for j in eachindex(src)];M=maximum(q);exact=M+log(sum(exp.(q.-M)))
   err=abs(exact-r.out[i]);@assert err<1.01e-12+512eps(Float64)*(1+abs(exact)+tau+maximum(abs,arg));maxerr=max(maxerr,err)
  end
  @assert r.boundmax<=1.01e-12
 end
 println("SCAN_VALIDATION_PASS24 maxerr=",maxerr);flush(stdout)
end
out=abspath(ARGS[end]);@assert !ispath(out);mkpath(out);validate_scan()
base=joinpath(@__DIR__, "../support_capture/inputs");results=NamedTuple[]
for (cls,L) in (("CauchyDensity",32),("MicroscopyImages",32),("CauchyDensity",64),("WhiteNoise",64))
 cap=joinpath(base,"cases","$(cls)_$(L)","attempt-001/output/capture")
 a=vec(readdlm(joinpath(cap,"a.csv"),',',Float64));b=vec(readdlm(joinpath(cap,"b.csv"),',',Float64))
 rows=Int.(vec(readdlm(joinpath(cap,"rows.csv"),',',Float64)));cols=Int.(vec(readdlm(joinpath(cap,"columns.csv"),',',Float64)))
 C=Matrix{Float64}(undef,length(a),length(b));open(joinpath(cap,"cost_f64_column_major.bin")) do io;read!(io,C);end
 ck=joinpath(cap,"checkpoints/000160");rr=readdlm(joinpath(ck,"rows.csv"),',',Float64);cc=readdlm(joinpath(ck,"columns.csv"),',',Float64);meta=CSV.read(joinpath(ck,"meta.csv"),DataFrame)
 problem=(;C,a,b,rows,columns=cols);p=PreparedProblem(C,a,b,.1,1.5);k=State(p,squared_grid_cost(problem,L))
 k.tau=meta.tau[1]+1/meta.rho[1];scale=gridscale(rows,cols,L)
 arg=cc[:,1]+cc[:,2];SeparableKernel.logapply!(k.rowout,k,arg,false);exactrow=copy(k.rowout)
 r=scanapply(arg,cols,rows,L,scale,k.tau);erow=maximum(abs,r.out-exactrow)
 @assert erow<1.01e-12+512eps(Float64)*(1+maximum(abs,exactrow)+k.tau+maximum(abs,arg)) && r.boundmax<=1.01e-12
 ts=timing(()->SeparableKernel.logapply!(k.rowout,k,arg,false));tt=timing(()->scanapply(arg,cols,rows,L,scale,k.tau))
 newla=log.(a)-exactrow;SeparableKernel.logapply!(k.colout,k,newla,true);exactcol=copy(k.colout)
 c=scanapply(newla,rows,cols,L,scale,k.tau);ecol=maximum(abs,c.out-exactcol)
 @assert ecol<1.01e-12+512eps(Float64)*(1+maximum(abs,exactcol)+k.tau+maximum(abs,newla)) && c.boundmax<=1.01e-12
 cs=timing(()->SeparableKernel.logapply!(k.colout,k,newla,true));ct=timing(()->scanapply(newla,rows,cols,L,scale,k.tau))
 # One-step propagation through the approximate row update, not only fixed-input queries.
 newla_approx=log.(a)-r.out;cp=scanapply(newla_approx,rows,cols,L,scale,k.tau)
 propagated=maximum(abs,cp.out-exactcol);@assert propagated<2.02e-12+1024eps(Float64)*(1+maximum(abs,exactcol)+k.tau+maximum(abs,newla))
 push!(results,(;class=cls,size=L,iteration=160,tau_next=k.tau,epsilon=1e-12,row_error=erow,column_error=ecol,propagated_error=propagated,row_tail_bound=r.boundmax,column_tail_bound=c.boundmax,row_terms=r.leaves,column_terms=c.leaves,row_visits=r.visits,column_visits=c.visits,total_edges=length(C),separable_seconds=ts+cs,scan_seconds=tt+ct,scan_bytes=max(r.bytes,c.bytes)))
 CSV.write(joinpath(out,"results.csv"),DataFrame(results));println(last(results));flush(stdout)
end
println("SCAN_PROBE_COMPLETE");flush(stdout)
