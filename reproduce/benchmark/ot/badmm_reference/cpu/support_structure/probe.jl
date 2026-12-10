const PREV=normpath(joinpath(@__DIR__,"../support_capture"))
source=read(joinpath(PREV,"capture_v2.jl"),String)
include_string(Main,first(split(source,"\nout=abspath(ARGS[end]);")),joinpath(PREV,"capture_v2.jl"))
include(joinpath(PREV,"support_rules/Core.jl"))
using Random, Statistics
BLAS.set_num_threads(1)
function dt1!(d,arg,f,w,v,z)
 k=0
 for q in eachindex(f)
  isfinite(f[q]) || continue
  if k==0
   k=1;v[k]=q;z[k]=-Inf;z[k+1]=Inf;continue
  end
  r=v[k];cross=(f[q]-f[r]+w*(q*q-r*r))/(2w*(q-r))
  while k>1 && cross<=z[k]
   k-=1;r=v[k];cross=(f[q]-f[r]+w*(q*q-r*r))/(2w*(q-r))
  end
  k+=1;v[k]=q;z[k]=cross;z[k+1]=Inf
 end
 if k==0;fill!(d,Inf);fill!(arg,0);return;end
 j=1
 for q in eachindex(f)
  while j<k && z[j+1]<q;j+=1;end
  arg[q]=v[j];d[q]=w*(q-v[j])^2+f[v[j]]
 end
end
function gridmin(beta,rows,cols,L,scale)
 F=fill(Inf,L,L);F[cols].=-beta
 T=zeros(L,L);D=zeros(L,L);A=zeros(Int,L,L);B=zeros(Int,L,L)
 v=zeros(Int,L);z=zeros(L+1);w=1/scale
 for x=1:L;dt1!(view(T,:,x),view(A,:,x),view(F,:,x),w,v,z);end
 for y=1:L;dt1!(view(D,y,:),view(B,y,:),view(T,y,:),w,v,z);end
 lookup=zeros(Int,L*L);lookup[cols]=eachindex(cols);idx=zeros(Int,length(rows))
 for (i,p) in enumerate(rows)
  y=mod(p-1,L)+1;x=div(p-1,L)+1;tx=B[y,x];ty=A[y,tx]
  idx[i]=lookup[ty+(tx-1)*L];@assert idx[i]>0
 end
 D[rows],idx
end
function densemin(C,beta)
 d=fill(Inf,size(C,1));idx=zeros(Int,size(C,1))
 @inbounds for j in axes(C,2),i in axes(C,1)
  t=C[i,j]-beta[j];if t<d[i];d[i]=t;idx[i]=j;end
 end
 d,idx
end
function timing(f,repeats=7,inner=1)
 f();times=Float64[]
 for k=1:repeats
  t=time_ns();for j=1:inner;f();end;push!(times,(time_ns()-t)/1e9/inner)
 end
 median(times)
end
coord(p,L)=(div(p-1,L),mod(p-1,L))
function gridscale(rows,cols,L)
 maximum((coord(i,L)[1]-coord(j,L)[1])^2+(coord(i,L)[2]-coord(j,L)[2])^2 for i in rows,j in cols)
end
function gcost(i,j,rows,cols,L,scale)
 x,y=coord(rows[i],L);u,v=coord(cols[j],L);((x-u)^2+(y-v)^2)/scale
end
cross(o,a,b)=(a[1]-o[1])*(b[2]-o[2])-(a[2]-o[2])*(b[1]-o[1])
function hull(points)
 pts=sort(unique(points));length(pts)<=2 && return pts
 lo=eltype(pts)[];hi=eltype(pts)[]
 for p in pts
  while length(lo)>=2 && cross(lo[end-1],lo[end],p)<=0;pop!(lo);end
  push!(lo,p)
 end
 for p in reverse(pts)
  while length(hi)>=2 && cross(hi[end-1],hi[end],p)<=0;pop!(hi);end
  push!(hi,p)
 end
 vcat(lo[1:end-1],hi[1:end-1])
end
# Integer-grid geometry; same contact set and tolerance as the old rule.
function geometry(a,b,alpha,beta,gap,rows,cols,L,scale)
 rp=sortperm(a;rev=true)[1:min(2,length(a))];cp=sortperm(b;rev=true)[1:min(2,length(b))]
 tol=2e-11; rb=Vector{Vector{Int}}();cb=Vector{Vector{Int}}();sizes=Int[]
 for r in rp
  hit=[coord(cols[j],L) for j in eachindex(b) if a[r]*(gcost(r,j,rows,cols,L,scale)-alpha[r]-beta[j])<=gap+tol]
  @assert !isempty(hit);H=hull(hit);push!(sizes,length(H));xr,yr=coord(rows[r],L)
  bound=Int[]
  for p in rows
   x,y=coord(p,L);push!(bound,x*x+y*y-xr*xr-yr*yr-2minimum((x-xr)*u+(y-yr)*v for (u,v) in H))
  end
  push!(rb,bound)
 end
 for s in cp
  hit=[coord(rows[i],L) for i in eachindex(a) if b[s]*(gcost(i,s,rows,cols,L,scale)-alpha[i]-beta[s])<=gap+tol]
  @assert !isempty(hit);H=hull(hit);push!(sizes,length(H));xs,ys=coord(cols[s],L)
  bound=Int[]
  for p in cols
   x,y=coord(p,L);push!(bound,x*x+y*y-xs*xs-ys*ys-2minimum((x-xs)*u+(y-ys)*v for (u,v) in H))
  end
  push!(cb,bound)
 end
 (;rp,cp,rb,cb,sizes,L,scale,tol)
end
function excluded(g,i,j,rows,cols)
 x,y=coord(rows[i],g.L);u,v=coord(cols[j],g.L)
 for k in eachindex(g.rp)
  r,s=coord(rows[g.rp[k]],g.L)
  d=x*x+y*y-r*r-s*s-2*((x-r)*u+(y-s)*v)
  d>g.rb[k][i]+g.tol*g.scale && return true
 end
 for k in eachindex(g.cp)
  r,s=coord(cols[g.cp[k]],g.L)
  d=u*u+v*v-r*r-s*s-2*((u-r)*x+(v-s)*y)
  d>g.cb[k][j]+g.tol*g.scale && return true
 end
 false
end
function validate()
 rng=MersenneTwister(2841);maxerr=0.
 for L in (2,5,9,16),trial=1:12
  rows=sort(unique(vcat(1,rand(rng,1:L^2,max(2,div(L^2,2))))));cols=sort(unique(vcat(L^2,rand(rng,1:L^2,max(2,div(L^2,3))))))
  scale=max(1,gridscale(rows,cols,L));beta=trial==1 ? zeros(length(cols)) : 2randn(rng,length(cols))
  C=[gcost(i,j,rows,cols,L,scale) for i in eachindex(rows),j in eachindex(cols)]
  d,_=densemin(C,beta);fast,arg=gridmin(beta,rows,cols,L,scale)
  err=maximum(abs,d-fast);@assert err<1e-12
  @assert maximum(abs(fast[i]-(C[i,arg[i]]-beta[arg[i]])) for i in eachindex(rows))<1e-12
  maxerr=max(maxerr,err)
 end
 println("GRIDMIN_VALIDATION_PASS 48 masked/tie/random fixtures maxerr=",maxerr);flush(stdout);maxerr
end
out=abspath(ARGS[end]);@assert !ispath(out);mkpath(out);maxerr=validate()
base=joinpath(@__DIR__, "../support_capture/inputs");results=NamedTuple[]
for (cls,L) in (("CauchyDensity",32),("MicroscopyImages",32),("CauchyDensity",64),("WhiteNoise",64))
 cap=joinpath(base,"cases","$(cls)_$(L)","attempt-001/output/capture")
 a=vec(readdlm(joinpath(cap,"a.csv"),',',Float64));b=vec(readdlm(joinpath(cap,"b.csv"),',',Float64))
 rows=Int.(vec(readdlm(joinpath(cap,"rows.csv"),',',Float64)));cols=Int.(vec(readdlm(joinpath(cap,"columns.csv"),',',Float64)))
 C=Matrix{Float64}(undef,length(a),length(b));open(joinpath(cap,"cost_f64_column_major.bin")) do io;read!(io,C);@assert eof(io);end
 ck=joinpath(cap,"checkpoints/000160");rr=readdlm(joinpath(ck,"rows.csv"),',',Float64);cc=readdlm(joinpath(ck,"columns.csv"),',',Float64);meta=CSV.read(joinpath(ck,"meta.csv"),DataFrame)
 beta=cc[:,3];scale=gridscale(rows,cols,L)
 d,_=densemin(C,beta);fast,arg=gridmin(beta,rows,cols,L,scale);err=maximum(abs,d-fast);@assert err<1e-12
 @assert maximum(abs(fast[i]-(C[i,arg[i]]-beta[arg[i]])) for i in eachindex(rows))<1e-12
 td=timing(()->densemin(C,beta));tf=timing(()->gridmin(beta,rows,cols,L,scale),7,50)
 tb=timing(()->vec(minimum(C.-beta';dims=2)))
 # Build both rule representations from exactly the same CURRENT certificate.
 Y=exp.(rr[:,1].+cc[:,1]'.-meta.tau[1].*C);cert=certificate(C,a,b,Y,beta)
 pad=128eps(Float64)*(1+maximum(abs,C)+maximum(abs,beta));alpha=vec(minimum(C.-beta';dims=2)).-pad
 fixed=contact(C,a,b,cert.gamma,cert.gap);g=geometry(a,b,alpha,beta,cert.gap,rows,cols,L,scale)
 mismatches=0
 @inbounds for j in eachindex(b),i in eachindex(a);mismatches+=(fixed[i,j]!=excluded(g,i,j,rows,cols));end
 @assert mismatches==0
 tg=timing(()->geometry(a,b,alpha,beta,cert.gap,rows,cols,L,scale));tc=timing(()->contact(C,a,b,cert.gamma,cert.gap))
 push!(results,(;class=cls,size=L,m=length(a),n=length(b),iteration=160,dt_max_error=err,dt_seconds=tf,dense_loop_seconds=td,dense_broadcast_seconds=tb,geometry_seconds=tg,contact_seconds=tc,geometry_bytes=Base.summarysize(g),bitmask_bytes=Base.summarysize(fixed),hull_vertices=join(g.sizes,"/"),excluded=count(fixed),mask_mismatches=mismatches,gap=cert.gap))
 CSV.write(joinpath(out,"results.csv"),DataFrame(results));println(last(results));flush(stdout)
 C=nothing;Y=nothing;cert=nothing;fixed=nothing;GC.gc()
end
CSV.write(joinpath(out,"validation.csv"),DataFrame([(;status="passed",fixtures=48,max_error=maxerr,cases=4)]))
println("PROBE_COMPLETE");flush(stdout)
