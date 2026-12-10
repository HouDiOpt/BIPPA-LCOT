
function certificate(C,a,b,Y,beta)
 pad=128eps(Float64)*(1+maximum(abs,C)+maximum(abs,beta))
 alpha=vec(minimum(C.-beta';dims=2)).-pad
 gamma=C.-alpha.-beta';@assert minimum(gamma)>=0
 lower=dot(a,alpha)+dot(b,beta)
 floorcost=minimum(C);span=maximum(C)-floorcost
 row=vec(sum(Y;dims=2));col=vec(sum(Y;dims=1))
 upperfast=floorcost+sum((C.-floorcost).*Y)+span*(sum(abs,row-a)+sum(abs,col-b))+1e-11
 @assert minimum(row)>0
 V=Y.*min.(1.,(1-1e-10).*a./row)
 col=vec(sum(V;dims=1));@assert minimum(col)>0
 V .*= min.(1.,(1-1e-10).*b./col)'
 ra=a-vec(sum(V;dims=2));rb=b-vec(sum(V;dims=1))
 @assert minimum(ra)>0 && minimum(rb)>0
 V .+= ra*rb'/sum(ra)
 repair=sum(abs,vec(sum(V;dims=2))-a)+sum(abs,vec(sum(V;dims=1))-b)
 upper=floorcost+sum((C.-floorcost).*V)+span*repair+1e-11
 upper=min(upper,upperfast);@assert upper>=lower
 (;gamma,lower,upper,gap=upper-lower)
end

function contact_side!(fixed,C,a,gamma,gap,pivots,tol)
 m,n=size(C);bound=zeros(m)
 for r in pivots
  fill!(bound,-Inf)
  @inbounds for j=1:n
   if a[r]*gamma[r,j]<=gap+tol
    for i=1:m;bound[i]=max(bound[i],C[i,j]-C[r,j]);end
   end
  end
  @assert all(isfinite,bound)
  @inbounds for j=1:n,i=1:m
   fixed[i,j] |= C[i,j]-C[r,j]>bound[i]+tol
  end
 end
 fixed
end
function contact(C,a,b,gamma,gap;rows=sortperm(a;rev=true)[1:min(2,length(a))],cols=sortperm(b;rev=true)[1:min(2,length(b))])
 tol=1e-11*(1+maximum(abs,C));fixed=falses(size(C))
 contact_side!(fixed,C,a,gamma,gap,rows,tol)
 contact_side!(transpose(fixed),transpose(C),b,transpose(gamma),gap,cols,tol)
 fixed
end
function dual_box(C,a,b,gamma,gap,lower)
 m,n=size(C);tol=1e-11*(1+maximum(abs,C));r=argmax(a)
 rows=a.*gamma .<= gap+tol;cols=b'.*gamma .<=gap+tol
 @assert all(vec(any(rows;dims=2))) && all(vec(any(cols;dims=1)))
 ua=fill(-Inf,m);la=fill(Inf,m);ub=fill(Inf,n);lb=fill(Inf,n)
 @inbounds for j=1:n,i=1:m
  d=C[i,j]-C[r,j]
  if rows[r,j];ua[i]=max(ua[i],d+tol);end
  if rows[i,j];la[i]=min(la[i],d-tol);end
 end
 @inbounds for j=1:n,i=1:m
  ub[j]=min(ub[j],C[i,j]-la[i]+tol)
  if cols[i,j];lb[j]=min(lb[j],C[i,j]-ua[i]-tol);end
 end
 for pass=1:3
  total=dot(a,ua)+dot(b,ub)
  @. la=max(la,ua+(lower-total-tol)/a)
  @. lb=max(lb,ub+(lower-total-tol)/b)
  # Sequential sweeps match the archived MATLAB box propagation.
  @inbounds for j=1:n,i=1:m;ua[i]=min(ua[i],C[i,j]-lb[j]+tol);end
  trial=fill(Inf,m)
  @inbounds for j=1:n,i=1:m
   if rows[i,j];trial[i]=min(trial[i],C[i,j]-ub[j]-tol);end
  end
  la=max.(la,trial)
  @inbounds for j=1:n,i=1:m;ub[j]=min(ub[j],C[i,j]-la[i]+tol);end
  trial=fill(Inf,n)
  @inbounds for j=1:n,i=1:m
   if cols[i,j];trial[j]=min(trial[j],C[i,j]-ua[i]-tol);end
  end
  lb=max.(lb,trial)
  @assert all(la.<=ua.+tol) && all(lb.<=ub.+tol)
 end
 BitMatrix(C .> ua.+ub'.+tol)
end

struct SparseGraph
 allowed::BitMatrix
 rp::Vector{Int};cj::Vector{Int32};rc::Vector{Float64}
 cp::Vector{Int};ri::Vector{Int32};cc::Vector{Float64}
end
function SparseGraph(C,allowed)
 m,n=size(C);nr=vec(sum(allowed;dims=2));nc=vec(sum(allowed;dims=1))
 @assert minimum(nr)>0 && minimum(nc)>0 "Empty row or column after screening"
 rp=vcat(1,1 .+cumsum(nr));cp=vcat(1,1 .+cumsum(nc));edges=count(allowed)
 cj=Vector{Int32}(undef,edges);ri=similar(cj);rc=Vector{Float64}(undef,edges);cc=similar(rc)
 next=copy(rp);q=1
 @inbounds for j=1:n,i=1:m
  if allowed[i,j]
   x=next[i];cj[x]=j;rc[x]=C[i,j];next[i]+=1
   ri[q]=i;cc[q]=C[i,j];q+=1
  end
 end
 @assert q==edges+1
 SparseGraph(allowed,rp,cj,rc,cp,ri,cc)
end
function sparse_step!(k,g)
 k.tau+=1/k.rho;@. k.arg=k.lb+k.ell
 @inbounds for i in eachindex(k.la)
  mx=-Inf
  for e=g.rp[i]:g.rp[i+1]-1;mx=max(mx,k.arg[g.cj[e]]-k.tau*g.rc[e]);end
  acc=0.
  for e=g.rp[i]:g.rp[i+1]-1;acc+=exp(k.arg[g.cj[e]]-k.tau*g.rc[e]-mx);end
  new=k.loga[i]-mx-log(acc);k.alpha[i]=k.rho*(new-k.la[i]);k.la[i]=new
 end
 @inbounds for j in eachindex(k.lb)
  mx=-Inf
  for e=g.cp[j]:g.cp[j+1]-1;mx=max(mx,k.la[g.ri[e]]-k.tau*g.cc[e]);end
  acc=0.
  for e=g.cp[j]:g.cp[j+1]-1;acc+=exp(k.la[g.ri[e]]-k.tau*g.cc[e]-mx);end
  new=k.logb[j]-mx-log(acc);lv=new-k.lb[j]
  k.beta[j]=k.rho*lv;k.lb[j]=new;k.ell[j]=(1-k.s)*k.ell[j]+k.s*lv
 end
 k.ell .-=maximum(k.ell)
 @assert all(isfinite,k.la) && all(isfinite,k.lb) && all(isfinite,k.ell)
end
function materialize_masked(k,C,allowed)
 P=zeros(size(C))
 @inbounds for j in axes(C,2),i in axes(C,1)
  if allowed[i,j];P[i,j]=exp(k.la[i]+k.lb[j]-k.tau*C[i,j]);end
 end
 P
end
function check_masked(k,p,g,cden,pden)
 shift=k.beta[end];aa=k.alpha.+shift;bb=k.beta.-shift
 fill!(k.rowout,0.);fill!(k.colout,0.)
 np2=0.;ns2=0.;nd2=0.;nc2=0.;pobj=0.
 @inbounds for j in axes(p.C,2),i in axes(p.C,1)
  v=g.allowed[i,j] ? exp(k.la[i]+k.lb[j]-k.tau*p.C[i,j]) : 0.
  slack=p.C[i,j]-aa[i]-bb[j];st=aa[i]+bb[j]+slack-p.C[i,j]
  co=v-max(v-slack,0.);np2+=v*v;ns2+=slack*slack;nd2+=st*st;nc2+=co*co
  pobj+=p.C[i,j]*v;k.rowout[i]+=v;k.colout[j]+=v
 end
 k.rowout .-=p.a;k.colout .-=p.b
 ep=sqrt(sum(abs2,k.rowout)+sum(abs2,view(k.colout,1:length(k.colout)-1)))/pden
 ed=sqrt(nd2)/cden;ec=sqrt(nc2)/(1+sqrt(np2)+sqrt(ns2))
 dobj=dot(p.a,aa)+dot(p.b,bb);eg=abs(pobj-dobj)/(1+abs(pobj)+abs(dobj))
 @assert all(isfinite,(ep,ed,ec,eg))
 (;eta_p=ep,eta_d=ed,eta_c=ec,eta_g=eg,eta_all=max(ep,ed,ec,eg),primal_objective=pobj,dual_objective=dobj)
end
