# Algebraic evaluation of ot_pdg_v1 for P_ij=exp(la_i+lb_j-tau*C_ij).
# No new iterate truncation. Float64 equivalence is checked against dense sums.
function dual_structured(k,p,cd)
 L=k.cost.nx;D=k.cost.Dx
 A=fill(-Inf,L,L);B=fill(-Inf,L,L)
 A[k.cost.rows]=k.alpha;B[k.cost.cols]=k.beta
 vals=zeros(L);mu=zeros(L);m2=zeros(L);total=0.
 @inbounds for x=1:L,l=1:L
  n=0
  for i=1:L
   if isfinite(A[i,x]);n+=1;vals[n]=A[i,x]-D[i,l];end
  end
  if n==0;continue;end
  v=view(vals,1:n);sort!(v);mean=0.;ss=0.;count=0
  for h=n:-1:1
   count+=1;delta=v[h]-mean;mean+=delta/count;ss+=delta*(v[h]-mean)
   mu[h]=mean;m2[h]=ss
  end
  for j=1:L
   if !isfinite(B[l,j]);continue;end
   shift=B[l,j]-D[x,j];h=searchsortedlast(v,-shift)+1
   if h<=n;total+=m2[h]+(n-h+1)*(mu[h]+shift)^2;end
  end
 end
 sqrt(total)/cd
end

function pg_structured(k,p)
 L=k.cost.nx;D=k.cost.Dx;V=k.V;T=k.T;W=k.W
 fill!(V,-Inf);V[k.cost.cols]=k.lb;E=zeros(L,L);G=zeros(L,L)
 @inbounds for x=1:L,y=1:L
  mx=-Inf
  for q=1:L;mx=max(mx,V[q,x]-k.tau*D[y,q]);end
  if !isfinite(mx);T[y,x]=-Inf;continue;end
  acc=0.;val=0.
  for q=1:L
   e=V[q,x]-k.tau*D[y,q]-mx;w=e < -746. ? 0. : exp(e)
   acc+=w;val+=w*D[y,q]
  end
  T[y,x]=mx+log(acc);E[y,x]=val/acc
 end
 @inbounds for x=1:L,y=1:L
  mx=-Inf
  for q=1:L;mx=max(mx,T[y,q]-k.tau*D[x,q]);end
  if !isfinite(mx);W[y,x]=-Inf;continue;end
  acc=0.;val=0.
  for q=1:L
   e=T[y,q]-k.tau*D[x,q]-mx;w=e < -746. ? 0. : exp(e)
   acc+=w;val+=w*(E[y,q]+D[x,q])
  end
  W[y,x]=mx+log(acc);G[y,x]=val/acc
 end
 mass=exp.(k.la.+W[k.cost.rows]);pobj=dot(mass,G[k.cost.rows]);rp=sum(abs2,mass.-p.a)
 # Re-evaluate both marginals, even though guarded kernel enforces columns
 # within its local error budget. Do not silently set column residual to zero.
 SeparableKernel.logapply!(k.colout,k,k.la,true)
 cols=exp.(k.lb.+k.colout);ep=sqrt(rp+sum(abs2,cols.-p.b))/(1+norm(vcat(p.a,p.b)))
 shift=k.beta[end];dobj=dot(p.a,k.alpha.+shift)+dot(p.b,k.beta.-shift)
 eg=abs(pobj-dobj)/(1+abs(pobj)+abs(dobj))
 (;eta_p=ep,eta_g=eg,primal_objective=pobj,dual_objective=dobj)
end

function dense_pdg(k,p,cd)
 fill!(k.rowout,0.);fill!(k.colout,0.);dn=0.;obj=0.
 @inbounds for j in axes(p.C,2),i in axes(p.C,1)
  e=k.la[i]+k.lb[j]-k.tau*p.C[i,j];v=e < -746. ? 0. : exp(e)
  neg=max(k.alpha[i]+k.beta[j]-p.C[i,j],0.)
  dn+=neg*neg;obj+=p.C[i,j]*v;k.rowout[i]+=v;k.colout[j]+=v
 end
 ep=sqrt(sum(abs2,k.rowout.-p.a)+sum(abs2,k.colout.-p.b))/(1+norm(vcat(p.a,p.b)))
 shift=k.beta[end];dobj=dot(p.a,k.alpha.+shift)+dot(p.b,k.beta.-shift)
 eg=abs(obj-dobj)/(1+abs(obj)+abs(dobj));ed=sqrt(dn)/cd
 (;eta_p=ep,eta_d=ed,eta_g=eg,primal_objective=obj,dual_objective=dobj)
end

function new_adapt!(k,d)
 # Same initial rho, s, bounds, imbalance factor and multiplier as before;
 # only replace complementarity by original-OT dual infeasibility.
 opt=max(d.eta_d,d.eta_g);rho=k.rho;newrho=rho
 if d.eta_p>5opt;newrho=min(.3,1.2rho);elseif d.eta_p<opt/5;newrho=max(.003,rho/1.2);end
 if newrho!=rho;SeparableKernel.change_rho!(k,newrho);end
end
