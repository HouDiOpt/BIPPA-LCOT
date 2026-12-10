# Same four KKT definitions, accumulated in one traversal. C remains the exact
# input matrix. No support approximation, truncation, or change of tolerance.
function fused_check(k,p,cden=1+norm(p.C),pden=1+norm(vcat(p.a,p.b[1:end-1])))
 shift=k.beta[end]
 aa=k.alpha .+shift;bb=k.beta .-shift
 fill!(k.rowout,0.);fill!(k.colout,0.)
 np2=0.;ns2=0.;nd2=0.;nc2=0.;pobj=0.;zeros_count=0
 @inbounds for j in axes(p.C,2),i in axes(p.C,1)
  v=exp(k.la[i]+k.lb[j]-k.tau*p.C[i,j])
  slack=p.C[i,j]-aa[i]-bb[j]
  st=aa[i]+bb[j]+slack-p.C[i,j]
  co=v-max(v-slack,0.)
  np2+=v*v;ns2+=slack*slack;nd2+=st*st;nc2+=co*co
  pobj+=p.C[i,j]*v;k.rowout[i]+=v;k.colout[j]+=v
  zeros_count+=(v==0.)
 end
 nP=sqrt(np2);nS=sqrt(ns2)
 k.rowout .-=p.a;k.colout .-=p.b
 ep=sqrt(sum(abs2,k.rowout)+sum(abs2,view(k.colout,1:length(k.colout)-1)))/pden
 ed=sqrt(nd2)/cden;ec=sqrt(nc2)/(1+nP+nS)
 dobj=dot(p.a,aa)+dot(p.b,bb)
 eg=abs(pobj-dobj)/(1+abs(pobj)+abs(dobj));eta=max(ep,ed,ec,eg)
 @assert all(isfinite,(ep,ed,ec,eg,eta,pobj,dobj,nP,nS))
 (;eta_p=ep,eta_d=ed,eta_c=ec,eta_g=eg,eta_all=eta,primal_objective=pobj,dual_objective=dobj,zeros=zeros_count)
end
