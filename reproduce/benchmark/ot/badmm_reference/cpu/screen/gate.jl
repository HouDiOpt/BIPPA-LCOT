# Screening only: guarded approximation can reject a check, never accept a solve.
mutable struct GateWork
 scan::ScanWork
 E::Matrix{Float64}
 G::Matrix{Float64}
end
GateWork(L)=GateWork(ScanWork(L),zeros(L,L),zeros(L,L))

function weighted_scan!(cw,arg,src,dest,L,scale,tau;epsilon=1e-8)
 w=cw.scan;V=w.V;T=w.T;W=w.W;D=w.D;E=cw.E;G=cw.G
 fill!(V,-Inf);V[src]=arg;fill!(E,0.);fill!(G,0.)
 if w.tau!=tau || w.scale!=scale
  for j=1:L,i=1:L;D[i,j]=tau*((i-j)^2/scale);end
  w.tau=tau;w.scale=scale
 end
 f=w.f;d=w.d;ids=w.ids;v=w.v;z=w.z;weight=tau/scale
 window=log(2L/epsilon);fill!(w.bounds,0.)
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
    threshold=M-window;acc=0.;val=0.;omitted=0
    for q=1:L
     u=stage==1 ? input[q,line] : input[line,q];ex=u-D[p,q]
     if ex+guard<threshold;omitted+=1
     else
      e=exp(ex-M);acc+=e
      c=(p-q)^2/scale;val+=e*(stage==1 ? c : E[line,q]+c)
     end
    end
    @assert acc>0
    value=M+log(acc)
    if stage==1;output[p,line]=value;E[p,line]=val/acc
    else;output[line,p]=value;G[line,p]=val/acc;end
    w.bounds[stage]=max(w.bounds[stage],log1p(omitted*exp(-window)/acc))
   end
  end
 end
 (;logmass=W[dest],conditional_cost=G[dest],tail_bound=sum(w.bounds))
end

function cheap_pg(k,p,iw,cw)
 L=k.cost.nx;scale=iw.scale
 # iw.W contains the last column log-product from the SAME completed update.
 @assert iw.tau==k.tau && scale>0
 a=weighted_scan!(cw,k.lb,k.cost.cols,k.cost.rows,L,scale,k.tau)
 mass=exp.(k.la.+a.logmass)
 cols=exp.(k.lb.+iw.W[k.cost.cols])
 den=1+norm(vcat(p.a,p.b));ep=norm(vcat(mass.-p.a,cols.-p.b))/den
 obj=dot(mass,a.conditional_cost)
 shift=k.beta[end];dual=dot(p.a,k.alpha.+shift)+dot(p.b,k.beta.-shift)
 # Conservative padding for Float64 operations. This is NOT an outward-
 # rounded interval certificate. Full untruncated checks alone may accept.
 pad=512eps(Float64)*(1+k.tau+maximum(abs,k.la)+maximum(abs,k.lb))
 rowrel=expm1(a.tail_bound+pad);colrel=expm1(sum(iw.bounds)+pad)
 eerr=hypot(norm(mass)*rowrel,norm(cols)*colrel)/den+pad
 oerr=sum(mass)*rowrel+pad*(1+abs(obj))
 ol=max(0.,obj-oerr);oh=obj+oerr
 gap(x)=abs(x-dual)/(1+abs(x)+abs(dual))
 gl=ol<=dual<=oh ? 0. : min(gap(ol),gap(oh));gh=max(gap(ol),gap(oh))
 (;p_lo=max(0.,ep-eerr),p_hi=ep+eerr,g_lo=max(0.,gl-pad),g_hi=gh+pad,
   eta_p=ep,eta_g=gap(obj),primal_objective=obj,dual_objective=dual,
   row_tail_bound=a.tail_bound,column_tail_bound=sum(iw.bounds),padding=pad)
end

function interval_branch(b,dl,dh)
 ol=max(dl,b.g_lo);oh=max(dh,b.g_hi)
 if b.p_lo>5oh+1e-9;return "increase"
 elseif b.p_hi<ol/5-1e-9;return "decrease"
 elseif b.p_lo>oh/5+1e-9 && b.p_hi<5ol-1e-9;return "hold"
 end
 "unknown"
end
function actual_branch(d)
 opt=max(d.eta_d,d.eta_g)
 d.eta_p>5opt ? "increase" : d.eta_p<opt/5 ? "decrease" : "hold"
end
function apply_branch!(k,branch)
 @assert branch in ("increase","decrease","hold")
 rho=branch=="increase" ? min(.3,1.2k.rho) : branch=="decrease" ? max(.003,k.rho/1.2) : k.rho
 if rho!=k.rho;SeparableKernel.change_rho!(k,rho);end
end

# Same full check, skipping proof and dense guard as the frozen PDG driver.
function full_gate(k,p,cd;hint=NaN)
 g=pg_structured(k,p)
 needdual=!(g.eta_g>1e-5+1e-9 && g.eta_p<g.eta_g/5-1e-9)
 ed=needdual ? (isnan(hint) ? dual_structured(k,p,cd) : hint) : 0.
 d=(;g...,eta_d=ed);eta=max(d.eta_p,d.eta_d,d.eta_g);opt=max(ed,g.eta_g)
 if abs(eta-1e-5)<1e-9 || min(abs(g.eta_p-5opt),abs(g.eta_p-opt/5))<1e-10
  d=dense_pdg(k,p,cd);eta=max(d.eta_p,d.eta_d,d.eta_g)
 end
 (;d,eta,branch=actual_branch(d),dual_evaluated=needdual)
end

function screened_gate(k,p,cd,iw,cw)
 t=time_ns();b=cheap_pg(k,p,iw,cw);cheap=(time_ns()-t)/1e9
 branch=interval_branch(b,0.,Inf);ed=NaN;dual=0.
 fail=max(b.p_lo,b.g_lo)>1e-5+1e-9
 # An interval must prove BOTH rejection and the same rho decision.
 if !(fail && branch!="unknown")
  t=time_ns();ed=dual_structured(k,p,cd);dual=(time_ns()-t)/1e9
  de=1e-12*(1+abs(ed));branch=interval_branch(b,max(0.,ed-de),ed+de)
  fail=max(b.p_lo,b.g_lo,ed-de)>1e-5+1e-9
 end
 if fail && branch!="unknown"
  return (;screened=true,branch,eta=NaN,d=nothing,band=b,cheap_seconds=cheap,dual_seconds=dual,full_seconds=0.)
 end
 t=time_ns();f=full_gate(k,p,cd;hint=ed);full=(time_ns()-t)/1e9
 (;screened=false,branch=f.branch,eta=f.eta,d=f.d,band=b,cheap_seconds=cheap,dual_seconds=dual,full_seconds=full)
end
