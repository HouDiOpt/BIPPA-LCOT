# Bounding the SAME Frobenius dual residual; no alternate stopping metric.
function cheap_dual_bounds(k,cd,scale)
 L=k.cost.nx
 mins,_=gridmin(k.beta,k.cost.rows,k.cost.cols,L,scale)
 # Real arithmetic: q_i=max_j(alpha_i+beta_j-C_ij)_+.
 # ||q||_2 <= ||(alpha+beta-C)_+||_F <= sqrt(n)||q||_2.
 # Practical Float64 padding, not a directed-rounding certificate.
 pad=1e-10*(1+maximum(abs,k.alpha)+maximum(abs,k.beta))
 sumlo=0.;sumhi=0.
 @inbounds for i in eachindex(k.alpha)
  delta=k.alpha[i]-mins[i]
  sumlo+=max(delta-pad,0.)^2;sumhi+=max(delta+pad,0.)^2
 end
 (lo=sqrt(sumlo)/cd,hi=sqrt(length(k.beta)*sumhi)/cd)
end

function dual_screen_gate(k,p,cd,iw,cw)
 t=time_ns();b=cheap_pg(k,p,iw,cw);cheap=(time_ns()-t)/1e9
 branch=interval_branch(b,0.,Inf);ed=NaN;dual=0.;bt=0.
 bounds=(lo=NaN,hi=NaN);bound_used=false;exact=false;saved=false
 fail=max(b.p_lo,b.g_lo)>1e-5+1e-9
 if !(fail && branch!="unknown")
  t=time_ns();bounds=cheap_dual_bounds(k,cd,iw.scale);bt=(time_ns()-t)/1e9;bound_used=true
  branch=interval_branch(b,bounds.lo,bounds.hi)
  fail=max(b.p_lo,b.g_lo,bounds.lo)>1e-5+1e-9
  saved=fail && branch!="unknown"
  if !saved
   t=time_ns();ed=dual_structured(k,p,cd);dual=(time_ns()-t)/1e9;exact=true
   de=1e-12*(1+abs(ed));branch=interval_branch(b,max(0.,ed-de),ed+de)
   fail=max(b.p_lo,b.g_lo,ed-de)>1e-5+1e-9
  end
 end
 if fail && branch!="unknown"
  return (;screened=true,branch,eta=NaN,d=nothing,band=b,cheap_seconds=cheap,dual_seconds=dual,full_seconds=0.,
   bounds,cheap_dual_seconds=bt,bound_used,exact_dual_called=exact,dual_saved=saved)
 end
 t=time_ns();f=full_gate(k,p,cd;hint=ed);full=(time_ns()-t)/1e9
 (;screened=false,branch=f.branch,eta=f.eta,d=f.d,band=b,cheap_seconds=cheap,dual_seconds=dual,full_seconds=full,
   bounds,cheap_dual_seconds=bt,bound_used,exact_dual_called=exact,dual_saved=saved)
end
