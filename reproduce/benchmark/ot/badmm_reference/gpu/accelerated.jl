include("baseline_copy.jl")
using .GeneralBADMM, CUDA, LinearAlgebra

struct AccelWork{M,V}
 rowpart::M;colpart::M;objpart::M;dualpart::M
 omitted_row::V;omitted_col::V;dualcols::V
 a::Vector{Float64};b::Vector{Float64};Wrow::Float64;Wcol::Float64
end
function AccelWork(a,b;epsilon=1e-12)
 m,n=length(a),length(b);br,bc=cld(m,32),cld(n,32)
 # Upward conversion after high-precision computation protects the cutoff.
 window(N)=epsilon>0 ? Float64(log(BigFloat(2)*N/BigFloat(epsilon)),RoundUp) : Inf
 AccelWork(CUDA.zeros(Float64,m,bc),CUDA.zeros(Float64,n,br),CUDA.zeros(Float64,br,bc),CUDA.zeros(Float64,br,bc),
   CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),CUDA.zeros(Float64,n),a,b,window(n),window(m))
end
function tail_lse!(out,omitted,C,input,tau,nin,W,mixed)
 j=blockIdx().x;t=threadIdx().x
 sm=CuStaticSharedArray(Float64,256);sb=CuStaticSharedArray(Float64,256);ss=CuStaticSharedArray(Float64,256);sn=CuStaticSharedArray(Float64,256)
 mx=-Inf;big=0.;i=t
 while i<=nin
  @inbounds u=input[i];c=C[i,j];tc=tau*c;v=u-tc
  mx=max(mx,v);big=max(big,abs(u)+abs(tc));i+=256
 end
 @inbounds sm[t]=mx;sb[t]=big
 sync_threads();d=128
 while d>0
  if t<=d;@inbounds sm[t]=max(sm[t],sm[t+d]);sb[t]=max(sb[t],sb[t+d]);end
  sync_threads();d÷=2
 end
 @inbounds mx=sm[1];big=sb[1]
 # This scale includes arbitrary positive/negative C and cancellation.
 guard=128eps(Float64)*(1+big+abs(mx)+W)
 acc=0.;skip=0.;i=t
 while i<=nin
  @inbounds q=(input[i]-tau*C[i,j])-mx
  if isfinite(guard) && q+guard < -W
   skip+=1.
  else
   acc+=mixed ? Float64(exp(Float32(q))) : exp(q)
  end
  i+=256
 end
 @inbounds ss[t]=acc;sn[t]=skip
 sync_threads();d=128
 while d>0
  if t<=d;@inbounds ss[t]+=ss[t+d];sn[t]+=sn[t+d];end
  sync_threads();d÷=2
 end
 if t==1;@inbounds out[j]=mx+log(ss[1]);omitted[j]=sn[1];end
 return
end
function tail_step!(k,w;mixed=true)
 m,n=size(k.C);k.tau+=1/k.rho;k.arg .= k.lb .+ k.ell
 @cuda threads=256 blocks=m tail_lse!(k.rowout,w.omitted_row,k.Ct,k.arg,k.tau,n,w.Wrow,mixed)
 k.alpha .= k.rho .* ((k.loga .- k.rowout) .- k.la)
 k.la .= k.loga .- k.rowout
 @cuda threads=256 blocks=n tail_lse!(k.colout,w.omitted_col,k.C,k.la,k.tau,m,w.Wcol,mixed)
 k.beta .= k.rho .* ((k.logb .- k.colout) .- k.lb)
 k.ell .= (1-k.s) .* k.ell .+ k.s .* ((k.logb .- k.colout) .- k.lb)
 k.lb .= k.logb .- k.colout
 @cuda threads=256 blocks=1 GeneralBADMM.ellmax!(k.scratch,k.ell,n)
 @cuda threads=256 blocks=cld(n,256) GeneralBADMM.subtractmax!(k.ell,k.scratch,n)
 nothing
end

# Generic launch fusion: each output block also writes its normalization and
# corresponding dual/ell update. This uses only a,b,C and preserves state policy.
function update_lse!(omitted,C,la,lb,ell,loga,logb,alpha,beta,tau,rho,relax,nin,W,::Val{Mixed},::Val{Tail},::Val{Row}) where {Mixed,Tail,Row}
 j=blockIdx().x;t=threadIdx().x
 sm=CuStaticSharedArray(Float64,256);sb=CuStaticSharedArray(Float64,256)
 ss=CuStaticSharedArray(Float64,256);sn=CuStaticSharedArray(Float64,256)
 mx=-Inf;big=0.;i=t
 while i<=nin
  @inbounds u=Row ? lb[i]+ell[i] : la[i];tc=tau*C[i,j];v=u-tc
  mx=max(mx,v)
  if Tail;big=max(big,abs(u)+abs(tc));end
  i+=256
 end
 @inbounds sm[t]=mx;sb[t]=big
 sync_threads();d=128
 while d>0
  if t<=d;@inbounds sm[t]=max(sm[t],sm[t+d]);sb[t]=max(sb[t],sb[t+d]);end
  sync_threads();d÷=2
 end
 @inbounds mx=sm[1];big=sb[1]
 guard=128eps(Float64)*(1+big+abs(mx)+W);acc=0.;skip=0.;i=t
 while i<=nin
  @inbounds u=Row ? lb[i]+ell[i] : la[i];q=(u-tau*C[i,j])-mx
  if Tail && isfinite(guard) && q+guard < -W
   skip+=1.
  else
   acc+=Mixed ? Float64(exp(Float32(q))) : exp(q)
  end
  i+=256
 end
 @inbounds ss[t]=acc;sn[t]=skip
 sync_threads();d=128
 while d>0
  if t<=d;@inbounds ss[t]+=ss[t+d];sn[t]+=sn[t+d];end
  sync_threads();d÷=2
 end
 if t==1
  @inbounds v=mx+log(ss[1]);omitted[j]=sn[1]
  if Row
   @inbounds newla=loga[j]-v;alpha[j]=rho*(newla-la[j]);la[j]=newla
  else
   @inbounds newlb=logb[j]-v;delta=newlb-lb[j]
   @inbounds beta[j]=rho*delta;ell[j]=(1-relax)*ell[j]+relax*delta;lb[j]=newlb
  end
 end
 return
end
function fused_update_step!(k,w;mixed=true,tail=false)
 m,n=size(k.C);k.tau+=1/k.rho
 @cuda threads=256 blocks=m update_lse!(w.omitted_row,k.Ct,k.la,k.lb,k.ell,k.loga,k.logb,k.alpha,k.beta,k.tau,k.rho,k.s,n,w.Wrow,Val(mixed),Val(tail),Val(true))
 @cuda threads=256 blocks=n update_lse!(w.omitted_col,k.C,k.la,k.lb,k.ell,k.loga,k.logb,k.alpha,k.beta,k.tau,k.rho,k.s,m,w.Wcol,Val(mixed),Val(tail),Val(false))
 @cuda threads=256 blocks=1 GeneralBADMM.ellmax!(k.scratch,k.ell,n)
 @cuda threads=256 blocks=cld(n,256) GeneralBADMM.subtractmax!(k.ell,k.scratch,n)
 nothing
end

# Full FP64 original-point statistics: one C scan and one exp per entry.
# 32x32 tiles write deterministic row/column partial sums; no atomics/dense P.
function point_stats!(R,S,O,D,C,la,lb,al,be,tau,m,n,dual_columns)
 t=threadIdx().x;lane=mod(t-1,32)+1;warp=div(t-1,32)
 i0=(blockIdx().x-1)*32;j0=(blockIdx().y-1)*32;i=i0+lane
 P=CuStaticSharedArray(Float64,(32,32));so=CuStaticSharedArray(Float64,256);sd=CuStaticSharedArray(Float64,256)
 ob=0.;dn=0.
 for q=0:3
  jlocal=warp+1+8q;j=j0+jlocal;x=0.
  if i<=m && j<=n
   @inbounds c=C[i,j]
   # Match the independently recovered original point's explicit FP64
   # operation order; do not contract this cancellation-sensitive expression.
   score=CUDA.add_rn(CUDA.add_rn(la[i],lb[j]),-CUDA.mul_rn(tau,c))
   x=exp(score);ob+=c*x
   if j<=dual_columns
    @inbounds u=al[i]+be[j]-c
    # In partial mode use a downward guarded positive slack for rejection LB.
    if dual_columns<n;@inbounds u-=128eps(Float64)*(1+abs(al[i])+abs(be[j])+abs(c));end
    u=max(u,0.);dn+=u*u
   end
  end
  @inbounds P[lane,jlocal]=x
 end
 @inbounds so[t]=ob;sd[t]=dn
 sync_threads()
 if t<=32 && i<=m
  a=0.;for j=1:32;@inbounds a+=P[lane,j];end
  @inbounds R[i,blockIdx().y]=a
 end
 if 33<=t<=64
  j=j0+lane
  if j<=n
   a=0.;for l=1:32;@inbounds a+=P[l,lane];end
   @inbounds S[j,blockIdx().x]=a
  end
 end
 sync_threads();d=128
 while d>0
  if t<=d;@inbounds so[t]+=so[t+d];sd[t]+=sd[t+d];end
  sync_threads();d÷=2
 end
 if t==1;@inbounds O[blockIdx().x,blockIdx().y]=so[1];D[blockIdx().x,blockIdx().y]=sd[1];end
 return
end
function dual_only!(out,C,al,be,m)
 j=blockIdx().x;t=threadIdx().x;s=CuStaticSharedArray(Float64,256);z=0.;i=t
 while i<=m;@inbounds d=max(al[i]+be[j]-C[i,j],0.);z+=d*d;i+=256;end
 @inbounds s[t]=z
 sync_threads();d=128
 while d>0
  if t<=d;@inbounds s[t]+=s[t+d];end
  sync_threads();d÷=2
 end
 if t==1;@inbounds out[j]=s[1];end
 return
end
function fused_metrics(k,w;partial=false)
 m,n=size(k.C);dc=partial ? min(128,n) : n
 @cuda threads=256 blocks=(cld(m,32),cld(n,32)) point_stats!(w.rowpart,w.colpart,w.objpart,w.dualpart,k.C,k.la,k.lb,k.alpha,k.beta,k.tau,m,n,dc)
 rr=vec(Array(sum(w.rowpart;dims=2)));cc=vec(Array(sum(w.colpart;dims=2)))
 po=Float64(sum(w.objpart));dn=Float64(sum(w.dualpart));al,be=Array(k.alpha),Array(k.beta)
 shift=be[end];du=dot(w.a,al.+shift)+dot(w.b,be.-shift)
 ep=hypot(norm(rr.-w.a),norm(cc.-w.b))/k.pd;ed=sqrt(dn)/k.cd;eg=abs(po-du)/(1+abs(po)+abs(du))
 # Conservative denominator/reduction padding for partial lower bounds.
 if partial;ed/=1+128eps(Float64)*m*n;end
 (;eta_p=ep,eta_d=ed,eta_g=eg,emax=max(ep,ed,eg),primal_objective=po,dual_objective=du)
end
function screened_metrics(k,w,iter;force_full=false)
 if force_full;return fused_metrics(k,w),false;end
 d=fused_metrics(k,w;partial=true)
 # Exact nonnegative dual contribution gives a lower bound. Both rejection
 # and the decrease rho branch must be determined. Never accept this screen.
 pad=1e-9;lower=max(d.eta_d,d.eta_g-pad)
 if isfinite(d.emax) && lower>1e-5+pad && d.eta_p+pad<lower/5-pad
  return d,true
 end
 m,n=size(k.C);@cuda threads=256 blocks=n dual_only!(w.dualcols,k.C,k.alpha,k.beta,m)
 ed=sqrt(sum(w.dualcols))/k.cd
 (;d...,eta_d=ed,emax=max(d.eta_p,d.eta_g,ed)),false
end
function solve_accel(a,b,C;variant="tail_fused",mixed=true,maxit=1000000000,limit=180.)
 start=time_ns();k=GeneralBADMM.State(a,b,C);w=AccelWork(a,b);CUDA.synchronize();setup=(time_ns()-start)/1e9
 updates=checks=0.;status="iteration_limit";hist=NamedTuple[];it=0;lastskip=false;screened=0;max_tail=0.;skipped=0.;calls=0
 usetail=occursin("tail",variant);launch=occursin("launch",variant);fused=occursin("fused",variant);screen=occursin("screen",variant)
 for iter=1:maxit
  t=time_ns()
  if launch;fused_update_step!(k,w;mixed,tail=usetail)
  elseif usetail;tail_step!(k,w;mixed)
  else;GeneralBADMM.step!(k;mixed);end
  CUDA.synchronize();updates+=(time_ns()-t)/1e9;it=iter
  if iter==1 || iter%5==0 || iter==maxit
   t=time_ns();stopsoon=(time_ns()-start)/1e9>limit-1;skip=false
   if screen;d,skip=screened_metrics(k,w,iter;force_full=iter==1 || iter==maxit || stopsoon)
   elseif fused;d=fused_metrics(k,w)
   else;d=GeneralBADMM.metrics(k);end
   checks+=(time_ns()-t)/1e9;screened+=skip;lastskip=skip
   if usetail
    orow=Array(w.omitted_row);ocol=Array(w.omitted_col)
    max_tail=max(max_tail,log1p(maximum(orow)*exp(-w.Wrow)),log1p(maximum(ocol)*exp(-w.Wcol)))
    skipped+=sum(orow)+sum(ocol);calls+=2length(a)*length(b)
   end
   push!(hist,(;iteration=iter,rho=k.rho,screened=skip,elapsed=(time_ns()-start)/1e9,d...))
   if !isfinite(d.emax);status="nonfinite";break;end
   if !skip && d.emax<=1e-5;status="converged";break;end
   if (time_ns()-start)/1e9>=limit;status="time_limit";break;end
   if iter%5==0;GeneralBADMM.change_rho!(k,d);end
  end
 end
 # Always full FP64 validation of the actual final original point, including
 # after a diagnostic timeout; this is inside the measured solve window.
 final=lastskip ? fused_metrics(k,w) : d;pt=GeneralBADMM.point(k);CUDA.synchronize()
 (;point=pt,history=hist,iterations=it,status,main_seconds=(time_ns()-start)/1e9,setup_seconds=setup,update_seconds=updates,
  check_seconds=checks,screened_checks=screened,max_observed_log_tail_bound=max_tail,observed_omitted_fraction=calls==0 ? 0. : skipped/calls,internal_metrics=final)
end
