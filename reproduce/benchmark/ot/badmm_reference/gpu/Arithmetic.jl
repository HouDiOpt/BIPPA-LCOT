include("GeneralBackend.jl");include("StructuredBackend.jl");include("io.jl")
using Random,Statistics
const LAST_BACKEND=Ref{Any}(nothing)
struct ArithmeticFactory{F};base::F;variant::Symbol;end
mutable struct ArithmeticBackend{B,W};inner::B;work::W;variant::Symbol;end
struct ArithmeticWork{M,V,Q};rm::M;rs::M;cm::M;cs::M;rh::V;ch::V;count::Q;end
function ArithmeticWork(m,n;structured=false)
 if structured
  ArithmeticWork(CUDA.zeros(Float64,1,1),CUDA.zeros(Float64,1,1),CUDA.zeros(Float64,1,1),CUDA.zeros(Float64,1,1),CUDA.fill(NaN,m*m),CUDA.fill(NaN,m*m),CUDA.zeros(Int64,2m*m))
 else
  ArithmeticWork(CUDA.zeros(Float64,m,cld(n,256)),CUDA.zeros(Float64,m,cld(n,256)),CUDA.zeros(Float64,n,cld(m,1024)),CUDA.zeros(Float64,n,cld(m,1024)),CUDA.fill(NaN,m),CUDA.fill(NaN,n),CUDA.zeros(Int64,2(m+n)))
 end
end
function SharedPolicy.init_backend(f::ArithmeticFactory,p)
 b=SharedPolicy.init_backend(f.base,p)
 w=f.variant==:stable ? nothing : f.base isa GeneralFactory ? ArithmeticWork(size(f.base.C)...) : ArithmeticWork(f.base.L,f.base.L;structured=true)
 x=ArithmeticBackend(b,w,f.variant);LAST_BACKEND[]=x;x
end
for f in (:sync_backend!,:pg_bounds,:dual_bounds,:exact_pg,:exact_dual,:get_rho,:return_point)
 @eval SharedPolicy.$f(x::ArithmeticBackend)=SharedPolicy.$f(x.inner)
end
SharedPolicy.set_rho!(x::ArithmeticBackend,r)=SharedPolicy.set_rho!(x.inner,r)
@inline function score(C,la,lb,ell,out,i,tau,::Val{Row}) where Row
 @inbounds Row ? lb[i]+ell[i]-tau*C[out,i] : la[i]-tau*C[i,out]
end
@inline ex(v,::Val{Mixed}) where Mixed=Mixed ? Float64(exp(Float32(v))) : exp(v)
@inline function commit!(la,lb,ell,loga,logb,al,be,j,v,rho,s,::Val{Row}) where Row
 if Row
  @inbounds z=loga[j]-v;al[j]=rho*(z-la[j]);la[j]=z
 else
  @inbounds z=logb[j]-v;d=z-lb[j];be[j]=rho*d;ell[j]=(1-s)*ell[j]+s*d;lb[j]=z
 end
end
# Score tiles are kept in per-thread registers: one C read instead of two.
function tile_lse!(PM,PS,C,la,lb,ell,tau,nout,nin,::Val{Row},::Val{Mixed},::Val{K}) where {Row,Mixed,K}
 nr=Row ? 8 : 1;ng=div(256,nr);t=threadIdx().x;r=mod(t-1,nr)+1;g=div(t-1,nr);j=(blockIdx().x-1)*nr+r
 sm=CuStaticSharedArray(Float64,256);ss=CuStaticSharedArray(Float64,256)
 start=(blockIdx().y-1)*ng*K+g+1
 vals=ntuple(q->begin i=start+(q-1)*ng;j<=nout && i<=nin ? score(C,la,lb,ell,j,i,tau,Val(Row)) : -Inf end,Val(K))
 mx=maximum(vals);sm[t]=mx;sync_threads();d=ng÷2
 while d>0
  if g<d;sm[t]=max(sm[t],sm[t+d*nr]);end
  sync_threads();d÷=2
 end
 mx=sm[r];acc=0.
 for q=1:K;v=vals[q];if isfinite(v);acc+=ex(v-mx,Val(Mixed));end;end
 ss[t]=acc;sync_threads();d=ng÷2
 while d>0
  if g<d;ss[t]+=ss[t+d*nr];end
  sync_threads();d÷=2
 end
 if g==0 && j<=nout;@inbounds PM[j,blockIdx().y]=mx;PS[j,blockIdx().y]=ss[r];end
 return
end
function finish_tiles!(PM,PS,la,lb,ell,loga,logb,al,be,rho,s,nout,nt,::Val{Row},::Val{Mixed}) where {Row,Mixed}
 j=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if j<=nout
  mx=-Inf;acc=0.
  for q=1:nt;@inbounds mx=max(mx,PM[j,q]);end
  for q=1:nt;@inbounds acc+=PS[j,q]*ex(PM[j,q]-mx,Val(Mixed));end
  commit!(la,lb,ell,loga,logb,al,be,j,mx+log(acc),rho,s,Val(Row))
 end
 return
end
# Cached score maximum supplies exponential scaling.

# With mixed FP32 exp, omitted subnormal tail relative to the maximum is bounded
# by nin*exp(-87+20), apart from normal rounding. No early state write occurs.
function scaled_full!(hint,count,C,la,lb,ell,loga,logb,al,be,tau,rho,s,nout,nin,::Val{Row},::Val{Mixed}) where {Row,Mixed}
 nr=Row ? 8 : 1;ng=div(256,nr);t=threadIdx().x;r=mod(t-1,nr)+1;g=div(t-1,nr);j=(blockIdx().x-1)*nr+r
 sm=CuStaticSharedArray(Float64,256);ss=CuStaticSharedArray(Float64,256)
 h=j<=nout ? hint[j] : 0.;mx=-Inf;acc=0.;i=g+1
 if j<=nout
  while i<=nin;v=score(C,la,lb,ell,j,i,tau,Val(Row));mx=max(mx,v);acc+=ex(v-h,Val(Mixed));i+=ng;end
 end
 sm[t]=mx;ss[t]=acc;sync_threads();d=ng÷2
 while d>0
  if g<d;sm[t]=max(sm[t],sm[t+d*nr]);ss[t]+=ss[t+d*nr];end
  sync_threads();d÷=2
 end
 mx=sm[r];total=ss[r];safe=isfinite(h) && isfinite(total) && total>0 && -20<=mx-h<=20
 # Every thread participates in barriers, even when different rows choose fallback.
 begin
  acc=safe && g==0 ? total : 0.;i=g+1
  if !safe && j<=nout
   while i<=nin;acc+=ex(score(C,la,lb,ell,j,i,tau,Val(Row))-mx,Val(Mixed));i+=ng;end
  end
  ss[t]=acc;sync_threads();d=ng÷2
  while d>0
   if g<d;ss[t]+=ss[t+d*nr];end
   sync_threads();d÷=2
  end
  total=ss[r];h=safe ? h : mx
 end
 if g==0 && j<=nout
  @inbounds hint[j]=mx
  ix=Row ? j : nin+j;count[ix]+=Int64(!safe);count[nout+nin+ix]+=1
  commit!(la,lb,ell,loga,logb,al,be,j,h+log(total),rho,s,Val(Row))
 end
 return
end
function general_arithmetic_step!(x)
 b=x.inner;k=b.k;w=x.work;m,n=size(k.C);k.tau+=1/k.rho
 for row in (true,false)
  no,ni=row ? (m,n) : (n,m);nr=row ? 8 : 1
  if x.variant==:blocked
   pm,ps=row ? (w.rm,w.rs) : (w.cm,w.cs);K=row ? 8 : 4;nt=size(pm,2)
   @cuda threads=256 blocks=(cld(no,nr),nt) tile_lse!(pm,ps,k.C,k.la,k.lb,k.ell,k.tau,no,ni,Val(row),Val(b.p.mixed),Val(K))
   @cuda threads=128 blocks=cld(no,128) finish_tiles!(pm,ps,k.la,k.lb,k.ell,k.loga,k.logb,k.alpha,k.beta,k.rho,k.s,no,nt,Val(row),Val(b.p.mixed))
  else
   h=row ? w.rh : w.ch
   @cuda threads=256 blocks=cld(no,nr) scaled_full!(h,w.count,k.C,k.la,k.lb,k.ell,k.loga,k.logb,k.alpha,k.beta,k.tau,k.rho,k.s,no,ni,Val(row),Val(b.p.mixed))
  end
 end
 @cuda threads=256 blocks=1 GeneralBADMM.ellmax!(k.scratch,k.ell,n)
 @cuda threads=256 blocks=cld(n,256) GeneralBADMM.subtractmax!(k.ell,k.scratch,n)
 b.epoch+=1;b.cached_epoch=-1;b.cached_dual=NaN;nothing
end
# Separable one-dimensional products. Identical marginals/scatter/update logic;
# only their LSE arithmetic changes, with cached scores held in registers.
function structured_lse!(out,input,D,hint,count,L,stage,::Val{K},::Val{Mixed},::Val{Scaled}) where {K,Mixed,Scaled}
 t=threadIdx().x;r=mod(t-1,8)+1;g=div(t-1,8);p=(blockIdx().x-1)*8+r;line=blockIdx().y;ix=(line-1)*L+p
 sm=CuStaticSharedArray(Float64,256);ss=CuStaticSharedArray(Float64,256)
 vals=ntuple(z->begin q=g+1+(z-1)*32;p<=L && q<=L ? (stage==1 ? input[q,line] : input[line,q])-D[p,q] : -Inf end,Val(K))
 mx=maximum(vals);h=Scaled && p<=L ? hint[ix] : 0.;acc=0.
 if Scaled;for z=1:K;if isfinite(vals[z]);acc+=ex(vals[z]-h,Val(Mixed));end;end;end
 sm[t]=mx;ss[t]=acc;sync_threads();d=16
 while d>0
  if g<d;sm[t]=max(sm[t],sm[t+8d]);ss[t]+=ss[t+8d];end
  sync_threads();d÷=2
 end
 mx=sm[r];total=ss[r];safe=Scaled && isfinite(h) && isfinite(total) && total>0 && -20<=mx-h<=20
 begin
  acc=safe && g==0 ? total : 0.
  if !safe;for z=1:K;if isfinite(vals[z]);acc+=ex(vals[z]-mx,Val(Mixed));end;end;end
  ss[t]=acc;sync_threads();d=16
  while d>0
   if g<d;ss[t]+=ss[t+8d];end
   sync_threads();d÷=2
  end
  total=ss[r];h=safe ? h : mx
 end
 if g==0 && p<=L
  v=isfinite(mx) ? h+log(total) : -Inf
  if Scaled;hint[ix]=mx;count[ix]+=Int64(!safe);count[L*L+ix]+=1;end
  if stage==1;out[p,line]=v;else;out[line,p]=v;end
 end
 return
end
function structured_arithmetic_apply!(f,w,L,scaled,mixed)
 g=f.q.g
 @cuda threads=256 blocks=(cld(L,8),L) structured_lse!(g.T,g.V,f.t.D,w.rh,w.count,L,1,Val(cld(L,32)),Val(mixed),Val(scaled))
 @cuda threads=256 blocks=(cld(L,8),L) structured_lse!(g.W,g.T,f.t.D,w.ch,w.count,L,2,Val(cld(L,32)),Val(mixed),Val(scaled))
end
function structured_arithmetic_step!(x)
 b=x.inner;k=b.k;f=b.work;w=x.work;q=f.q;g=q.g;k.tau+=1/k.rho;L=k.cost.nx;scale=round(Int,1/k.cost.Dx[1,2])
 @cuda threads=128 blocks=cld(L*L,128) cost_kernel!(f.t.D,f.t.C,L,scale,k.tau)
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.cols),128) scatter_sum!(g.V,g.lb,g.ell,g.cols,length(g.cols))
 structured_arithmetic_apply!(f,w,L,x.variant==:scaled,b.policy.mixed)
 @cuda threads=128 blocks=cld(length(g.rows),128) row_update!(g.la,g.alpha,g.loga,g.W,g.rows,k.rho,length(g.rows))
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.rows),128) scatter_kernel!(g.V,g.la,g.rows,length(g.rows))
 structured_arithmetic_apply!(f,w,L,x.variant==:scaled,b.policy.mixed)
 @cuda threads=128 blocks=cld(length(g.cols),128) col_update!(g.lb,g.beta,g.ell,g.logb,g.W,g.cols,k.rho,k.s,length(g.cols))
 @cuda threads=256 blocks=1 ell_max!(q.maxell,g.ell,length(g.cols))
 @cuda threads=128 blocks=cld(length(g.cols),128) ell_normalize!(g.ell,q.maxell,length(g.cols))
 b.cache.tau=k.tau;b.cache.scale=scale;b.epoch+=1;b.cached_epoch=-1;b.cached_dual=NaN;nothing
end
function SharedPolicy.step_backend!(x::ArithmeticBackend)
 if x.variant==:stable;SharedPolicy.step_backend!(x.inner)
 elseif x.inner isa GeneralBackend;general_arithmetic_step!(x)
 else;structured_arithmetic_step!(x);end
end
function fallback(x)
 x.work===nothing && return (0,0)
 v=Array(x.work.count);n=length(v)÷2;(sum(@view v[1:n]),sum(@view v[n+1:end]))
end
function restore!(x,pt)
 b=x.inner;k=b.k
 for f in (:la,:lb,:ell,:alpha,:beta);copyto!(getproperty(k,f),getproperty(pt,f));end
 k.tau=pt.tau;k.rho=pt.rho;k.s=pt.s
 if b isa StructuredBackend
  for f in (:la,:lb,:ell,:alpha,:beta);copyto!(getproperty(b.work.q.g,f),getproperty(pt,f));end
  b.cache.tau=k.tau
 end
 b.epoch+=1;b.cached_epoch=-1;b.cached_dual=NaN
 CUDA.synchronize();nothing
end
function copy_point(x)
 SharedPolicy.sync_backend!(x);p=SharedPolicy.return_point(x)
 (;la=copy(p.la),lb=copy(p.lb),ell=copy(p.ell),alpha=copy(p.alpha),beta=copy(p.beta),tau=p.tau,rho=p.rho,s=p.s)
end
