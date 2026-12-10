# Arbitrary dense C backend: row logsumexp reads column-major C cooperatively,
# eliminating the second full cost matrix. No geometry or cost reconstruction.
function native_state(a,b,C;rho=.1,s=1.5)
 @assert size(C)==(length(a),length(b)) && all(isfinite,C)
 m,n=size(C);dC=CuArray(C);da,db=CuArray(a),CuArray(b);la,lb=CuArray(log.(a)),CuArray(log.(b))
 GeneralBADMM.State(dC,dC,da,db,la,lb,CUDA.zeros(Float64,n),CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),copy(la),copy(lb),
  CUDA.zeros(Float64,n),CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),CUDA.zeros(Float64,m),CUDA.zeros(Float64,n),CUDA.zeros(Float64,n),CUDA.zeros(Float64,1),
  0.,rho,s,1+norm(C),1+norm(vcat(a,b)))
end
function native_row_update!(omitted,C,la,lb,ell,loga,alpha,tau,rho,m,n,W,::Val{Mixed},::Val{Tail}) where {Mixed,Tail}
 t=threadIdx().x;r=mod(t-1,8)+1;group=div(t-1,8);i=(blockIdx().x-1)*8+r
 sm=CuStaticSharedArray(Float64,(8,32));sb=CuStaticSharedArray(Float64,(8,32));ss=CuStaticSharedArray(Float64,(8,32));sn=CuStaticSharedArray(Float64,(8,32))
 mx=-Inf;big=0.;j=group+1
 if i<=m
  while j<=n
   @inbounds u=lb[j]+ell[j];tc=tau*C[i,j];mx=max(mx,u-tc)
   if Tail;big=max(big,abs(u)+abs(tc));end
   j+=32
  end
 end
 @inbounds sm[r,group+1]=mx;sb[r,group+1]=big
 sync_threads()
 if group==0
  for q=2:32;@inbounds mx=max(mx,sm[r,q]);big=max(big,sb[r,q]);end
  @inbounds sm[r,1]=mx;sb[r,1]=big
 end
 sync_threads();@inbounds mx=sm[r,1];big=sb[r,1]
 guard=128eps(Float64)*(1+big+abs(mx)+W);acc=0.;skip=0.;j=group+1
 if i<=m
  while j<=n
   @inbounds v=((lb[j]+ell[j])-tau*C[i,j])-mx
   if Tail && isfinite(guard) && v+guard < -W;skip+=1.
   else;acc+=Mixed ? Float64(exp(Float32(v))) : exp(v);end
   j+=32
  end
 end
 @inbounds ss[r,group+1]=acc;sn[r,group+1]=skip
 sync_threads()
 if group==0 && i<=m
  for q=2:32;@inbounds acc+=ss[r,q];skip+=sn[r,q];end
  @inbounds newla=loga[i]-(mx+log(acc));alpha[i]=rho*(newla-la[i]);la[i]=newla;omitted[i]=skip
 end
 return
end
function native_matrix_step!(k,w;mixed=true,tail=false)
 m,n=size(k.C);k.tau+=1/k.rho
 @cuda threads=256 blocks=cld(m,8) native_row_update!(w.omitted_row,k.C,k.la,k.lb,k.ell,k.loga,k.alpha,k.tau,k.rho,m,n,w.Wrow,Val(mixed),Val(tail))
 @cuda threads=256 blocks=n update_lse!(w.omitted_col,k.C,k.la,k.lb,k.ell,k.loga,k.logb,k.alpha,k.beta,k.tau,k.rho,k.s,m,w.Wcol,Val(mixed),Val(tail),Val(false))
 @cuda threads=256 blocks=1 GeneralBADMM.ellmax!(k.scratch,k.ell,n)
 @cuda threads=256 blocks=cld(n,256) GeneralBADMM.subtractmax!(k.ell,k.scratch,n)
 nothing
end
