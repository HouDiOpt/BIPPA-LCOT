# Same sorted squared-hinge Frobenius residual. Replace only the serial
# suffix Welford loop by associative Welford merges across 256 threads.
# Local contiguous suffixes + a block suffix scan; all Float64, no raw
# second-moment subtraction and no change to the original dual inequalities.
dual_source=read(joinpath(source_root,"gpu_diagnostics","solver.jl"),String)
dual_source="function dual_parallel_kernel!("*first(split(last(split(dual_source,"function dual_kernel!(")),"\nfunction gpu_dual_structured("))
dual_source=replace_once(dual_source,"vals=CuStaticSharedArray(Float64,512);mu=CuStaticSharedArray(Float64,512)",
 "vals=CuDynamicSharedArray(Float64,N);mu=CuDynamicSharedArray(Float64,N,8N)")
dual_source=replace_once(dual_source,"m2=CuStaticSharedArray(Float64,512);sums=CuStaticSharedArray(Float64,256)",
 "m2=CuDynamicSharedArray(Float64,N,16N);sums=CuStaticSharedArray(Float64,256);sm=CuStaticSharedArray(Float64,256);ss=CuStaticSharedArray(Float64,256);sn=CuStaticSharedArray(Float64,256)")
serial=""" if t==1
  mean=0.;ss=0.;count=0
  for h=N:-1:1
   @inbounds v=vals[h]
   if isfinite(v)
    count+=1;delta=v-mean;mean+=delta/count;ss+=delta*(v-mean)
   end
   @inbounds mu[h]=mean;@inbounds m2[h]=ss
  end
 end"""
parallel=""" chunk=cld(N,256);first=(t-1)*chunk+1;last=min(t*chunk,N)
 mean=0.;moment=0.;count=0.
 for h=last:-1:first
  @inbounds v=vals[h]
  if isfinite(v)
   count+=1.;delta=v-mean;mean+=delta/count;moment+=delta*(v-mean)
  end
  @inbounds mu[h]=mean;@inbounds m2[h]=moment
 end
 @inbounds sm[t]=mean;@inbounds ss[t]=moment;@inbounds sn[t]=count
 sync_threads()
 offset=1
 while offset<256
  m=mean;s=moment;n=count
  if t+offset<=256
   @inbounds n2=sn[t+offset];@inbounds m2b=sm[t+offset];@inbounds s2b=ss[t+offset]
   if n2>0.
    if n==0.;m=m2b;s=s2b;n=n2
    else;delta=m2b-m;nnew=n+n2;s+=s2b+delta*delta*(n*n2/nnew);m+=delta*(n2/nnew);n=nnew;end
   end
  end
  sync_threads()
  mean=m;moment=s;count=n
  @inbounds sm[t]=mean;@inbounds ss[t]=moment;@inbounds sn[t]=count
  sync_threads();offset*=2
 end
 if t<256
  @inbounds n2=sn[t+1];@inbounds m2b=sm[t+1];@inbounds s2b=ss[t+1]
  n=0.
  for h=last:-1:first
   @inbounds v=vals[h];n+=isfinite(v)
   if n2>0.
    @inbounds m=mu[h];@inbounds s=m2[h]
    if n==0.;m=m2b;s=s2b
    else;delta=m2b-m;nnew=n+n2;s+=s2b+delta*delta*(n*n2/nnew);m+=delta*(n2/nnew);end
    @inbounds mu[h]=m;@inbounds m2[h]=s
   end
  end
 end"""
serial_match=match(r" if t==1\n  mean=0\.;ss=0\.;count=0[\s\S]*?\n end(?=\n sync_threads\(\);total=)",dual_source)
@assert serial_match!==nothing
dual_source=replace_once(dual_source,serial_match.match,parallel)
include_string(Main,dual_source,joinpath(@__DIR__,"generated_dual_parallel.jl"))
function parallel_dual(k,p,cd,w::GPUDiagnostics)
 L=k.cost.nx
 fill!(w.A,-Inf);fill!(w.B,-Inf)
 w.A[CuArray(k.cost.rows)]=CuArray(k.alpha);w.B[CuArray(k.cost.cols)]=CuArray(k.beta)
 scale=round(Int,1/k.cost.Dx[1,2]);N=nextpow(2,L)
 ker=@cuda launch=false dual_parallel_kernel!(w.dual,w.A,w.B,L,scale,N)
 CUDA.attributes(ker.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES]=24N
 ker(w.dual,w.A,w.B,L,scale,N;threads=256,blocks=L*L,shmem=24N)
 sqrt(sum(w.dual))/cd
end
gpu_dual_structured(k,p,cd,w::FastDiagnostics)=parallel_dual(k,p,cd,w.g)
