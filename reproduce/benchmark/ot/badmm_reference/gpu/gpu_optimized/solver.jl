
include(joinpath(@__DIR__,"../gpu_badmm/solver.jl"))
struct OptGPUWork{G,M,V}
 g::G; b1::M; b2::M; maxell::V
end
function OptGPUWork(k)
 g=GPUWork(k);L=k.cost.nx
 OptGPUWork(g,CUDA.zeros(Float64,L,L),CUDA.zeros(Float64,L,L),CUDA.zeros(Float64,1))
end
function scatter_sum!(V,a,b,ids,n)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=n;@inbounds V[ids[i]]=a[i]+b[i];end
 return
end
function row_update!(la,alpha,loga,W,rows,rho,n)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=n
  @inbounds begin
   val=loga[i]-W[rows[i]];alpha[i]=rho*(val-la[i]);la[i]=val
  end
 end
 return
end
function col_update!(lb,beta,ell,logb,W,cols,rho,s,n)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=n
  @inbounds begin
   val=logb[i]-W[cols[i]];lv=val-lb[i];beta[i]=rho*lv
   ell[i]=(1-s)*ell[i]+s*lv;lb[i]=val
  end
 end
 return
end
function ell_max!(out,ell,n)
 tid=threadIdx().x;tmp=CuStaticSharedArray(Float64,256);v=-Inf
 i=tid
 while i<=n;@inbounds v=max(v,ell[i]);i+=256;end
 @inbounds tmp[tid]=v
 sync_threads()
 stride=128
 while stride>0
  if tid<=stride;@inbounds tmp[tid]=max(tmp[tid],tmp[tid+stride]);end
  sync_threads();stride÷=2
 end
 if tid==1;@inbounds out[1]=tmp[1];end
 return
end
function ell_normalize!(ell,out,n)
 i=(blockIdx().x-1)*blockDim().x+threadIdx().x
 if i<=n;@inbounds ell[i]-=out[1];end
 return
end
function opt_apply!(q,L,scale,tau)
 g=q.g
 @cuda threads=128 blocks=cld(L*L,128) lse_kernel!(g.T,g.V,q.b1,L,scale,tau,1)
 @cuda threads=128 blocks=cld(L*L,128) lse_kernel!(g.W,g.T,q.b2,L,scale,tau,2)
end
function opt_step!(k,q,w)
 g=q.g;k.tau+=1/k.rho;L=k.cost.nx;scale=round(Int,1/k.cost.Dx[1,2])
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.cols),128) scatter_sum!(g.V,g.lb,g.ell,g.cols,length(g.cols))
 opt_apply!(q,L,scale,k.tau)
 @cuda threads=128 blocks=cld(length(g.rows),128) row_update!(g.la,g.alpha,g.loga,g.W,g.rows,k.rho,length(g.rows))
 fill!(g.V,-Inf)
 @cuda threads=128 blocks=cld(length(g.rows),128) scatter_kernel!(g.V,g.la,g.rows,length(g.rows))
 opt_apply!(q,L,scale,k.tau)
 @cuda threads=128 blocks=cld(length(g.cols),128) col_update!(g.lb,g.beta,g.ell,g.logb,g.W,g.cols,k.rho,k.s,length(g.cols))
 @cuda threads=256 blocks=1 ell_max!(q.maxell,g.ell,length(g.cols))
 @cuda threads=128 blocks=cld(length(g.cols),128) ell_normalize!(g.ell,q.maxell,length(g.cols))
 w.tau=k.tau;w.scale=scale
 nothing
end
function opt_sync!(k,q,w)
 CUDA.synchronize()
 sync_host!(k,q.g);copyto!(w.W,q.g.W)
 # Only the current column pass is consumed by cheap_pg. Reduce at checks,
 # never after unused intermediate row products / unchecked iterations.
 w.bounds[1]=maximum(q.b1);w.bounds[2]=maximum(q.b2)
 @assert sum(w.bounds)<=1.01e-12
 nothing
end
opt_loop=replace_once(lowmem_loop,"function run_lowmem(","function run_gpu_opt(")
opt_loop=replace_once(opt_loop,"cw=variant!=\"full_check\" ? GateWork(L) : nothing",
 "qwork=OptGPUWork(k);CUDA.synchronize();cw=variant!=\"full_check\" ? GateWork(L) : nothing")
opt_loop=replace_once(opt_loop,"cached_step!(k,w)",
 "opt_step!(k,qwork,w);if iter==1 || iter%5==0 || iter==maxit;opt_sync!(k,qwork,w);end")
opt_loop=replace_once(opt_loop,"apply_branch!(k,branch)",
 "apply_branch!(k,branch);if k.rho!=rho;copyto!(qwork.g.ell,k.ell);CUDA.synchronize();end")
include_string(Main,opt_loop,joinpath(@__DIR__,"generated_optimized_loop.jl"))
