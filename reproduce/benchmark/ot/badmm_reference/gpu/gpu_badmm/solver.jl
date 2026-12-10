# GPU iteration backend, frozen CPU diagnostics/adaptation. Float64 only.
include(joinpath(@__DIR__, "../../cpu/structured_lowmem/solver.jl"))
using CUDA
CUDA.allowscalar(false)

struct GPUWork{A,I,M}
    la::A; lb::A; ell::A; alpha::A; beta::A; loga::A; logb::A; arg::A; rowout::A; colout::A
    rows::I; cols::I; V::M; T::M; W::M; bounds::M
end
function GPUWork(k)
    arrays=map(f->CuArray(getproperty(k,f)),(:la,:lb,:ell,:alpha,:beta,:loga,:logb,:arg,:rowout,:colout))
    L=k.cost.nx
    GPUWork(arrays...,CuArray(k.cost.rows),CuArray(k.cost.cols),CUDA.fill(-Inf,L,L),CUDA.zeros(Float64,L,L),CUDA.zeros(Float64,L,L),CUDA.zeros(Float64,L,L))
end
function scatter_kernel!(V,arg,src,n)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=n; @inbounds V[src[i]]=arg[i]; end
    return
end
# One GPU thread per output. Two O(L^3) coordinate passes, O(L^2) storage.
# Maxima are directly scanned (not the CPU distance transform). Same guarded
# truncation budget and q summation order; floating-point maxima may differ.
function lse_kernel!(output,input,bounds,L,scale,tau,stage)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=L*L
        p=mod(i-1,L)+1; line=div(i-1,L)+1
        M=-Inf; largest=0.0
        for q=1:L
            @inbounds u=stage==1 ? input[q,line] : input[line,q]
            if isfinite(u); largest=max(largest,abs(u)); end
            M=max(M,u-tau*((p-q)^2/scale))
        end
        value=-Inf; tail=0.0
        if isfinite(M)
            guard=128eps(Float64)*(1+largest+tau)
            threshold=M-log(2L/1e-12); acc=0.0; omitted=0
            for q=1:L
                @inbounds u=stage==1 ? input[q,line] : input[line,q]
                v=u-tau*((p-q)^2/scale)
                if v+guard<threshold; omitted+=1; else; acc+=exp(v-M); end
            end
            value=M+log(acc);tail=log1p(omitted*exp(-log(2L/1e-12))/acc)
        end
        @inbounds bounds[i]=tail
        @inbounds if stage==1; output[p,line]=value; else; output[line,p]=value; end
    end
    return
end
function gather_kernel!(out,W,dest,n)
    i=(blockIdx().x-1)*blockDim().x+threadIdx().x
    if i<=n; @inbounds out[i]=W[dest[i]]; end
    return
end
function gpu_apply!(out,g,arg,src,dest,L,scale,tau)
    fill!(g.V,-Inf)
    @cuda threads=128 blocks=cld(length(src),128) scatter_kernel!(g.V,arg,src,length(src))
    @cuda threads=128 blocks=cld(L*L,128) lse_kernel!(g.T,g.V,g.bounds,L,scale,tau,1)
    b1=maximum(g.bounds)
    @cuda threads=128 blocks=cld(L*L,128) lse_kernel!(g.W,g.T,g.bounds,L,scale,tau,2)
    b2=maximum(g.bounds)
    @cuda threads=128 blocks=cld(length(dest),128) gather_kernel!(out,g.W,dest,length(dest))
    (b1,b2)
end
function gpu_step!(k,g,w=nothing)
    k.tau+=1/k.rho
    L=k.cost.nx;scale=round(Int,1/k.cost.Dx[1,2]);rho=k.rho;s=k.s
    @. g.arg=g.lb+g.ell
    gpu_apply!(g.rowout,g,g.arg,g.cols,g.rows,L,scale,k.tau)
    @. g.alpha=rho*((g.loga-g.rowout)-g.la)
    @. g.la=g.loga-g.rowout
    bounds=gpu_apply!(g.colout,g,g.la,g.rows,g.cols,L,scale,k.tau)
    @assert sum(bounds)<=1.01e-12
    if w!==nothing;w.tau=k.tau;w.scale=scale;w.bounds.=bounds;end
    @. g.beta=rho*((g.logb-g.colout)-g.lb)
    @. g.ell=(1-s)*g.ell+s*((g.logb-g.colout)-g.lb)
    @. g.lb=g.logb-g.colout
    g.ell .-= maximum(g.ell)
    CUDA.synchronize()
    nothing
end
function sync_host!(k,g)
    for f in (:la,:lb,:ell,:alpha,:beta)
        copyto!(getproperty(k,f),getproperty(g,f))
    end
    @assert all(isfinite,k.la) && all(isfinite,k.lb) && all(isfinite,k.ell)
end
# Preserve loop checks, rho/s, success criteria and time-limit behavior exactly.
# Include transfer to host in update timing; diagnostics remain on the CPU.
gpu_loop=replace_once(lowmem_loop,"function run_lowmem(","function run_gpu(")
gpu_loop=replace_once(gpu_loop,"cw=variant!=\"full_check\" ? GateWork(L) : nothing",
    "gwork=GPUWork(k); CUDA.synchronize(); cw=variant!=\"full_check\" ? GateWork(L) : nothing")
gpu_loop=replace_once(gpu_loop,"cached_step!(k,w)",
    "gpu_step!(k,gwork,w); if iter==1 || iter%5==0 || iter==maxit; sync_host!(k,gwork); copyto!(w.W,gwork.W); end")
gpu_loop=replace_once(gpu_loop,"apply_branch!(k,branch)","apply_branch!(k,branch); copyto!(gwork.ell,k.ell); CUDA.synchronize()")
include_string(Main,gpu_loop,joinpath(@__DIR__,"generated_gpu_loop.jl"))
