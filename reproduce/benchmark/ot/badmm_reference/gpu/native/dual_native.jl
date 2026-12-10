const native_module=CuModule(read(joinpath(@__DIR__,"dual_cub.ptx"),String))
const native_functions=Dict(i=>CuFunction(native_module,"dual_cub_$i") for i in (1,2,4,8))
function native_dual(k,p,cd,w::GPUDiagnostics)
 L=k.cost.nx;items=max(1,cld(nextpow(2,L),256));N=256items
 @assert items in (1,2,4,8)
 fill!(w.A,-Inf);fill!(w.B,-Inf)
 w.A[CuArray(k.cost.rows)]=CuArray(k.alpha);w.B[CuArray(k.cost.cols)]=CuArray(k.beta)
 scale=Float64(round(Int,1/k.cost.Dx[1,2]));f=native_functions[items]
 shmem=24N+4*256*8
 CUDA.attributes(f)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES]=shmem
 CUDA.cudacall(f,Tuple{CuPtr{Float64},CuPtr{Float64},CuPtr{Float64},Int32,Float64},
  w.dual,w.A,w.B,Int32(L),scale;threads=256,blocks=L*L,shmem)
 sqrt(sum(w.dual))/cd
end
