const VML_LIB=Main.MKL.libmkl_rt
function step_vml_mask!(k::State,p::Problem,vxin::Vector{Float64},vxout::Vector{Float64},mask::Vector{Bool})
    m,n=size(p.C)
    k.tau += 1/k.rho
    @inbounds for j in 1:n
        k.arg[j]=k.lb[j]+k.ell[j]
    end
    fill!(k.rowmax,-Inf)
    @inbounds for j in 1:n, i in 1:m
        v=k.arg[j]-k.tau*p.C[i,j]
        k.rowmax[i]=max(k.rowmax[i],v)
    end
    fill!(k.rowsum,0.0)
    length(vxin)>=m && length(vxout)>=m && length(mask)>=m || throw(DimensionMismatch("VML buffers"))
    @inbounds for j in 1:n
        for i in 1:m
            v=k.arg[j]-k.tau*p.C[i,j]-k.rowmax[i]
            mask[i]=v < -746.0
            vxin[i]=mask[i] ? 0.0 : v
        end
        ccall((:vdExp,VML_LIB),Cvoid,(Cint,Ptr{Cdouble},Ptr{Cdouble}),
              Cint(m),vxin,vxout)
        for i in 1:m
            k.rowsum[i]+=(mask[i] ? 0.0 : vxout[i])
        end
    end
    @inbounds for i in 1:m
        new=p.loga[i]-k.rowmax[i]-log(k.rowsum[i])
        k.alpha[i]=k.rho*(new-k.la[i]);k.la[i]=new
    end
    @inbounds for j in 1:n
        hi=-Inf
        for i in 1:m
            hi=max(hi,k.la[i]-k.tau*p.C[i,j])
        end
        total=0.0
        for i in 1:m
            v=k.la[i]-k.tau*p.C[i,j]-hi
            mask[i]=v < -746.0
            vxin[i]=mask[i] ? 0.0 : v
        end
        ccall((:vdExp,VML_LIB),Cvoid,(Cint,Ptr{Cdouble},Ptr{Cdouble}),
              Cint(m),vxin,vxout)
        for i in 1:m
            total+=(mask[i] ? 0.0 : vxout[i])
        end
        new=p.logb[j]-hi-log(total)
        lv=new-k.lb[j]
        k.beta[j]=k.rho*lv;k.lb[j]=new
        k.ell[j]=(1-k.s)*k.ell[j]+k.s*lv
    end
    k.iteration+=1
    all(isfinite,k.la) && all(isfinite,k.lb) && all(isfinite,k.ell) &&
        all(isfinite,k.alpha) && all(isfinite,k.beta) ||
        throw(ErrorException("nonfinite general-C BADMM state"))
    nothing
end
