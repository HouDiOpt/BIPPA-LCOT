function screened_check_contiguous!(k::GeneralKernel.State,p::GeneralKernel.Problem,w::ScreenWork;
                         tol=1e-5,epsilon=1e-12)
    m,n=size(p.C)
    W=log(max(m,n)/epsilon)
    fill!(w.rowmass,0.0);fill!(w.colmass,0.0)
    fill!(w.rowtail,0.0);fill!(w.coltail,0.0)
    fill!(w.rowmax,-Inf);fill!(w.rowbig,0.0);fill!(w.rowq,0.0)
    @inbounds for j in 1:n, i in 1:m
        d=k.tau*p.C[i,j]
        u=k.la[i]+k.lb[j]
        w.rowmax[i]=max(w.rowmax[i],u-d)
        w.rowbig[i]=max(w.rowbig[i],abs(u)+abs(d))
        w.rowq[i]=max(w.rowq[i],k.alpha[i]+k.beta[j]-p.C[i,j])
    end
    po=0.0;skipped=0
    scales=Vector{Float64}(undef,m)
    guards=Vector{Float64}(undef,m)
    tailunits=Vector{Float64}(undef,m)
    @inbounds for i in 1:m
        hi=w.rowmax[i]
        scale=exp(hi)
        guard=128eps(Float64)*(1+w.rowbig[i]+abs(hi))
        tailunit=scale*exp(-W)
        if !(isfinite(scale) && isfinite(tailunit))
            d=GeneralKernel.check(k,p)
            return (;screened=false,branch=exact_branch(d),full=d,reason=:nonfinite_scale,
                    skipped_terms=skipped)
        end
        scales[i]=scale;guards[i]=guard;tailunits[i]=tailunit
    end
    # Column-major C reads are contiguous. Each row/column marginal still
    # accumulates its entries in the same order as the original implementation.
    @inbounds for j in 1:n, i in 1:m
        v=k.la[i]+k.lb[j]-k.tau*p.C[i,j]
        if v+guards[i]<w.rowmax[i]-W
            skipped+=1
            w.rowtail[i]+=tailunits[i];w.coltail[j]+=tailunits[i]
        else
            mass=scales[i]*exp(v-w.rowmax[i])
            w.rowmass[i]+=mass;w.colmass[j]+=mass
            po+=p.C[i,j]*mass
        end
    end
    pad=512eps(Float64)*(1+maximum(abs,k.la)+maximum(abs,k.lb)+
                          abs(k.tau)*w.maxabsC+maximum(abs,k.alpha)+maximum(abs,k.beta))
    ep=hypot(norm(w.rowmass-p.a),norm(w.colmass-p.b))/p.pdenom
    masspad=expm1(pad)
    ep_error=hypot(norm(w.rowtail)+masspad*norm(w.rowmass),
                   norm(w.coltail)+masspad*norm(w.colmass))/p.pdenom+pad
    objective_error=w.maxabsC*(sum(w.rowtail)+masspad*sum(w.rowmass))+
                    pad*(1+abs(po))
    dual=dot(p.a,k.alpha)+dot(p.b,k.beta)
    numerator=abs(po-dual)
    dlo=1+max(abs(po)-objective_error,0.0)+abs(dual)
    dhi=1+abs(po)+objective_error+abs(dual)
    glo=max(numerator-objective_error,0.0)/dhi
    ghi=(numerator+objective_error)/dlo
    qpad=pad*(1+maximum(abs,w.rowq))
    qlo=max.(w.rowq.-qpad,0.0)
    qhi=max.(w.rowq.+qpad,0.0)
    dual_lo=norm(qlo)/(1+p.cnorm)
    dual_hi=sqrt(n)*norm(qhi)/(1+p.cnorm)
    plo=max(ep-ep_error,0.0);phi=ep+ep_error
    safety=1e-9
    optlo=max(dual_lo,glo);opthi=max(dual_hi,ghi)
    branch=if plo>5opthi+safety
        :increase
    elseif phi<optlo/5-safety
        :decrease
    elseif plo>opthi/5+safety && phi<5optlo-safety
        :hold
    else
        :unknown
    end
    fail=max(plo,glo,dual_lo)>tol+safety
    interval=(;primal_lo=plo,primal_hi=phi,dual_lo,dual_hi,gap_lo=glo,gap_hi=ghi,
               objective_error,padding=pad)
    if fail && branch!=:unknown && all(isfinite,Tuple(interval))
        return (;screened=true,branch,full=nothing,reason=:proved_rejection,
                skipped_terms=skipped,interval)
    end
    d=GeneralKernel.check(k,p)
    (;screened=false,branch=exact_branch(d),full=d,reason=:uncertain_or_near_stop,
      skipped_terms=skipped,interval)
end
