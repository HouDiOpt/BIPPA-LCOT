module GuardedGeneralCPU

using LinearAlgebra
include("../GeneralKernel.jl")
using .GeneralKernel

export step_guarded!, ScreenWork, screened_check!

"""Experimental General-C update. Every C entry is read; only tiny exp terms are omitted.

The returned bound concerns one log-sum-exp evaluation in real arithmetic.
It is not a certified full-trajectory error bound. The independent full
Float64 original-OT check must still decide convergence.
"""
function step_guarded!(k::GeneralKernel.State,p::GeneralKernel.Problem; epsilon=1e-12)
    epsilon>0 && isfinite(epsilon) || throw(ArgumentError("epsilon must be positive finite"))
    m,n=size(p.C)
    W=log(max(m,n)/epsilon)
    k.tau += 1/k.rho
    @inbounds for j in 1:n
        k.arg[j]=k.lb[j]+k.ell[j]
    end
    fill!(k.rowmax,-Inf)
    fill!(k.rows,0.0) # temporary rounding scale, overwritten by every full check
    @inbounds for j in 1:n, i in 1:m
        d=k.tau*p.C[i,j]
        v=k.arg[j]-d
        k.rowmax[i]=max(k.rowmax[i],v)
        k.rows[i]=max(k.rows[i],abs(k.arg[j])+abs(d))
    end
    fill!(k.rowsum,0.0)
    row_omitted=0;column_omitted=0;max_tail=0.0;max_guard=0.0
    @inbounds for i in 1:m
        hi=k.rowmax[i]
        guard=128eps(Float64)*(1+k.rows[i]+abs(hi))
        max_guard=max(max_guard,guard)
        omitted=0
        for j in 1:n
            v=k.arg[j]-k.tau*p.C[i,j]
            if v+guard<hi-W
                omitted+=1
            else
                k.rowsum[i]+=exp(v-hi)
            end
        end
        acc=k.rowsum[i]
        acc>0 && isfinite(acc) || throw(ErrorException("invalid guarded row sum"))
        max_tail=max(max_tail,log1p(omitted*exp(-W)/acc))
        row_omitted+=omitted
        new=p.loga[i]-hi-log(acc)
        k.alpha[i]=k.rho*(new-k.la[i]);k.la[i]=new
    end
    @inbounds for j in 1:n
        hi=-Inf;big=0.0
        for i in 1:m
            d=k.tau*p.C[i,j]
            hi=max(hi,k.la[i]-d)
            big=max(big,abs(k.la[i])+abs(d))
        end
        guard=128eps(Float64)*(1+big+abs(hi))
        max_guard=max(max_guard,guard)
        total=0.0;omitted=0
        for i in 1:m
            v=k.la[i]-k.tau*p.C[i,j]
            if v+guard<hi-W
                omitted+=1
            else
                total+=exp(v-hi)
            end
        end
        total>0 && isfinite(total) || throw(ErrorException("invalid guarded column sum"))
        max_tail=max(max_tail,log1p(omitted*exp(-W)/total))
        column_omitted+=omitted
        new=p.logb[j]-hi-log(total)
        lv=new-k.lb[j]
        k.beta[j]=k.rho*lv;k.lb[j]=new
        k.ell[j]=(1-k.s)*k.ell[j]+k.s*lv
    end
    k.iteration+=1
    all(isfinite,k.la) && all(isfinite,k.lb) && all(isfinite,k.ell) &&
        all(isfinite,k.alpha) && all(isfinite,k.beta) ||
        throw(ErrorException("nonfinite guarded General-C state"))
    (;row_omitted,column_omitted,max_one_lse_tail_bound=max_tail,max_rounding_guard=max_guard)
end

mutable struct ScreenWork
    rowmass::Vector{Float64}
    colmass::Vector{Float64}
    rowtail::Vector{Float64}
    coltail::Vector{Float64}
    rowmax::Vector{Float64}
    rowbig::Vector{Float64}
    rowq::Vector{Float64}
    maxabsC::Float64
end

function ScreenWork(p::GeneralKernel.Problem)
    m,n=size(p.C)
    ScreenWork(zeros(m),zeros(n),zeros(m),zeros(n),fill(-Inf,m),
               zeros(m),zeros(m),maximum(abs,p.C))
end

function exact_branch(d)
    opt=max(d.eta_d,d.eta_g)
    d.eta_p>5opt ? :increase : d.eta_p<opt/5 ? :decrease : :hold
end

"""General-C error-controlled rejection screen; an uncertain case calls full check.

The dual interval follows q_i=max_j(alpha_i+beta_j-C_ij)_+ and
||q||_2 <= ||(alpha+beta-C)_+||_F <= sqrt(n)||q||_2. Unlike the old grid
minimization, q scans actual C. Signed costs use max(abs,C) for objective error.
Numerical padding is pragmatic Float64 protection, not directed-rounding proof.
"""
function screened_check!(k::GeneralKernel.State,p::GeneralKernel.Problem,w::ScreenWork;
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
        for j in 1:n
            v=k.la[i]+k.lb[j]-k.tau*p.C[i,j]
            if v+guard<hi-W
                skipped+=1
                w.rowtail[i]+=tailunit;w.coltail[j]+=tailunit
            else
                mass=scale*exp(v-hi)
                w.rowmass[i]+=mass;w.colmass[j]+=mass
                po+=p.C[i,j]*mass
            end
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

end
