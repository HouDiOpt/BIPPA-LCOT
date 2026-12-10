module GeneralKernel

using LinearAlgebra

export Problem, State, step!, check, change_rho!, compact_point,
       primal_matrices, state_distance

"""Unregularized OT input. The solver receives only marginals and a dense cost."""
struct Problem
    a::Vector{Float64}
    b::Vector{Float64}
    C::Matrix{Float64}
    loga::Vector{Float64}
    logb::Vector{Float64}
    cnorm::Float64
    pdenom::Float64
    function Problem(a::Vector{Float64}, b::Vector{Float64}, C::Matrix{Float64})
        size(C) == (length(a), length(b)) || throw(DimensionMismatch("C and marginals"))
        isempty(a) && throw(ArgumentError("empty source"))
        isempty(b) && throw(ArgumentError("empty target"))
        all(isfinite, C) && all(isfinite, a) && all(isfinite, b) ||
            throw(ArgumentError("nonfinite OT input"))
        all(>(0), a) && all(>(0), b) || throw(ArgumentError("nonpositive mass"))
        abs(sum(a)-1) <= 1e-12 && abs(sum(b)-1) <= 1e-12 ||
            throw(ArgumentError("marginals must have unit mass"))
        new(a,b,C,log.(a),log.(b),norm(C),1+norm(vcat(a,b)))
    end
end

mutable struct State
    la::Vector{Float64}
    lb::Vector{Float64}
    ell::Vector{Float64}
    alpha::Vector{Float64}
    beta::Vector{Float64}
    arg::Vector{Float64}
    rowmax::Vector{Float64}
    rowsum::Vector{Float64}
    rows::Vector{Float64}
    cols::Vector{Float64}
    tau::Float64
    rho::Float64
    s::Float64
    iteration::Int
end

function State(p::Problem; rho=0.1, s=1.5)
    rho>0 && isfinite(rho) && s>0 && isfinite(s) ||
        throw(ArgumentError("rho and s must be positive finite"))
    m,n=size(p.C)
    State(copy(p.loga),copy(p.logb),zeros(n),zeros(m),zeros(n),copy(p.logb),
          zeros(m),zeros(m),zeros(m),zeros(n),0.0,rho,s,0)
end

"""Full dense-C log-domain BADMM update, with no grid/separable information."""
function step!(k::State,p::Problem)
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
    @inbounds for j in 1:n, i in 1:m
        k.rowsum[i]+=exp(k.arg[j]-k.tau*p.C[i,j]-k.rowmax[i])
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
            total+=exp(k.la[i]-k.tau*p.C[i,j]-hi)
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

function change_rho!(k::State,rho::Float64)
    0.003<=rho<=0.3 || throw(ArgumentError("rho outside approved adaptive interval"))
    k.ell .*= k.rho/rho # Preserve the unscaled column-constant split multiplier.
    k.rho=rho
    nothing
end

"""Original-OT ot_pdg_v1 check in Float64; independent checker repeats it."""
function check(k::State,p::Problem)
    m,n=size(p.C)
    fill!(k.rows,0.0);fill!(k.cols,0.0)
    shift=k.beta[end]
    nsq=csq=po=negdual=0.0
    @inbounds for j in 1:n, i in 1:m
        c=p.C[i,j]
        plan=exp(k.la[i]+k.lb[j]-k.tau*c)
        slack=c-(k.alpha[i]+shift)-(k.beta[j]-shift)
        k.rows[i]+=plan;k.cols[j]+=plan
        nsq+=plan*plan;csq+=c*c;po+=c*plan
        negdual+=min(slack,0.0)^2
    end
    ep=hypot(norm(k.rows-p.a),norm(k.cols-p.b))/p.pdenom
    ed=sqrt(negdual)/(1+sqrt(csq))
    dobj=dot(p.a,k.alpha)+dot(p.b,k.beta)
    eg=abs(po-dobj)/(1+abs(po)+abs(dobj))
    emax=max(ep,ed,eg)
    all(isfinite,(ep,ed,eg,emax,po,dobj,nsq)) ||
        throw(ErrorException("nonfinite general-C original-OT check"))
    (;eta_p=ep,eta_d=ed,eta_g=eg,emax,primal_objective=po,
      dual_objective=dobj,plan_norm=sqrt(nsq))
end

function compact_point(k::State)
    shift=k.beta[end]
    (;la=copy(k.la),lb=copy(k.lb),tau=k.tau,
      alpha=k.alpha .+ shift,beta=k.beta .- shift)
end

"""Dense X,Y and actual column split multiplier for small trajectory pilots."""
function primal_matrices(k::State,p::Problem)
    m,n=size(p.C)
    X=Matrix{Float64}(undef,m,n);Y=similar(X)
    @inbounds for j in 1:n, i in 1:m
        c=p.C[i,j]
        X[i,j]=exp(k.la[i]+k.arg[j]-k.tau*c)
        Y[i,j]=exp(k.la[i]+k.lb[j]-k.tau*c)
    end
    X,Y,-k.rho .* k.ell
end

function state_distance(x::State,y::State,p::Problem)
    X,Y,Z=primal_matrices(x,p)
    XX,YY,ZZ=primal_matrices(y,p)
    norm(X-XX)+norm(Y-YY)+sqrt(length(p.a))*norm(Z-ZZ)
end

end
