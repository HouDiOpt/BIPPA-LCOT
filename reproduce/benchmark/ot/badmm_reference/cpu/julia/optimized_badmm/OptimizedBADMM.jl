module OptimizedBADMM
using LinearAlgebra
using ..BregmanADMM: PreparedProblem
export State, Workspace, step!, measure!, normalize_base!, normalize_columns!, normalize_strided!
mutable struct State
    logX::Matrix{Float64}
    logY::Matrix{Float64}
    Z::Matrix{Float64}
    alpha::Vector{Float64}
    beta::Vector{Float64}
    log_row_normalizer::Vector{Float64}
    log_column_normalizer::Vector{Float64}
    iteration::Int
end
function State(p::PreparedProblem; Z0=zeros(1,length(p.b)))
    @assert size(Z0) in ((1,length(p.b)),size(p.C)) && all(isfinite,Z0)
    m,n=size(p.C); L=p.loga .+p.logb
    State(copy(L),copy(L),copy(Z0),zeros(m),zeros(n),zeros(m),zeros(n),0)
end
struct Workspace
    U::Matrix{Float64}
    E::Matrix{Float64}
    T::Matrix{Float64}
    rmax::Matrix{Float64}
    rsum::Matrix{Float64}
    cmax::Matrix{Float64}
    csum::Matrix{Float64}
    zrho::Matrix{Float64}
    alpha::Vector{Float64}
    beta::Vector{Float64}
    residual::Vector{Float64}
    normCdenom::Float64
    primaldenom::Float64
    fulldenom::Float64
    lpdenom::Float64
end
function Workspace(p::PreparedProblem, state::State)
    m,n=size(p.C)
    Workspace(zeros(m,n),zeros(m,n),zeros(m,n),zeros(m,1),zeros(m,1),zeros(1,n),zeros(1,n),
        similar(state.Z),zeros(m),zeros(n),zeros(m+n),1+norm(p.C),
        1+norm(vcat(p.a,p.b[1:end-1])),1+norm(vcat(p.a,p.b)),1+norm(p.a)+norm(p.b))
end
# Both methods leave U shifted by its directional maximum and sums in total.
function normalize_base!(U,E,mx,total,::Val{D}) where D
    maximum!(mx,U)
    U .-= mx
    E .= exp.(U)
    sum!(total,E)
    nothing
end
function normalize_columns!(U,E,mx,total,::Val{2})
    maximum!(mx,U);fill!(total,0.0)
    m,n=size(U)
    @inbounds for j=1:n
        @simd for i=1:m
            v=U[i,j]-mx[i]; U[i,j]=v; total[i]+=exp(v)
        end
    end
    nothing
end
function normalize_columns!(U,E,mx,total,::Val{1})
    maximum!(mx,U)
    m,n=size(U)
    @inbounds for j=1:n
        # Deliberately no fastmath or SIMD reassociation of the scalar sum.
        acc=0.0
        for i=1:m
            v=U[i,j]-mx[j];U[i,j]=v;acc+=exp(v)
        end
        total[j]=acc
    end
    nothing
end
# Experimental row-at-a-time traversal, retained only for measured comparison.
function normalize_strided!(U,E,mx,total,::Val{2})
    m,n=size(U)
    @inbounds for i=1:m
        hi=-Inf
        for j=1:n; hi=max(hi,U[i,j]); end
        acc=0.0
        for j=1:n; v=U[i,j]-hi;U[i,j]=v;acc+=exp(v);end
        mx[i]=hi;total[i]=acc
    end
    nothing
end
normalize_strided!(U,E,mx,total,d::Val{1})=normalize_columns!(U,E,mx,total,d)
function step!(st::State,p::PreparedProblem,w::Workspace,rowfun,colfun)
    @assert all(isfinite,st.logX) && all(isfinite,st.logY) && all(isfinite,st.Z)
    # Preserve (C+Z)/rho evaluation order, rather than reassociate using C/rho.
    @. w.U=st.logY-(p.C+st.Z)/p.rho
    @assert all(isfinite,w.U)
    rowfun(w.U,w.E,w.rmax,w.rsum,Val(2))
    @. w.rsum=log(w.rsum)
    @. st.logX=w.U-w.rsum+p.loga
    la=vec(p.loga);rm=vec(w.rmax);rs=vec(w.rsum)
    @. st.log_row_normalizer=la-rm-rs
    @. st.alpha=p.rho*st.log_row_normalizer
    # Compute a column-constant quotient once per column, or full Z if supplied.
    @. w.zrho=st.Z/p.rho
    @. w.U=st.logX+w.zrho
    @assert all(isfinite,w.U)
    colfun(w.U,w.E,w.cmax,w.csum,Val(1))
    @. w.csum=log(w.csum)
    @. st.logY=w.U-w.csum+p.logb
    lb=vec(p.logb);cm=vec(w.cmax);cs=vec(w.csum)
    @. st.log_column_normalizer=lb-cm-cs
    @. st.beta=p.rho*st.log_column_normalizer
    beta_row=reshape(st.beta,1,:)
    if p.s==1
        st.Z .= .-beta_row
    else
        @. st.Z=(1-p.s)*st.Z-p.s*beta_row
    end
    st.iteration+=1
    @assert all(isfinite,st.logX) && all(isfinite,st.logY) && all(isfinite,st.Z)
    @assert all(isfinite,st.alpha) && all(isfinite,st.beta)
    st
end
function measure!(st::State,p::PreparedProblem,w::Workspace)
    @assert st.iteration>0
    @. w.alpha=st.alpha+st.beta[end]
    @. w.beta=st.beta-st.beta[end]
    @assert w.beta[end]==0 && all(isfinite,w.alpha) && all(isfinite,w.beta)
    ar=reshape(w.alpha,:,1);br=reshape(w.beta,1,:)
    @. w.U=p.C-ar-br
    @. w.E=exp(st.logY)
    @assert all(isfinite,w.U) && all(isfinite,w.E)
    # U holds raw slack; E holds P=Y. Fixed buffers are reused after each norm.
    nP=norm(w.E);nS=norm(w.U)
    sum!(w.rsum,w.E);sum!(w.csum,w.E)
    m,n=size(p.C)
    @inbounds for i=1:m;w.residual[i]=w.rsum[i]-p.a[i];end
    @inbounds for j=1:n;w.residual[m+j]=w.csum[j]-p.b[j];end
    reduced=norm(view(w.residual,1:m+n-1))
    eta_p=reduced/w.primaldenom
    full_marginal_relative=norm(w.residual)/w.fulldenom
    lp_primal_relative=reduced/w.lpdenom
    @. w.T=ar+br+w.U-p.C
    eta_d=norm(w.T)/w.normCdenom
    @. w.T=w.E-max(w.E-w.U,0)
    eta_c=norm(w.T)/(1+nP+nS)
    primal_objective=dot(p.C,w.E)
    dual_objective=dot(p.a,w.alpha)+dot(view(p.b,1:n-1),view(w.beta,1:n-1))
    eta_g=abs(primal_objective-dual_objective)/(1+abs(primal_objective)+abs(dual_objective))
    eta_max=max(eta_p,eta_d,eta_c);eta_all=max(eta_max,eta_g)
    @. w.T=exp(st.logX)
    nX=norm(w.T)
    w.T .-= w.E
    split_relative=norm(w.T)/(1+nX+nP)
    materialized_zeros=count(iszero,w.E)
    @assert all(isfinite,(eta_p,eta_d,eta_c,eta_g,eta_all,split_relative))
    (;eta_p,eta_d,eta_c,eta_g,eta_max,eta_all,primal_objective,dual_objective,
      full_marginal_relative,split_relative,lp_primal_relative,materialized_zeros)
end
end
