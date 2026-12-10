module FastKernel
using LinearAlgebra
export Kernel, advance!, measure!, setrho!, restart!
mutable struct Kernel
 P::Matrix{Float64}; K::Matrix{Float64}; Q::Matrix{Float64}; T::Matrix{Float64}
 u::Vector{Float64}; v::Vector{Float64}; t::Vector{Float64}; lt::Vector{Float64}
 r::Vector{Float64}; c::Vector{Float64}; alpha::Vector{Float64}; beta::Vector{Float64}
 rho::Float64; s::Float64; pden::Float64; cden::Float64
end
function Kernel(p)
 K=exp.(-p.C./p.rho);@assert minimum(K)>0 && all(isfinite,K)
 m,n=size(K)
 Kernel(p.a*p.b',K,similar(K),similar(K),ones(m),ones(n),ones(n),zeros(n),zeros(m),zeros(n),zeros(m),zeros(n),p.rho,p.s,1+norm(vcat(p.a,p.b[1:end-1])),1+norm(p.C))
end
function advance!(k,p)
 @. k.Q=k.K*k.P
 mul!(k.r,k.Q,k.t);@assert all(isfinite,k.r) && minimum(k.r)>0 "Invalid row denominator"
 @. k.u=p.a/k.r
 mul!(k.c,transpose(k.Q),k.u);@assert all(isfinite,k.c) && minimum(k.c)>0 "Invalid column denominator"
 @. k.v=p.b/k.c
 @assert all(isfinite,k.u) && all(isfinite,k.v) && min(minimum(k.u),minimum(k.v))>0
 u=reshape(k.u,:,1);v=reshape(k.v,1,:)
 @. k.P=(u*k.Q)*v
 @. k.alpha=k.rho*log(k.u)
 @. k.beta=k.rho*log(k.v)
 if k.s==1
  @. k.lt=log(k.v)
 else
  @. k.lt=(1-k.s)*k.lt+k.s*log(k.v)
 end
 k.lt .-= maximum(k.lt)
 @. k.t=exp(k.lt)
 @assert minimum(k.t)>0 && all(isfinite,k.t) "Scaling-vector dynamic range exceeded"
 nothing
end
function setrho!(k,p,rho)
 @assert .003<=rho<=.3
 k.lt .*=k.rho/rho # preserves unscaled split multiplier, modulo its scalar gauge
 @. k.t=exp(k.lt)
 @. k.K=exp(-p.C/rho)
 @assert minimum(k.t)>0 && minimum(k.K)>0
 k.rho=rho
end
function measure!(k,p)
 shift=k.beta[end];k.alpha .+=shift;k.beta .-=shift
 a=reshape(k.alpha,:,1);b=reshape(k.beta,1,:)
 @. k.Q=p.C-a-b
 nP=norm(k.P);nS=norm(k.Q)
 mul!(k.r,k.P,ones(length(p.b)));k.r .-=p.a
 mul!(k.c,transpose(k.P),ones(length(p.a)));k.c .-=p.b
 ep=sqrt(sum(abs2,k.r)+sum(abs2,view(k.c,1:length(k.c)-1)))/k.pden
 @. k.T=a+b+k.Q-p.C
 ed=norm(k.T)/k.cden
 @. k.T=k.P-max(k.P-k.Q,0.)
 ec=norm(k.T)/(1+nP+nS)
 pobj=dot(p.C,k.P);dobj=dot(p.a,k.alpha)+dot(p.b,k.beta)
 eg=abs(pobj-dobj)/(1+abs(pobj)+abs(dobj))
 eta=max(ep,ed,ec,eg)
 @assert isfinite(eta) && all(isfinite,k.P) && minimum(k.P)>=0
 (;eta_p=ep,eta_d=ed,eta_c=ec,eta_g=eg,eta_all=eta,primal_objective=pobj,dual_objective=dobj,zeros=count(iszero,k.P))
end
function restart!(k,p,anchor,candidate,current)
 @. candidate.P=(k.P+anchor.P)/2
 @. candidate.alpha=(k.alpha+anchor.alpha)/2
 @. candidate.beta=(k.beta+anchor.beta)/2
 # Average unscaled Z, then map back to the current rho.
 @. candidate.lt=(k.rho*k.lt+anchor.rho*anchor.lt)/(2*k.rho)
 candidate.lt .-=maximum(candidate.lt)
 @. candidate.t=exp(candidate.lt)
 d=measure!(candidate,p)
 if d.eta_all<current
  for f in (:P,:alpha,:beta,:lt,:t);copyto!(getfield(k,f),getfield(candidate,f));end
  return true
 end
 false
end
end
