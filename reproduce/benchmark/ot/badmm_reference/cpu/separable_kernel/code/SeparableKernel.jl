module SeparableKernel
using LinearAlgebra
export SeparableCost, State, step!, materialize!, change_rho!, squared_grid_cost
struct SeparableCost
 nx::Int; ny::Int
 Dx::Matrix{Float64}; Dy::Matrix{Float64}
 rows::Vector{Int}; cols::Vector{Int}
end
function SeparableCost(C,nx,ny,Dx,Dy,rows,cols)
 @assert size(Dx)==(nx,nx) && size(Dy)==(ny,ny)
 @assert size(C)==(length(rows),length(cols))
 @assert all(isfinite,Dx) && all(isfinite,Dy) && all(isfinite,C)
 @assert all(i->1<=i<=nx*ny,rows) && all(i->1<=i<=nx*ny,cols)
 @assert length(unique(rows))==length(rows) && length(unique(cols))==length(cols)
 err=0.;scale=max(1.,maximum(abs,C))
 for j in eachindex(cols),i in eachindex(rows)
  xi,yi=divrem(rows[i]-1,ny);xj,yj=divrem(cols[j]-1,ny)
  err=max(err,abs(C[i,j]-Dx[xi+1,xj+1]-Dy[yi+1,yj+1]))
 end
 @assert err<=32eps(Float64)*scale "Cost is not the declared separable cost; no approximation or automatic fallback"
 SeparableCost(nx,ny,Matrix{Float64}(Dx),Matrix{Float64}(Dy),collect(rows),collect(cols))
end
function squared_grid_cost(problem,L)
 rows=problem.rows;cols=problem.columns;scale=0
 for j in cols,i in rows
  xi,yi=divrem(i-1,L);xj,yj=divrem(j-1,L)
  scale=max(scale,(xi-xj)^2+(yi-yj)^2)
 end
 @assert scale>0
 D=[Float64((i-j)^2)/scale for i=1:L,j=1:L]
 SeparableCost(problem.C,L,L,D,D,rows,cols)
end
mutable struct State
 cost::SeparableCost
 la::Vector{Float64};lb::Vector{Float64};ell::Vector{Float64}
 loga::Vector{Float64};logb::Vector{Float64}
 alpha::Vector{Float64};beta::Vector{Float64}
 arg::Vector{Float64};rowout::Vector{Float64};colout::Vector{Float64}
 V::Matrix{Float64};T::Matrix{Float64};W::Matrix{Float64}
 tau::Float64;rho::Float64;s::Float64
end
function State(p,cost)
 @assert all(>(0),p.a) && all(>(0),p.b)
 m,n=length(p.a),length(p.b);shape=(cost.ny,cost.nx)
 State(cost,log.(p.a),log.(p.b),zeros(n),log.(p.a),log.(p.b),zeros(m),zeros(n),zeros(n),zeros(m),zeros(n),fill(-Inf,shape),zeros(shape),zeros(shape),0.,p.rho,p.s)
end
# Exactly two coordinate reductions. -Inf denotes an absent support coordinate,
# not a clipped positive iterate or a numerical fallback.
function logapply!(out,k,input,trans)
 c=k.cost;nx,ny=c.nx,c.ny;V,T,W=k.V,k.T,k.W
 fill!(V,-Inf)
 inds=trans ? c.rows : c.cols;dest=trans ? c.cols : c.rows
 @inbounds for j in eachindex(inds);V[inds[j]]=input[j];end
 @inbounds for x=1:nx,y=1:ny
  mx=-Inf
  for q=1:ny
   d=trans ? c.Dy[q,y] : c.Dy[y,q]
   mx=max(mx,V[q,x]-k.tau*d)
  end
  if mx == -Inf
   T[y,x]=-Inf
  else
   acc=0.
   for q=1:ny
    d=trans ? c.Dy[q,y] : c.Dy[y,q]
    acc+=exp(V[q,x]-k.tau*d-mx)
   end
   T[y,x]=mx+log(acc)
  end
 end
 @inbounds for x=1:nx,y=1:ny
  mx=-Inf
  for q=1:nx
   d=trans ? c.Dx[q,x] : c.Dx[x,q]
   mx=max(mx,T[y,q]-k.tau*d)
  end
  if mx == -Inf
   W[y,x]=-Inf
  else
   acc=0.
   for q=1:nx
    d=trans ? c.Dx[q,x] : c.Dx[x,q]
    acc+=exp(T[y,q]-k.tau*d-mx)
   end
   W[y,x]=mx+log(acc)
  end
 end
 @inbounds for j in eachindex(dest);out[j]=W[dest[j]];end
 @assert all(isfinite,out) "Nonfinite separable log reduction"
 nothing
end
function step!(k)
 k.tau+=1/k.rho
 @. k.arg=k.lb+k.ell
 logapply!(k.rowout,k,k.arg,false)
 @inbounds for i in eachindex(k.la)
  new=k.loga[i]-k.rowout[i]
  k.alpha[i]=k.rho*(new-k.la[i]);k.la[i]=new
 end
 logapply!(k.colout,k,k.la,true)
 @inbounds for j in eachindex(k.lb)
  new=k.logb[j]-k.colout[j];lv=new-k.lb[j]
  k.beta[j]=k.rho*lv;k.lb[j]=new
  k.ell[j]=(1-k.s)*k.ell[j]+k.s*lv
 end
 k.ell .-=maximum(k.ell)
 @assert all(isfinite,k.la) && all(isfinite,k.lb) && all(isfinite,k.ell)
 nothing
end
function change_rho!(k,rho)
 @assert .003<=rho<=.3
 k.ell .*=k.rho/rho;k.rho=rho
 nothing
end
function materialize!(P,k,C)
 @inbounds for j in axes(P,2),i in axes(P,1)
  P[i,j]=exp(k.la[i]+k.lb[j]-k.tau*C[i,j])
 end
 @assert all(isfinite,P)
 P
end
end
