# A dedicated input format for SqSN's normalized square-grid squared distance.
# Never interpret an arbitrary dense C as this structure without validation.
struct SquaredGridInput
 L::Int
 a::Vector{Float64};b::Vector{Float64}
 rows::Vector{Int};cols::Vector{Int}
end
struct GridCostMatrix <: AbstractMatrix{Float64}
 L::Int;scale::Int;rows::Vector{Int};cols::Vector{Int}
end
Base.size(C::GridCostMatrix)=(length(C.rows),length(C.cols))
Base.IndexStyle(::Type{GridCostMatrix})=IndexCartesian()
@inline function Base.getindex(C::GridCostMatrix,i::Int,j::Int)
 @boundscheck checkbounds(C,i,j)
 @inbounds x,y=divrem(C.rows[i]-1,C.L)
 @inbounds u,v=divrem(C.cols[j]-1,C.L)
 Float64((x-u)^2+(y-v)^2)/C.scale
end

# Exact integer moments: n,sx,sy,sxx,sxy,syy,sr2,srx,sry.
function grid_moments(ids,L)
 n=sx=sy=sxx=sxy=syy=sr2=srx=sry=Int128(0)
 for id in ids
  xi,yi=divrem(id-1,L);x=Int128(xi);y=Int128(yi);r=x*x+y*y
  n+=1;sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;syy+=y*y
  sr2+=r*r;srx+=r*x;sry+=r*y
 end
 (;n,sx,sy,sxx,sxy,syy,sr2,srx,sry)
end
function grid_squared_cost_sum(rows,cols,L)
 A=grid_moments(rows,L);B=grid_moments(cols,L)
 A.n*B.sr2+B.n*A.sr2+2*(A.sxx+A.syy)*(B.sxx+B.syy)+
 4*(A.sxx*B.sxx+2*A.sxy*B.sxy+A.syy*B.syy)-
 4*(A.srx*B.sx+A.sry*B.sy+A.sx*B.srx+A.sy*B.sry)
end
function structured_setup(input::SquaredGridInput,L)
 @assert L==input.L && 2<=L<=4096 # Int128 moments provably fit in this range.
 a=input.a;b=input.b;rows=input.rows;cols=input.cols
 @assert !isempty(a) && !isempty(b) && length(a)==length(rows) && length(b)==length(cols)
 @assert all(isfinite,a) && all(isfinite,b) && all(>(0),a) && all(>(0),b)
 @assert abs(sum(a)-1)<=1e-12 && abs(sum(b)-1)<=1e-12
 @assert all(i->1<=i<=L^2,rows) && all(i->1<=i<=L^2,cols)
 @assert length(unique(rows))==length(rows) && length(unique(cols))==length(cols)
 scale=fastscale(rows,cols,L);@assert scale>0
 # Own the support maps. Marginals retain the reference's read-only sharing.
 rr=copy(rows);cc=copy(cols);C=GridCostMatrix(L,scale,rr,cc)
 D=[Float64((i-j)^2)/scale for i=1:L,j=1:L]
 cost=SeparableCost(L,L,D,copy(D),rr,cc)
 p=(;C,a,b,rho=.1,s=1.5,loga=reshape(log.(a),:,1),logb=reshape(log.(b),1,:))
 v=grid_squared_cost_sum(rr,cc,L);@assert v>0
 cd=1+sqrt(Float64(v))/scale
 (p,State(p,cost),cd,1+norm(vcat(a,b[1:end-1])),ScanWork(L))
end
