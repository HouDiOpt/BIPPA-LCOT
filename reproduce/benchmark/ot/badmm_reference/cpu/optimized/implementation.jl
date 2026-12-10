
const ENTRY=normpath(joinpath(@__DIR__,"../guarded_structured/guarded.jl"))
text=read(ENTRY,String); include_string(Main,first(split(text,"\ncls=ARGS[1];")),ENTRY)
# Preserve reduction order and formulas. Only skip exp when Float64 rounds to 0.
checkfile=normpath(joinpath(@__DIR__,"../separable_kernel/code/FusedCheck.jl"))
checksrc=read(checkfile,String)
checksrc=replace(checksrc,"function fused_check("=>"function zero_check(")
@assert count("v=exp(k.la[i]+k.lb[j]-k.tau*p.C[i,j])",checksrc)==1
checksrc=replace(checksrc,"v=exp(k.la[i]+k.lb[j]-k.tau*p.C[i,j])"=>"exponent=k.la[i]+k.lb[j]-k.tau*p.C[i,j]; v=exponent < -746.0 ? 0.0 : exp(exponent)")
include_string(Main,checksrc,joinpath(@__DIR__,"generated_zero_check.jl"))
# The old exp() already returns zero below this conservative cutoff; no extra kernel truncation.
mutable struct ScanWork
 V::Matrix{Float64};T::Matrix{Float64};W::Matrix{Float64};D::Matrix{Float64}
 f::Vector{Float64};d::Vector{Float64};ids::Vector{Int};v::Vector{Int};z::Vector{Float64};bounds::Vector{Float64}
 tau::Float64;scale::Int
end
ScanWork(L)=ScanWork(fill(-Inf,L,L),fill(-Inf,L,L),zeros(L,L),zeros(L,L),zeros(L),zeros(L),zeros(Int,L),zeros(Int,L),zeros(L+1),zeros(2),NaN,0)
scantext=first(split(read(SCANFILE,String),"\nfunction validate_scan()"));scantext=last(split(scantext,"function scanapply("));scantext="function cached_scanapply(w,"*scantext
scantext=replace(scantext,"V=fill(-Inf,L,L);V[src]=arg;T=fill(-Inf,L,L);W=similar(T)"=>"V=w.V;T=w.T;W=w.W;fill!(V,-Inf);fill!(T,-Inf);V[src]=arg")
scantext=replace(scantext,"f=zeros(L);d=zeros(L);ids=zeros(Int,L);v=zeros(Int,L);z=zeros(L+1)"=>"f=w.f;d=w.d;ids=w.ids;v=w.v;z=w.z")
scantext=replace(scantext,"weight=tau/scale;D=[tau*((i-j)^2/scale) for i=1:L,j=1:L]"=>"weight=tau/scale;D=w.D; if w.tau!=tau || w.scale!=scale; for j=1:L,i=1:L;D[i,j]=tau*((i-j)^2/scale);end;w.tau=tau;w.scale=scale;end")
scantext=replace(scantext,"stagebounds=zeros(2)"=>"stagebounds=w.bounds;fill!(stagebounds,0.)")
include_string(Main,scantext,joinpath(@__DIR__,"generated_cached_scan.jl"))
stepsrc=read(ORIGINAL,String);stepsrc="function cached_step!(k,w)"*first(split(last(split(stepsrc,"function scan_step!(k)")),"\n# Keep the original"))
stepsrc=replace(stepsrc,"scanapply("=>"cached_scanapply(w,")
include_string(Main,stepsrc,joinpath(@__DIR__,"generated_cached_step.jl"))
# Exact integer maximum squared distance using per-x y-extrema, works with filtered supports.
function fastscale(rows,cols,L)
 alo=fill(L,L);ahi=fill(-1,L);blo=fill(L,L);bhi=fill(-1,L)
 for p in rows;x,y=divrem(p-1,L);alo[x+1]=min(alo[x+1],y);ahi[x+1]=max(ahi[x+1],y);end
 for p in cols;x,y=divrem(p-1,L);blo[x+1]=min(blo[x+1],y);bhi[x+1]=max(bhi[x+1],y);end
 scale=0
 for x=1:L,y=1:L
  if ahi[x]>=0 && bhi[y]>=0
   scale=max(scale,(x-y)^2+max((alo[x]-bhi[y])^2,(ahi[x]-blo[y])^2))
  end
 end
 scale
end
function fastsetup(problem,L)
 C=problem.C;a=problem.a;b=problem.b
 @assert size(C)==(length(a),length(b)) && !isempty(C)
 @assert all(isfinite,C) && all(isfinite,a) && all(isfinite,b)
 @assert all(a.>0) && all(b.>0) && abs(sum(a)-1)<=1e-12 && abs(sum(b)-1)<=1e-12
 # Read-only sharing during this solve; structural validation remains in original constructor.
 p=PreparedProblem(C,a,b,.1,1.5,reshape(log.(a),:,1),reshape(log.(b),1,:))
 scale=fastscale(problem.rows,problem.columns,L);@assert scale>0
 D=[Float64((i-j)^2)/scale for i=1:L,j=1:L]
 cost=SeparableCost(C,L,L,D,D,problem.rows,problem.columns)
 (p,State(p,cost),1+norm(C),1+norm(vcat(a,b[1:end-1])),ScanWork(L))
end
function oldsetup(problem,L)
 p=PreparedProblem(problem.C,problem.a,problem.b,.1,1.5)
 (p,State(p,squared_grid_cost(problem,L)),1+norm(p.C),1+norm(vcat(p.a,p.b[1:end-1])))
end
function equalstate(a,b)
 for f in (:la,:lb,:ell,:alpha,:beta,:tau,:rho,:s)
  @assert isequal(getproperty(a,f),getproperty(b,f)) string("state mismatch ",f)
 end
end
function equalcheck(a,b)
 for f in propertynames(a);@assert isequal(getproperty(a,f),getproperty(b,f)) string("check mismatch ",f);end
end
function adapt!(k,d)
 rho=k.rho;opt=max(d.eta_c,d.eta_g);newrho=rho
 if d.eta_p>5opt;newrho=min(.3,1.2rho);elseif d.eta_p<opt/5;newrho=max(.003,rho/1.2);end
 if newrho!=rho;SeparableKernel.change_rho!(k,newrho);end
end
