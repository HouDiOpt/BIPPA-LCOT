"""Bounded side-row adapters, preserving the original KKT and CG rules.

Only the calling process is extended. No shared source files are modified.
The explicit-index evaluator remains the independent tiny-model oracle.
"""
import setup35
import copy, time, types
import numpy as np
from scipy import sparse
from lcot_bench.model import Instance, Cost, Rows, dense
from lcot_bench.lit_batch1 import p3, p4
import lcot_bench.evaluate as em
from lcot_bench.evaluate import evaluate as frozen_evaluate

original_validate = Instance.validate
explicit_evaluate = frozen_evaluate

def validate(pb):
    if not (pb.cap_product and pb.rows):
        return original_validate(pb)
    if len(pb.cap_u) or any(r.sense not in ('eq','le') for r in pb.rows):
        raise ValueError('Evaluation requires product bounds and eq/le rows')
    # Validate both portions using the unchanged schema on shallow copies.
    plain = copy.copy(pb); plain.cap_product = 0.; original_validate(plain)
    bounded = copy.copy(pb); bounded.rows = []; original_validate(bounded)
    return pb

def explicit(pb):
    out=copy.deepcopy(pb);m,n=pb.shape
    out.cap_i=np.repeat(np.arange(m),n);out.cap_j=np.tile(np.arange(n),m)
    out.cap_u=(pb.cap_product*pb.a[:,None]*pb.b).ravel();out.cap_product=0.
    return out.validate()

def s6(n):
    pb=p3(n,1,False);pb.cap_product=2.
    pb.manifest.update(family='S6',combination='S4 exact rowwise balance plus S1 product capacity',
                       witness='a*b.T; strict bounds, relative interior of the equality affine space')
    return pb.validate()

def s5_base(n):
    pb=p4(n,n,1);A=Cost('l1',dict(pb.cost.data))
    A.scale=max(float(A.block(s,min(s+128,n)).max()) for s in range(0,n,128))
    return pb,A

def s5(n,ends):
    pb,A=s5_base(n);lo,hi=ends['c_min'],ends['c_max']
    if not hi>lo:raise ValueError('No certified positive Pareto interval')
    pb.rows=[Rows('cost',{'cost':vars(A)},np.array([(lo+hi)/2]),'le',name='normalized L1 budget')]
    pb.manifest.update(family='S5',combination='S1 capacity plus S3 lexicographic budget rule',
                       endpoints=ends,c1=(lo+hi)/2)
    return pb.validate()

def evaluate_blocks(pb,get_block,alpha,beta,w,reference=None,tol=1e-9):
    """Full original-model streamed evaluation, including side and bound duals."""
    pb.validate();m,n=pb.shape;alpha=np.asarray(alpha);beta=np.asarray(beta)
    assert alpha.shape==(m,) and beta.shape==(n,) and len(w)==len(pb.rows)
    for r,v in zip(pb.rows,w):assert np.shape(v)==r.rhs.shape and np.isfinite(v).all()
    assert np.isfinite(alpha).all() and np.isfinite(beta).all()
    row=np.zeros(m);col=np.zeros(n);side=[np.zeros_like(r.rhs) for r in pb.rows]
    sums=dict(pobj=0.,uz=0.,c2=0.,p2=0.,u2=0.,neg2=0.,sneg2=0.,sign2=0.,cap2=0.,comp2=0.)
    mini=np.inf;compmax=0.;sat=pos=relative=0
    for s in range(0,m,128):
        e=min(s+128,m);P,Z=get_block(s,e);P=dense(P);Z=dense(Z)
        assert P.shape==(e-s,n) and Z.shape==P.shape and np.isfinite(P).all() and np.isfinite(Z).all()
        C=pb.cost.block(s,e);U=pb.cap_product*pb.a[s:e,None]*pb.b
        raw=C+alpha[s:e,None]+beta
        for j,(r,v) in enumerate(zip(pb.rows,w)):
            raw+=r.adjoint_block(v,s,e,n)
            if r.kind=='rowwise':side[j][s:e]=(P@r.data['V']-P.sum(1)[:,None]*r.data['X'][s:e]).ravel()
            elif r.kind=='cost':side[j]+=np.sum(P*Cost(**r.data['cost']).block(s,e))
            elif r.kind=='dense':side[j]+=np.einsum('kij,ij->k',r.data['M'][:,s:e],P)
            else:raise ValueError(r.kind)
        S=raw+Z;res=P-U;row[s:e]=P.sum(1);col+=P.sum(0)
        vals=dict(pobj=np.sum(C*P),uz=np.sum(U*Z),c2=np.sum(C*C),p2=np.sum(P*P),u2=np.sum(U*U),
                  neg2=np.sum(np.minimum(P,0)**2),sneg2=np.sum(np.minimum(S,0)**2),
                  sign2=np.sum(np.minimum(Z,0)**2),cap2=np.sum(np.maximum(res,0)**2),
                  comp2=np.sum((P*S)**2)+np.sum((Z*res)**2))
        for key,v in vals.items():sums[key]+=float(v)
        mini=min(mini,float(S.min()));compmax=max(compmax,float(np.abs(P*S).max()),float(np.abs(Z*res).max()))
        sat+=int(np.count_nonzero(np.abs(res)<=tol));pos+=int(np.count_nonzero(Z>tol))
        relative+=int(np.count_nonzero(np.abs(P/U-1)<=1e-7))
    rm=np.r_[row-pb.a,col-pb.b];emarg=np.linalg.norm(rm)/(1+np.linalg.norm(np.r_[pb.a,pb.b]))
    side2=rhs2=sideinf=0.;dobj=float(-pb.a@alpha-pb.b@beta-sums['uz']);eq=act=positive=0
    for r,v,value in zip(pb.rows,w,side):
        res=value-r.rhs;vio=np.maximum(res,0) if r.sense=='le' else res
        side2+=np.sum(vio*vio);rhs2+=np.sum(r.rhs*r.rhs);sideinf=max(sideinf,float(np.max(np.abs(vio))))
        dobj-=float(r.rhs@v)
        if r.sense=='le':
            sums['sign2']+=float(np.sum(np.minimum(v,0)**2));sums['comp2']+=float(np.sum((v*res)**2))
            compmax=max(compmax,float(np.max(np.abs(v*res))));act+=int(np.sum(np.abs(res)<=tol));positive+=int(np.sum(v>tol))
        else:eq+=len(r.rhs)
    es=np.sqrt(side2)/(1+np.sqrt(rhs2));ec=np.sqrt(sums['cap2'])/(1+np.sqrt(sums['u2']))
    ep=max(emarg,es,ec,np.sqrt(sums['neg2'])/(1+np.sqrt(sums['p2'])))
    ed=max(np.sqrt(sums['sneg2']),np.sqrt(sums['sign2']))/(1+np.sqrt(sums['c2']))
    po=sums['pobj'];eg=abs(po-dobj)/(1+abs(po)+abs(dobj))
    return dict(pobj=po,dobj=dobj,eta_p=float(ep),eta_d=float(ed),eta_g=eg,eta_max=float(max(ep,ed,eg)),
        eta_marg=float(emarg),eta_side=float(es),eta_cap=float(ec),min_full_reduced_cost=mini,
        dual_sign_violation=float(np.sqrt(sums['sign2'])),complementarity_l2=float(np.sqrt(sums['comp2'])),complementarity_max=compmax,
        primal_marginal_violation_linf=float(np.max(np.abs(rm))),primal_side_violation_linf=sideinf,
        relative_objective_error=None if reference is None else abs(po-reference)/max(abs(reference),1e-12),
        scale_aware_saturated_bounds=relative,saturated_bounds=sat,positive_bound_multipliers=pos,
        bindingness=dict(imposed_side_rows=sum(len(r.rhs) for r in pb.rows),equality_rows=eq,
            saturated_inequalities=act,positive_inequality_multipliers=positive,imposed_bounds=m*n,
            saturated_bounds=sat,positive_bound_multipliers=pos),
        evaluator='Streamed original-model evaluation with product bounds and side rows')

def evaluate(pb,p,alpha,beta,w,z=None,lambdas=None,reference=None,block_size=128,tol=1e-9):
    if not pb.cap_product:return explicit_evaluate(pb,p,alpha,beta,w,z,lambdas,reference,block_size,tol)
    return evaluate_blocks(pb,lambda s,e:(p[s:e],z[s:e]),alpha,beta,w,reference,tol)

Instance.validate=validate
em.evaluate=evaluate
frozen_evaluate=evaluate

def install_lp():
    import stage2.lp as lp
    orig_assemble,orig_decode=lp.assemble,lp.decode
    def assemble(pb,*args,**kwargs):
        if pb.cap_product and pb.rows:
            kwargs['density']=False;d=orig_assemble(pb,*args,**kwargs);m,n=pb.shape;N=m*n
            weights=(pb.a[:,None]*pb.b).ravel();scale=N*weights
            row_scale=np.r_[N*pb.a,N*pb.b,np.ones(sum(len(r.rhs) for r in pb.rows))]
            A=d['A'].multiply(scale[None,:]).tocsr()
            A=sparse.diags(1/row_scale)@A
            rhs=d['rhs']/row_scale
            keep=np.arange(A.shape[0])!=m+n-1
            d.update(A=A[keep].tocsr(),rhs=rhs[keep],eq=d['eq'][keep],
                tags=[tag for tag,take in zip(d['tags'],keep) if take],
                c=d['c']*scale,ub=np.full(N,pb.cap_product),density_weights=weights,
                row_dual_scale=row_scale[keep])
            return d
        return orig_assemble(pb,*args,**kwargs)
    def decode(pb,d,x,pi,rc):
        c=orig_decode(pb,d,x,pi,rc)
        if pb.cap_product and pb.rows:
            for s in range(0,len(pb.a),128):
                e=min(s+128,len(pb.a));raw=pb.cost.block(s,e)+c['alpha'][s:e,None]+c['beta']
                for row,w in zip(pb.rows,c['w']):raw+=row.adjoint_block(w,s,e,len(pb.b))
                c['z'][s:e]=np.maximum(-raw,0)
        return c
    lp.assemble,lp.decode=assemble,decode

