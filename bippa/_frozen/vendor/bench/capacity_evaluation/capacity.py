"""Blockwise equivalent of the common KKT evaluator for U=k*a*b.T only."""
import numpy as np
from lcot_bench.model import dense

def evaluate_product(pb,p,alpha,beta,w,z,lambdas,reference,block_size,tol):
    pb.validate();m,n=pb.shape
    alpha=np.asarray(alpha);beta=np.asarray(beta);z=np.asarray(z)
    if p.shape!=(m,n) or alpha.shape!=(m,) or beta.shape!=(n,) or z.shape!=(m,n) or len(w):
        raise ValueError('Product-bound certificate dimensions')
    if not np.isfinite(alpha).all() or not np.isfinite(beta).all():raise ValueError('Nonfinite dual')
    rm=np.r_[np.asarray(p.sum(1)).ravel()-pb.a,np.asarray(p.sum(0)).ravel()-pb.b]
    eta_marg=np.linalg.norm(rm)/(1+np.linalg.norm(np.r_[pb.a,pb.b]))
    pobj=uz=c2=p2=u2=neg2=sneg2=zneg2=cap2=comp2=0.;mini=float('inf');compmax=0.;sat=pos=0
    for start in range(0,m,block_size):
        stop=min(m,start+block_size);q=dense(p[start:stop]);c=pb.cost.block(start,stop)
        u=pb.cap_product*pb.a[start:stop,None]*pb.b;zz=z[start:stop]
        if not np.isfinite(q).all() or not np.isfinite(zz).all():raise ValueError('Nonfinite certificate')
        s=c+alpha[start:stop,None]+beta+zz;res=q-u
        pobj+=np.sum(c*q);uz+=np.sum(u*zz);c2+=np.sum(c*c);p2+=np.sum(q*q);u2+=np.sum(u*u)
        neg2+=np.sum(np.minimum(q,0)**2);sneg2+=np.sum(np.minimum(s,0)**2);zneg2+=np.sum(np.minimum(zz,0)**2)
        cap2+=np.sum(np.maximum(res,0)**2);comp2+=np.sum((q*s)**2)+np.sum((zz*res)**2)
        mini=min(mini,float(s.min()));compmax=max(compmax,float(np.abs(q*s).max()),float(np.abs(zz*res).max()))
        sat+=int(np.count_nonzero(np.abs(res)<=tol));pos+=int(np.count_nonzero(zz>tol))
    dobj=float(-pb.a@alpha-pb.b@beta-uz)
    ep=max(eta_marg,np.sqrt(cap2)/(1+np.sqrt(u2)),np.sqrt(neg2)/(1+np.sqrt(p2)))
    ed=max(np.sqrt(sneg2),np.sqrt(zneg2))/(1+np.sqrt(c2));eg=abs(pobj-dobj)/(1+abs(pobj)+abs(dobj))
    return dict(pobj=float(pobj),dobj=dobj,eta_p=float(ep),eta_d=float(ed),eta_g=float(eg),eta_max=float(max(ep,ed,eg)),
        eta_marg=float(eta_marg),eta_cap=float(np.sqrt(cap2)/(1+np.sqrt(u2))),eta_side=0.,min_full_reduced_cost=mini,
        dual_sign_violation=float(np.sqrt(zneg2)),complementarity_l2=float(np.sqrt(comp2)),complementarity_max=compmax,
        primal_marginal_violation_linf=float(np.max(np.abs(rm))),primal_side_violation_linf=0.,
        relative_objective_error=None if reference is None else float(abs(pobj-reference)/max(abs(reference),1e-12)),
        bindingness=dict(imposed_marginal_rows=m+n,imposed_side_rows=0,equality_rows=0,saturated_inequalities=0,
            positive_inequality_multipliers=0,imposed_bounds=m*n,saturated_bounds=sat,positive_bound_multipliers=pos),
        bound_activity_tolerance=tol,relaxed_constraints=[],elastic_slacks='none',
        evaluator='blockwise common KKT equivalent; tiny explicit-bound cross-check required',
        stationarity_convention='S=C+alpha+beta+Z; Z>=0; P*S=0; (U-P)*Z=0')
