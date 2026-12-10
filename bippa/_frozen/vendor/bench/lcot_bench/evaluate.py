"""Original-model KKT checks, canonical Lagrangian +alpha,+beta,+w,+z."""
import numpy as np
from scipy import sparse
from .model import dense


def evaluate(pb, p, alpha, beta, w, z=None, lambdas=None, reference=None, block_size=128, tol=1e-9):
    if pb.cap_product:
        from capacity_evaluation.capacity import evaluate_product
        return evaluate_product(pb,p,alpha,beta,w,z,lambdas,reference,block_size,tol)
    pb.validate(); m,n=pb.shape
    if sparse.issparse(p):p=p.tocsr()
    alpha=np.asarray(alpha); beta=np.asarray(beta)
    z=np.zeros(len(pb.cap_u)) if z is None else np.asarray(z)
    lambdas=np.zeros(len(pb.rows)) if lambdas is None else np.asarray(lambdas)
    if p.shape!=(m,n) or alpha.shape!=(m,) or beta.shape!=(n,) or z.shape!=pb.cap_u.shape or len(w)!=len(pb.rows) or lambdas.shape!=(len(pb.rows),):
        raise ValueError('Certificate dimensions differ')
    inputs=[alpha,beta,z,lambdas]+[np.asarray(v) for v in w]
    if not all(np.isfinite(v).all() for v in inputs): raise ValueError('Nonfinite certificate')
    rm=np.r_[np.asarray(p.sum(1)).ravel()-pb.a,np.asarray(p.sum(0)).ravel()-pb.b]
    marg_dual=np.r_[alpha,beta]
    violation=np.maximum(rm,0) if pb.marginal_sense=='le' else rm
    eta_marg=np.linalg.norm(violation)/(1+np.linalg.norm(np.r_[pb.a,pb.b]))
    sign2=np.linalg.norm(np.minimum(z,0))**2
    comp=[]
    if pb.marginal_sense=='le':
        sign2+=np.linalg.norm(np.minimum(marg_dual,0))**2; comp.extend(marg_dual*rm)
    dobj=-pb.a@alpha-pb.b@beta-pb.cap_u@z
    side2=rhs2=0.; saturated=positive=equalities=imposed=0
    raw_side=[]; relaxed=[]
    for k,(r,v) in enumerate(zip(pb.rows,w)):
        v=np.asarray(v)
        if v.shape!=r.rhs.shape: raise ValueError('Side dual dimension differs')
        residual=r.apply(p)-r.rhs; dobj-=r.rhs@v
        imposed+=len(r.rhs)
        if r.sense=='l1':
            total=float(np.abs(residual).sum()); lam=lambdas[k]
            err=max(total-r.epsilon,0); dobj-=r.epsilon*lam
            sign2+=max(np.max(np.abs(v),initial=0)-lam,0)**2+min(lam,0)**2
            comp.extend([lam*(r.epsilon-total),lam*total-v@residual])
            saturated+=int(abs(total-r.epsilon)<=tol);positive+=int(lam>tol)
            relaxed.append({'actual_l1':total,'allowed_l1':r.epsilon})
            rhs2+=r.epsilon**2
        else:
            err=np.maximum(residual,0) if r.sense=='le' else residual
            rhs2+=np.linalg.norm(r.rhs)**2
            if r.sense=='le':
                sign2+=np.linalg.norm(np.minimum(v,0))**2; comp.extend(v*residual)
                saturated+=int(np.sum(np.abs(residual)<=tol));positive+=int(np.sum(v>tol))
            else: equalities+=len(r.rhs)
        raw_side.extend(np.atleast_1d(err)); side2+=np.linalg.norm(err)**2
    cap_values=np.asarray(p[pb.cap_i,pb.cap_j]).ravel() if len(z) else np.array([])
    cap_res=cap_values-pb.cap_u
    eta_cap=np.linalg.norm(np.maximum(cap_res,0))/(1+np.linalg.norm(pb.cap_u))
    comp.extend(z*cap_res)
    pobj=c2=p2=neg2=sneg2=ps2=0.; min_s=float('inf'); max_station_comp=0.
    for start in range(0,m,block_size):
        stop=min(m,start+block_size); q=dense(p[start:stop]); c=pb.cost.block(start,stop)
        if q.shape!=c.shape or not np.isfinite(q).all() or not np.isfinite(c).all(): raise ValueError('Invalid primal or cost')
        s=c+alpha[start:stop,None]+beta[None,:]
        for r,v in zip(pb.rows,w): s+=r.adjoint_block(v,start,stop,n)
        pick=(pb.cap_i>=start)&(pb.cap_i<stop)
        s[pb.cap_i[pick]-start,pb.cap_j[pick]]+=z[pick]
        pobj+=np.sum(c*q);c2+=np.sum(c*c);p2+=np.sum(q*q);neg2+=np.sum(np.minimum(q,0)**2)
        sneg2+=np.sum(np.minimum(s,0)**2);min_s=min(min_s,float(s.min()))
        ps2+=np.sum((q*s)**2);max_station_comp=max(max_station_comp,float(np.max(np.abs(q*s))))
    eta_side=np.sqrt(side2)/(1+np.sqrt(rhs2))
    eta_p=max(eta_marg,eta_side,eta_cap,np.sqrt(neg2)/(1+np.sqrt(p2)))
    eta_d=max(np.sqrt(sneg2),np.sqrt(sign2))/(1+np.sqrt(c2))
    eta_g=abs(pobj-dobj)/(1+abs(pobj)+abs(dobj))
    binding={'imposed_marginal_rows':m+n,'marginal_sense':pb.marginal_sense,
             'saturated_marginal_inequalities':int(np.sum(np.abs(rm)<=tol)) if pb.marginal_sense=='le' else 0,
             'positive_marginal_inequality_multipliers':int(np.sum(marg_dual>tol)) if pb.marginal_sense=='le' else 0,
             'imposed_side_rows':imposed,'equality_rows':equalities,'saturated_inequalities':saturated,
             'positive_inequality_multipliers':positive,'imposed_bounds':len(z),
             'saturated_bounds':int(np.sum(np.abs(cap_res)<=tol)), 'positive_bound_multipliers':int(np.sum(z>tol)),
             'additional_rank':None,'rank_status':'not computed outside tiny diagnostic'}
    if m*n<=400 and all(r.sense!='l1' for r in pb.rows):
        base=np.vstack([np.repeat(np.eye(m),n,axis=1),np.tile(np.eye(n),(1,m))])
        extra=[r.explicit(m,n) for r in pb.rows]
        if len(z): extra.append(np.eye(m*n)[pb.cap_i*n+pb.cap_j])
        binding['additional_rank']=int(np.linalg.matrix_rank(np.vstack([base]+extra))-np.linalg.matrix_rank(base))
        binding['rank_status']='numerical rank modulo all marginal rows; inequalities included as linear rows'
    err=None if reference is None else abs(pobj-reference)
    return dict(pobj=float(pobj),dobj=float(dobj),cost_divisor=pb.cost.scale,
                original_cost_pobj=float(pobj*pb.cost.scale),original_cost_dobj=float(dobj*pb.cost.scale),
                elastic_slacks='not present in schema; adapters must eliminate or separately report them',eta_p=float(eta_p),eta_d=float(eta_d),eta_g=float(eta_g),
                eta_max=float(max(eta_p,eta_d,eta_g)),eta_marg=float(eta_marg),eta_side=float(eta_side),eta_cap=float(eta_cap),
                min_full_reduced_cost=min_s,dual_sign_violation=float(np.sqrt(sign2)),
                complementarity_l2=float(np.sqrt(ps2+np.sum(np.asarray(comp)**2))),
                complementarity_max=float(max([max_station_comp]+list(np.abs(comp)))),
                primal_marginal_violation_linf=float(np.max(np.abs(violation))),
                primal_side_violation_linf=float(np.max(np.abs(raw_side),initial=0)),
                absolute_objective_error=err,relative_objective_error=None if err is None else err/max(abs(reference),1e-12),
                objective_error_denominator=None if err is None else max(abs(reference),1e-12),
                bindingness=binding,relaxed_constraints=relaxed,
                stationarity_convention='S=C+alpha+beta+M*w+z; lower-bound dual is S; check S>=0 and P*S=0')
