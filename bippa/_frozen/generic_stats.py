"""Charged blockwise FP64 residuals for multiple scalar side operators."""
import numpy as np


def observe(en,reference=None):
    k=en.k;xp=k.xp;scale=en.objective_scale
    assert getattr(k,'generic_side34',False) and k.finite
    if hasattr(k,'root_failed'):assert int(k.root_failed[0])==0
    if not hasattr(en,'_cost_norm23'):en._cost_norm23=float(xp.linalg.norm(k.C))*scale
    row=xp.empty(k.m);col=xp.zeros(k.n);side=[xp.zeros_like(r.rhs) for r in k.rows]
    sums=xp.zeros(10);minimum=xp.asarray(xp.inf);compmax=xp.asarray(0.)
    for s in range(0,k.m,k.block):
        rs=slice(s,min(s+k.block,k.m));cs=slice(None)
        P=k.recover(k.qblock(en.q,rs,cs),rs,cs);C=scale*k.C[rs]
        raw=C+scale*en.a[rs,None]+scale*en.b
        for j,w in enumerate(en.w):
            M=k.side_block(j,rs,cs);raw+=scale*w[0]*M;side[j]+=xp.sum(P*M)
        U=k.capacity*k.a[rs,None]*k.b;Z=xp.maximum(-raw,0);S=raw+Z
        ps=P*S;uz=(P-U)*Z;row[rs]=P.sum(1);col+=P.sum(0)
        sums+=xp.stack([xp.sum(P*C),xp.sum(U*Z),xp.sum(P*P),xp.sum(U*U),xp.sum(xp.minimum(P,0)**2),
                        xp.sum(xp.maximum(P-U,0)**2),xp.sum(xp.minimum(S,0)**2),xp.sum(ps*ps+uz*uz),xp.asarray(0.),xp.asarray(0.)])
        minimum=xp.minimum(minimum,S.min());compmax=xp.maximum(compmax,xp.maximum(xp.abs(ps).max(),xp.abs(uz).max()))
    rm=xp.concatenate((row-k.a,col-k.b));rhs=xp.concatenate((k.a,k.b))
    marginal=xp.linalg.norm(rm)/(1+xp.linalg.norm(rhs));dobj=-scale*(k.a@en.a+k.b@en.b)-sums[1]
    side2=xp.asarray(0.);rhs2=xp.asarray(0.);sign2=xp.asarray(0.);comp2=xp.asarray(0.);sideinf=xp.asarray(0.)
    for r,w,value in zip(k.rows,en.w,side):
        ww=scale*w;res=value-r.rhs;violation=xp.maximum(res,0) if r.sense=='le' else res
        side2+=xp.sum(violation**2);rhs2+=xp.sum(r.rhs**2);sideinf=xp.maximum(sideinf,xp.abs(violation).max());dobj-=r.rhs@ww
        if r.sense=='le':
            sign2+=xp.sum(xp.minimum(ww,0)**2);comp2+=xp.sum((ww*res)**2);compmax=xp.maximum(compmax,xp.abs(ww*res).max())
    es=xp.sqrt(side2)/(1+xp.sqrt(rhs2));ec=xp.sqrt(sums[5])/(1+xp.sqrt(sums[3]))
    ep=xp.maximum(xp.maximum(marginal,es),xp.maximum(ec,xp.sqrt(sums[4])/(1+xp.sqrt(sums[2]))))
    ed=xp.maximum(xp.sqrt(sums[6]),xp.sqrt(sign2))/(1+en._cost_norm23)
    po=sums[0];eg=xp.abs(po-dobj)/(1+xp.abs(po)+xp.abs(dobj))
    vals=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,eta_max=xp.maximum(ep,xp.maximum(ed,eg)),eta_marg=marginal,
              eta_side=es,eta_cap=ec,min_full_reduced_cost=minimum,dual_sign_violation=xp.sqrt(sign2),
              complementarity_l2=xp.sqrt(sums[7]+comp2),complementarity_max=compmax,
              primal_marginal_violation_linf=xp.abs(rm).max(),primal_side_violation_linf=sideinf)
    values=k.host(xp.stack([xp.asarray(x) for x in vals.values()]));assert np.isfinite(values).all()
    result=dict(zip(vals,map(float,values)));en._dual_bound23=dobj
    result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
    return result
