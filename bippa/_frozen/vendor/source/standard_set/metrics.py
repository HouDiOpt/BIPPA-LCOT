"""Common original-model residuals on the engine's device, checked independently."""
from env import *
import numpy as np

def observe(en, reference=None):
    k=en.k; xp=k.xp; P=k.recover(en.q)
    scale=getattr(en,'objective_scale',1.)
    if scale==1.:
        aa=en.a;bb=en.b;ww=en.w
        raw=k.C+aa[:,None]+bb[None,:]+en.side.adj(ww)
    else:
        aa=scale*en.a;bb=scale*en.b;ww=[scale*v for v in en.w]
        raw=scale*k.C+aa[:,None]+bb[None,:]+en.side.adj(ww)
    Z=xp.maximum(-raw,0) if k.finite else xp.zeros(())
    S=raw+Z
    norm=lambda x: xp.sqrt(xp.sum(x*x))
    rm=xp.concatenate((P.sum(1)-k.a,P.sum(0)-k.b))
    em=norm(rm)/(1+norm(xp.concatenate((k.a,k.b))))
    side2=rhs2=sign2=comp2=0.; sideinf=compmax=0.
    dobj=-k.a@aa-k.b@bb
    for row,v in zip(en.side.rows,ww):
        res=row.apply(P)-row.rhs
        viol=xp.maximum(res,0) if row.sense=='le' else res
        side2+=xp.sum(viol*viol); rhs2+=xp.sum(row.rhs*row.rhs)
        sideinf=max(sideinf,float(xp.max(xp.abs(viol))))
        dobj-=row.rhs@v
        if row.sense=='le':
            sign2+=xp.sum(xp.minimum(v,0)**2)
            comp2+=xp.sum((v*res)**2)
            compmax=max(compmax,float(xp.max(xp.abs(v*res))))
    es=xp.sqrt(side2)/(1+xp.sqrt(rhs2)); ec=0.
    if k.finite:
        ec=norm(xp.maximum(P-k.U,0))/(1+norm(k.U))
        dobj-=xp.sum(k.U*Z)
        comp2+=xp.sum(((P-k.U)*Z)**2)
        compmax=max(compmax,float(xp.max(xp.abs((P-k.U)*Z))))
    ep=xp.maximum(xp.maximum(em,es),xp.maximum(ec,norm(xp.minimum(P,0))/(1+norm(P))))
    ed=xp.maximum(norm(xp.minimum(S,0)),xp.sqrt(sign2))/(1+scale*norm(k.C))
    po=scale*xp.sum(P*k.C); eg=xp.abs(po-dobj)/(1+xp.abs(po)+xp.abs(dobj))
    vals=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,
              eta_max=xp.maximum(ep,xp.maximum(ed,eg)),eta_marg=em,eta_cap=ec,eta_side=es,
              min_full_reduced_cost=xp.min(S),dual_sign_violation=xp.sqrt(sign2),
              complementarity_l2=xp.sqrt(xp.sum((P*S)**2)+comp2),
              complementarity_max=max(compmax,float(xp.max(xp.abs(P*S)))),
              primal_marginal_violation_linf=xp.max(xp.abs(rm)),
              primal_side_violation_linf=sideinf)
    out={key:float(value) for key,value in vals.items()}
    out['relative_objective_error']=None if reference is None else abs(out['pobj']-reference)/max(abs(reference),1e-12)
    k.sync()
    return out
