"""Charged statistics needed by the balance rule, separate from KKT acceptance.

Unbounded models require the negative reduced-cost norm for balancing. That
cost is charged even if acceptance rejects at the primal or gap stage. This
routine does not produce a complete KKT evaluation or an acceptance certificate.
"""
import numpy as np
from cheap import observe as partial

def balance(en,route,reference=None):
    if route=='vector':
        f=getattr(en.k,'ot_fast',None)                  # ot-fast: fused statistics for plain OT (same dictionary)
        r=f.balance(en) if f is not None else None
        if r is not None:return r
        ev=partial(en,reference)
        if not en.k.finite:
            k=en.k;xp=k.xp;neg=xp.asarray(0.)
            for s in range(0,k.m,k.block):
                e=min(s+k.block,k.m);raw=k.C[s:e]+en.a[s:e,None]+en.b
                for j,w in enumerate(en.w):
                    raw+=k.side_block(j,slice(s,e),slice(None))*(w[s:e,None] if k.rows[j].kind=='rowwise' else w[0])
                neg+=xp.sum(xp.minimum(en.objective_scale*raw,0.)**2)
            ev['eta_d']=max(float(xp.sqrt(neg)),ev['dual_sign_violation'])/(1+en._cost_norm23)
            ev['eta_max']=max(ev['eta_p'],ev['eta_d'],ev['eta_g'])
        return {key:ev[key] for key in ('pobj','dobj','eta_p','eta_d','eta_g','eta_max','complementarity_l2')}
    xp=en.k.xp;r,c,obj,side,_=en.stats()
    aa=en.alpha*en.scale;bb=en.beta*en.scale;w=en.w*en.scale
    dobj=-float(xp.sum(en.a*aa)+xp.sum(en.b*bb))-w*en.rhs
    em=float(xp.sqrt(xp.sum((r-en.a)**2)+xp.sum((c-en.b)**2))/(1+xp.sqrt(xp.sum(en.a**2)+xp.sum(en.b**2))))
    es=max(side-en.rhs,0.)/(1+abs(en.rhs));eg=abs(obj-dobj)/(1+abs(obj)+abs(dobj))
    D=en.k.D1+w*en.k.D2
    if en.k.gpu:
        from dual_gpu import dual_stats_gpu
        neg,_=dual_stats_gpu(aa,bb,D)
    else:
        from kernels import dual_stats
        neg,_=dual_stats(en.k.host(aa),en.k.host(bb),en.k.host(D))
    ed=max(np.sqrt(neg),max(-w,0.))/(1+en.cost_norm)
    o=en.k.apply(2*en.lb,2*en.t1,2*en.t2,2,bb,1.,w)
    p2=xp.exp(2*en.la+o[0]);comp=float(xp.sum(p2*((aa+o[4])**2+o[5])))+(w*(side-en.rhs))**2
    en.k.sync()
    return dict(pobj=obj,dobj=dobj,eta_p=max(em,es),eta_d=ed,eta_g=eg,eta_max=max(em,es,ed,eg),complementarity_l2=np.sqrt(comp))
