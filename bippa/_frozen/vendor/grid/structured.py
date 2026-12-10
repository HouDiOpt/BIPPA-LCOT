"""Structured grid solver with product-plan initialization."""
import time
import numpy as np
from kernels import GridKernel,dual_stats

class StructuredM3:
    def __init__(self,a,b,L,rhs,gpu=False):
        self.k=GridKernel(L,1/L,gpu);xp=self.k.xp;self.L=L
        self.a=xp.asarray(a).reshape(L,L);self.b=xp.asarray(b).reshape(L,L)
        if not bool(xp.all(self.a>0)) or not bool(xp.all(self.b>0)):
            raise ValueError('This prototype requires full positive grid support')
        self.la=xp.log(self.a);self.lb=xp.log(self.b);self.t1=0.;self.t2=0.
        self.alpha=xp.zeros_like(self.a);self.beta=xp.zeros_like(self.b);self.w=0.
        self.rhs=rhs;self.scale=2*(L-1)/L;self.eps=.1;self.inner_cap=10
        self.last_pair=(1.,1.);self.it=0;self.meta={}
        D=self.k.host(self.k.D1)
        self.cost_norm=np.sqrt(2*L*L*np.sum(D*D)+2*np.sum(D)**2)
    def stats(self,la=None,lb=None,t1=None,t2=None):
        la=self.la if la is None else la;lb=self.lb if lb is None else lb
        t1=self.t1 if t1 is None else t1;t2=self.t2 if t2 is None else t2
        xp=self.k.xp;row=self.k.apply(lb,t1,t2,1);col=self.k.apply(la,t1,t2)[0]
        r=xp.exp(la+row[0]);c=xp.exp(lb+col)
        return r,c,float(xp.sum(r*row[1])),float(xp.sum(r*row[2])),float(xp.sum(r*row[3]))
    def side_root(self,la,lb,t1,t2,v,deadline):
        xp=self.k.xp
        def at(w):
            o=self.k.apply(lb,t1,t2+w,1);r=xp.exp(la+o[0])
            return float(xp.sum(r*o[2]))-self.rhs,-float(xp.sum(r*o[3]))
        f0,_=at(0.)
        if f0<=0:return 0.,1
        lo=0.;hi=np.inf;v=max(0.,v);f,d=at(v);calls=2
        for _ in range(100):
            if time.monotonic()>deadline:raise TimeoutError('Structured side deadline')
            if abs(f)<=1e-11:return v,calls
            if f>0:lo=v
            else:hi=v
            trial=v-f/min(d,-1e-300)
            if not np.isfinite(trial) or not lo<trial<hi:
                trial=(lo+hi)/2 if np.isfinite(hi) else v+max(1.,abs(v))
            v=trial;f,d=at(v);calls+=1
        raise RuntimeError('Structured side root failed')
    def step(self,deadline,fixed_sweeps=None):
        xp=self.k.xp;eps=self.eps
        base1=self.t1+1/(eps*self.scale);base2=self.t2
        aa=self.alpha/eps;bb=self.beta/eps;v=self.w/eps
        target=.1*max(self.last_pair);budget=self.inner_cap if fixed_sweeps is None else fixed_sweeps
        calls=0
        for it in range(budget):
            if time.monotonic()>deadline:raise TimeoutError('Structured outer deadline')
            la=xp.log(self.a)-self.k.apply(self.lb-bb,base1,base2+v)[0]
            aa=self.la-la
            lb=xp.log(self.b)-self.k.apply(la,base1,base2+v)[0]
            bb=self.lb-lb
            v,count=self.side_root(la,lb,base1,base2,v,deadline);calls+=count
            r,c,obj,side,_=self.stats(la,lb,base1,base2+v)
            marginal=float(xp.sqrt(xp.sum((r-self.a)**2)+xp.sum((c-self.b)**2))/(1+xp.sqrt(xp.sum(self.a**2)+xp.sum(self.b**2))))
            g=self.rhs-side;proj=v-max(v-g,0.)
            residual=max(marginal,abs(proj)/(1+abs(self.rhs)))
            if fixed_sweeps is None and residual<=target:break
        self.la=la;self.lb=lb;self.t1=base1;self.t2=base2+v
        self.alpha=eps*aa;self.beta=eps*bb;self.w=eps*v;self.it+=1
        used=self.inner_cap;self.inner_cap=10 if residual<=target else min(40,2*used)
        self.meta=dict(sweeps=it+1,r_inner=residual,inner_target=target,side_calls=calls)
        dobj=-float(xp.sum(self.a*self.alpha)+xp.sum(self.b*self.beta))*self.scale-self.w*self.scale*self.rhs
        self._objective=obj;self._side=side
        self.screen=dict(eta_p=max(marginal,max(side-self.rhs,0)/(1+abs(self.rhs))),
                         eta_g=abs(obj-dobj)/(1+abs(obj)+abs(dobj)))
        self.k.sync()
    def observe(self,reference=None,host_dual=False):
        xp=self.k.xp;r,c,obj,side,_=self.stats()
        aa=self.alpha*self.scale;bb=self.beta*self.scale;w=self.w*self.scale
        dobj=-float(xp.sum(self.a*aa)+xp.sum(self.b*bb))-w*self.rhs
        em=float(xp.sqrt(xp.sum((r-self.a)**2)+xp.sum((c-self.b)**2))/(1+xp.sqrt(xp.sum(self.a**2)+xp.sum(self.b**2))))
        es=max(side-self.rhs,0.)/(1+abs(self.rhs));eg=abs(obj-dobj)/(1+abs(obj)+abs(dobj))
        D=self.k.D1+w*self.k.D2
        if self.k.gpu and not host_dual:
            from dual_gpu import dual_stats_gpu
            neg2,mins=dual_stats_gpu(aa,bb,D)
        else:neg2,mins=dual_stats(self.k.host(aa),self.k.host(bb),self.k.host(D))
        ed=max(np.sqrt(neg2),max(-w,0.))/(1+self.cost_norm)
        o=self.k.apply(2*self.lb,2*self.t1,2*self.t2,2,bb,1.,w)
        p2=xp.exp(2*self.la+o[0]);comp2=float(xp.sum(p2*((aa+o[4])**2+o[5])))+(w*(side-self.rhs))**2
        out=dict(pobj=obj,dobj=dobj,eta_p=max(em,es),eta_d=ed,eta_g=eg,
                 eta_max=max(em,es,ed,eg),eta_marg=em,eta_side=es,eta_cap=0.,
                 min_full_reduced_cost=mins,complementarity_l2=np.sqrt(comp2),
                 dual_sign_violation=max(-w,0.),
                 primal_marginal_violation_linf=float(xp.maximum(xp.max(xp.abs(r-self.a)),xp.max(xp.abs(c-self.b)))),
                 primal_side_violation_linf=max(side-self.rhs,0.),
                 relative_objective_error=None if reference is None else abs(obj-reference)/max(abs(reference),1e-12))
        self.k.sync();return out
    def adapt(self,ev,gamma=2.):
        rp=ev['eta_p'];rd=max(ev['eta_d'],ev['complementarity_l2']/(1+abs(ev['pobj'])+abs(ev['dobj'])))
        self.last_pair=(rp,rd)
        if rp>5*rd:self.eps=min(10.,self.eps*gamma)
        elif rd>5*rp:self.eps=max(1e-5,self.eps/gamma)
