"""Structured BADMM for a grid with one cost constraint."""
import time
import numpy as np
from structured import StructuredM3

class StructuredM4(StructuredM3):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.z=0.;self.relaxation=1.5
    def adapt(self,ev,gamma=2.):
        super().adapt(ev,gamma if self.it%5==0 else 1.)
    def step(self,deadline,fixed_sweeps=None):
        xp=self.k.xp;rho=self.eps;t1=self.t1+1/(rho*self.scale);t2=self.t2+self.z/rho
        aa=self.alpha/rho;bb=self.beta/rho;target=.1*max(self.last_pair)
        limit=self.inner_cap if fixed_sweeps is None else fixed_sweeps
        for i in range(limit):
            if time.monotonic()>=deadline:raise TimeoutError('Structured M4 X deadline')
            lb=xp.log(self.b)-self.k.apply(self.la-aa,t1,t2)[0];bb=self.lb-lb
            la=xp.log(self.a)-self.k.apply(lb,t1,t2)[0];aa=self.la-la
            if (i+1)%5 and i+1<limit:continue
            r,c,_,_,_=self.stats(la,lb,t1,t2)
            residual=float(xp.sqrt(xp.sum((r-self.a)**2)+xp.sum((c-self.b)**2))/(1+xp.sqrt(xp.sum(self.a**2)+xp.sum(self.b**2))))
            if fixed_sweeps is None and residual<=target:break
        v,calls=self.side_root(la,lb,t1,self.t2,self.w/rho,deadline)
        self.z=(1-self.relaxation)*self.z+self.relaxation*rho*v
        self.la=la;self.lb=lb;self.t1=t1;self.t2+=v
        self.alpha=rho*aa;self.beta=rho*bb;self.w=rho*v;self.it+=1
        self.inner_cap=10 if residual<=target else min(40,2*self.inner_cap)
        self.meta=dict(X_sweeps=i+1,r_inner=residual,inner_target=target,side_calls=calls)
        r,c,obj,side,_=self.stats();dobj=-float(xp.sum(self.a*self.alpha)+xp.sum(self.b*self.beta))*self.scale-self.w*self.scale*self.rhs
        em=float(xp.sqrt(xp.sum((r-self.a)**2)+xp.sum((c-self.b)**2))/(1+xp.sqrt(xp.sum(self.a**2)+xp.sum(self.b**2))))
        self._objective=obj;self._side=side
        self.screen=dict(eta_p=max(em,max(side-self.rhs,0)/(1+abs(self.rhs))),eta_g=abs(obj-dobj)/(1+abs(obj)+abs(dobj)))
        self.k.sync()
