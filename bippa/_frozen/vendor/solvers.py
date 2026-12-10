"""Solver helpers for the grid and side-constraint algorithms."""
import bootstrap
import time
from structured import StructuredM3
from structured_badmm import StructuredM4
from unified_rule import residual_pair
import numpy as np

class GridRule:
    def configure(self,cfg):
        self.cfg=cfg;self.eps=cfg['beta0'];self.relaxation=cfg['relaxation'];self.history=[]
        self.side_seconds=0.;self.side_evaluations=0;self.side_cache_stats={'cached_weights':0,'fallback_weights':0}
    def side_root(self,*args):
        tick=time.monotonic()
        result=StructuredM3.side_root(self,*args)
        self.side_seconds+=time.monotonic()-tick;self.side_evaluations+=result[1]
        return result
    def adapt(self,ev):
        self.last_pair=residual_pair(ev,self.cfg);old=self.eps
        update=self.it%self.cfg.get('balance_period',1)==0
        rp,rd=self.last_pair
        if update:
            if rp>self.cfg['mu']*rd:self.eps=min(self.cfg['beta_max'],old*self.cfg['gamma'])
            elif rd>self.cfg['mu']*rp:self.eps=max(self.cfg['beta_min'],old/self.cfg['gamma'])
        self.history.append(dict(iteration=self.it,eta_p_balance=rp,eta_d_balance=rd,
                                 beta_before=old,beta_after=self.eps,updated=update))
    def point(self,pb):
        from runtime import canonical
        _,_,ia,ib=canonical(pb,self.L);n=len(ia)
        xy=pb.cost.data['x'];yy=pb.cost.data['y']
        la=self.k.host(self.la).ravel()[ia];lb=self.k.host(self.lb).ravel()[ib]
        P=np.empty((n,n))
        for s in range(0,n,128):
            diff=xy[s:s+128,None,:]-yy[None,:,:]
            q=la[s:s+128,None]+lb[None,:]-self.t1*np.abs(diff).sum(2)-self.t2*(diff*diff).sum(2)
            P[s:s+128]=np.exp(q)
        return dict(P=P,alpha=self.k.host(self.alpha).ravel()[ia]*self.scale,
                    beta=self.k.host(self.beta).ravel()[ib]*self.scale,
                    w=[np.array([self.w*self.scale])],z=np.zeros(0),lambdas=np.zeros(1))

class M4(GridRule,StructuredM4):
    def step(self,deadline,fixed_sweeps=None):
        xp=self.k.xp;rho=self.eps;t1=self.t1+1/(rho*self.scale);t2=self.t2+self.z/rho
        aa=self.alpha/rho;bb=self.beta/rho;target=self.cfg['theta']*max(self.last_pair)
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
