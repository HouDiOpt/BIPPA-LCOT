"""Shared residual balancing, finite inner budget and cost scaling."""
import numpy as np

CONSTANTS=dict(mu=5.,gamma=2.,theta=.1,K_max=5,beta0=.1,beta_min=1e-5,beta_max=10.,
               initial='I3',relaxation=1.5,balance_dual='common_complementarity')

def setting(method,**overrides):return dict(CONSTANTS,method=method+'-unified',**overrides)

def residual_pair(ev,cfg):
    rp=ev['eta_p']
    if cfg['balance_dual']=='common_complementarity':
        rd=max(ev['eta_d'],ev['complementarity_l2']/(1+abs(ev['pobj'])+abs(ev['dobj'])))
    elif cfg['balance_dual']=='gap':rd=max(ev['eta_d'],ev['eta_g'])
    else:raise ValueError('Unspecified dual balancing residual')
    return rp,rd

class Rule:
    def setup_rule(self,cfg):
        self.cfg=cfg;self.last_pair=(1.,1.);self.history=[]
        if cfg.get('cpu_active_root') and not self.k.gpu and self.k.finite:
            from active_cpu_roots import install
            install(self.k)
        elif cfg.get('cpu_fast_root') and not self.k.gpu and self.k.finite:
            from fast_cpu_roots import install
            install(self.k)
        self.inner_cap=cfg['K_max']
        self.objective_scale=float(self.k.xp.max(self.k.xp.abs(self.k.C)))
        if not self.objective_scale>0:raise ValueError('Zero cost not in standard set')
        self.k.C=self.k.C/self.objective_scale
    def seed_residual(self,ev):self.last_pair=residual_pair(ev,self.cfg)
    def inner_budget(self):return self.inner_cap if self.cfg.get('fix_v2') else self.cfg['K_max']
    def grow_inner(self,converged):
        used=self.inner_budget()
        if self.cfg.get('fix_v2'):self.inner_cap=self.cfg['K_max'] if converged else min(40,2*used)
        return used,self.inner_cap
    def point(self):
        point=self.k.point_from(self.q,self.a,self.b,self.w)
        # CPU point_from may expose views of the live dual state.
        for key in ('alpha','beta','z'):point[key]=point[key]*self.objective_scale
        point['w']=[v*self.objective_scale for v in point['w']]
        return point
    def balance(self,ev,update):
        self.last_pair=residual_pair(ev,self.cfg)
        old=self.eps if self.cfg['method'].startswith(('M2','M3')) else self.rho
        new=old;rp,rd=self.last_pair
        if update:
            if rp>self.cfg['mu']*rd:new=old*self.cfg['gamma']
            elif rd>self.cfg['mu']*rp:new=old/self.cfg['gamma']
            new=float(np.clip(new,self.cfg['beta_min'],self.cfg['beta_max']))
        if self.cfg['method'].startswith(('M2','M3')):self.eps=new
        else:self.rho=new
        self.history.append(dict(iteration=self.it,eta_p_balance=rp,eta_d_balance=rd,beta_before=old,beta_after=new,updated=update))
