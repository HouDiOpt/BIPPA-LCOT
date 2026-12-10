"""Phase I uses bounded-kernel logarithmic-dual BADMM with shared settings."""
import bootstrap
from bootstrap import VECTOR
import time,numpy as np
from gpu_settings import kernel_settings
from unified_rule import residual_pair

# Product-capacity route with no side rows.

MIXED_FLOOR=1e-5   # GPU: mixed-precision roots while eta_max > MIXED_FLOOR, then one-launch FP64 roots

def bound_only(pb):
    # also a general dense U (dense_u.py, pb.cap_dense); the product test is unchanged.
    from dense_u import dense
    return (bool(pb.cap_product) or dense(pb)) and not pb.rows

def prepare(device):
    if device=='cpu':
        import cpu,cpu_roots,qform,bound_fixing
        cpu_roots.build();qform.build();bound_fixing.prepare_cpu()
        import dense_u
        dense_u.warmup()
        cpu.project=cpu_roots.project

def settings(pb,device):
    from dense_u import dense
    gpu=device=='gpu';capacity=bool(pb.cap_product) or dense(pb);cfg=kernel_settings('M4',gpu,capacity,'gpu_a')
    cfg.update(method='M4',initial='I1',gamma=3.,balance_period=1,check_every=1,
        theta=.3,beta0=.3,mu=5.,beta_min=1e-5,beta_max=10.,K_max=10,fix_v2=True,
        relaxation=1.5,
        inner_check30=1,omega30=1.,
        force_fp64_projection23=bool(gpu and not capacity),
        solver30='fp32_then_bcd' if gpu and capacity else 'bcd',
        balance_dual='common_complementarity')
    if bound_only(pb):
        # Select the one-launch FP64 roots for finite bounds without side rows.
        cfg.update(bounded_cached23=False)
    return cfg

class M4(VECTOR.Vector):
    def __init__(self,pb,gpu,cfg):
        if cfg['method']!='M4':raise ValueError('Expected the Phase I configuration')
        super().__init__(pb,gpu,cfg);self.late=False;self.latest_eta=float('inf')
    def grow_inner(self,converged):
        self.inner_cap=10;return 10,10
    def step(self,deadline):
        k=self.k;xp=k.xp;rho=self.rho;limit=10;target=self.cfg['theta']*max(self.last_pair)
        base=self.q.shifted(b=-self.zb/rho,w=[-v/rho for v in self.zw],T=self.q.T+1/rho)
        a,b=self.a/rho,self.b/rho
        self.late=self.late or self.latest_eta<=MIXED_FLOOR
        use32=k.gpu and k.finite and not self.late and not getattr(k,"generic_side34",False)
        if use32:
            from fp32_kernels import project
            projection=lambda state,mass,axis,hint:project(k,state,mass,axis,hint,deadline)
        else:projection=lambda state,mass,axis,hint:k.project(state,mass,axis,hint,deadline)
        for it in range(limit):
            if time.monotonic()>=deadline:raise TimeoutError('Phase I marginal update reached its deadline')
            a=-projection(base.shifted(b=-b),k.a,1,-a)
            b=-projection(base.shifted(a=-a),k.b,0,-b)
            qx=base.shifted(a=-a,b=-b)
            # X residual contains marginals only; the Y block enforces the side rows.
            rr,cc,_,_,_=k.stats(qx)
            residual=float(xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b)))))
            if residual<=target:break
        by=self.q.shifted(a=-a,b=-b,T=self.q.T+1/rho)
        w=self.side.solve(by,[v/rho for v in self.w],deadline)
        self.q=by.shifted(w=[-v for v in w]);self.zb=(1-self.s)*self.zb
        self.zw=[(1-self.s)*z+self.s*rho*v for z,v in zip(self.zw,w)]
        self.a,self.b,self.w=rho*a,rho*b,[rho*v for v in w];self.it+=1
        self.meta=dict(sweeps=it+1,r_inner=residual,inner_target=target,K_max=10,
            inner_converged=residual<=target,precision='FP32' if use32 else 'FP64',next_inner_cap=10)
        k.sync()
        # Last X equals Y in the absence of side rows. Bounded side roots cache Y sums.
        self.screen=residual if not k.rows else getattr(k,'primal_screen31',0.)
    def adapt(self,ev):
        self.latest_eta=ev['eta_max'];super().adapt(ev)

class M4Prime(M4):
    """For finite bounds without side rows, the FP64 inner marginal
    check reuses the charged balance statistics (cheap.observe) at the tentative step
    result; an accepted sweep hands that evaluation to the balance rule (same state).
    The step size is balanced on (eta_p, max(eta_d, eta_g)); the inner target keeps the
    frozen pair. The settings are shared across problem classes."""
    def __init__(self,pb,gpu,cfg):
        super().__init__(pb,gpu,cfg);self.damped=False;self.damping_events=[]
    def step(self,deadline):
        from cheap import observe as partial
        k=self.k;rho=self.rho;limit=10;target=self.cfg['theta']*max(self.last_pair)
        q0=self.q
        base=q0.shifted(b=-self.zb/rho,T=q0.T+1/rho)
        a,b=self.a/rho,self.b/rho
        self.late=self.late or self.latest_eta<=MIXED_FLOOR
        mixed=k.gpu and not self.late
        if mixed:
            # a dense U installs its own mixed kernel (dense_u.install).
            mixed_project=getattr(k,'mixed_project',None)
            if mixed_project is None:from qform import mixed_project
            projection=lambda state,mass,axis,hint:mixed_project(k,state,mass,axis,hint,deadline)
        else:projection=lambda state,mass,axis,hint:k.project(state,mass,axis,hint,deadline)
        for it in range(limit):
            if time.monotonic()>=deadline:raise TimeoutError('Phase I marginal update reached its deadline')
            a=-projection(base.shifted(b=-b),k.a,1,-a)
            b=-projection(base.shifted(a=-a),k.b,0,-b)
            self.q=q0.shifted(a=-a,b=-b,T=q0.T+1/rho);self.a,self.b=rho*a,rho*b
            ev=partial(self);residual=float(ev['eta_marg'])
            if residual<=target:break
        self.zb=(1-self.s)*self.zb;self.it+=1
        self.diag_cache=(self.it,{key:float(ev[key]) for key in ('pobj','dobj','eta_p','eta_d','eta_g','eta_max','complementarity_l2')})
        self.meta=dict(sweeps=it+1,r_inner=residual,inner_target=target,K_max=10,
            inner_converged=residual<=target,precision='mixed' if mixed else 'FP64',next_inner_cap=10)
        k.sync();self.screen=residual
    def balance(self,ev,update):
        self.last_pair=residual_pair(ev,self.cfg)
        old=self.rho;new=old;rp,rd=self.last_pair
        if update:
            if rp>self.cfg['mu']*rd:new=old*self.cfg['gamma']
            elif rd>self.cfg['mu']*rp:new=old/self.cfg['gamma']
            new=float(np.clip(new,self.cfg['beta_min'],self.cfg['beta_max']))
        self.rho=new
        self.history.append(dict(iteration=self.it,eta_p_balance=rp,eta_d_balance=rd,beta_before=old,beta_after=new,updated=update))

# The separable implementation is kept in FP64: its tensor products replace dense roots.
from solvers import M4 as SourceGrid
class GridM4(SourceGrid):
    def step(self,deadline,fixed_sweeps=None):
        xp=self.k.xp;rho=self.eps;t1=self.t1+1/(rho*self.scale);t2=self.t2+self.z/rho
        aa,bb=self.alpha/rho,self.beta/rho;target=self.cfg['theta']*max(self.last_pair)
        for i in range(10):
            if time.monotonic()>=deadline:raise TimeoutError('Official grid X deadline')
            la=xp.log(self.a)-self.k.apply(self.lb-bb,t1,t2)[0];aa=self.la-la
            lb=xp.log(self.b)-self.k.apply(la,t1,t2)[0];bb=self.lb-lb
            r,c,_,_,_=self.stats(la,lb,t1,t2)
            residual=float(xp.sqrt(xp.sum((r-self.a)**2)+xp.sum((c-self.b)**2))/(1+xp.sqrt(xp.sum(self.a**2)+xp.sum(self.b**2))))
            if residual<=target:break
        v,calls=self.side_root(la,lb,t1,self.t2,self.w/rho,deadline)
        self.z=(1-self.relaxation)*self.z+self.relaxation*rho*v
        self.la,self.lb,self.t1,self.t2=la,lb,t1,self.t2+v
        self.alpha,self.beta,self.w=rho*aa,rho*bb,rho*v;self.it+=1;self.inner_cap=10
        self.meta=dict(sweeps=i+1,r_inner=residual,inner_target=target,K_max=10,side_calls=calls,precision='FP64 separable')
        r,c,obj,side,_=self.stats();dobj=-float(xp.sum(self.a*self.alpha)+xp.sum(self.b*self.beta))*self.scale-self.w*self.scale*self.rhs
        em=float(xp.sqrt(xp.sum((r-self.a)**2)+xp.sum((c-self.b)**2))/(1+xp.sqrt(xp.sum(self.a**2)+xp.sum(self.b**2))))
        self.screen=dict(eta_p=max(em,max(side-self.rhs,0)/(1+abs(self.rhs))),eta_g=abs(obj-dobj)/(1+abs(obj)+abs(dobj)))
        self.k.sync()

def make(pb,device,grid=True):
    cfg=settings(pb,device);gpu=device=='gpu'
    from generic_side import required,install_kernel
    if required(pb):
        install_kernel(VECTOR);cfg["force_fp64_projection23"]=True
    if grid and not pb.cap_product and pb.cost.kind=='l1' and len(pb.rows)==1 and pb.rows[0].kind=='cost':
        from runtime import canonical
        L=int(np.sqrt(len(pb.a)))
        try:a,b,_,_=canonical(pb,L)
        except (AssertionError,ValueError,KeyError):pass
        else:
            en=GridM4(a,b,L,float(pb.rows[0].rhs[0]),gpu);en.configure(cfg)
            return en,cfg,'separable'
    if bound_only(pb):
        en=M4Prime(pb,gpu,cfg)
        from dense_u import dense
        if dense(pb):
            from dense_u import install as install_dense
            install_dense(en)
        elif not gpu:
            from qform import install_cpu
            install_cpu(en)
        en.centring_summary=dict(active=False,reason='no side rows')
        return en,cfg,'vector'
    en=M4(pb,gpu,cfg)
    from side_roots import install
    install(en)
    # Bounded routes: side rows are centred against the marginal directions;
    # the engine is evaluated through centring.original (exact map-back).
    from centring import install as centre
    en.centring_summary=centre(en)
    return en,cfg,'vector'
