"""Phase I uses logarithmic-dual BADMM with shared settings."""
import bootstrap
from bootstrap import VECTOR
import time,numpy as np
from gpu_settings import kernel_settings
from unified_rule import residual_pair

# Product-capacity route with no side rows.

MIXED_FLOOR=1e-5   # GPU: mixed-precision roots while eta_max > MIXED_FLOOR, then one-launch FP64 roots
FAST_SIDE=True     # fused kernels on supported side routes (side_fast.supported)
SIDE_LATE=1e-3     # fused side routes: gamma = 1.2, balancing every 5 steps once eta_max <= SIDE_LATE

def bound_only(pb):return bool(pb.cap_product) and not pb.rows

def prepare(device):
    if device=='cpu':
        import cpu,cpu_roots,qform,bound_fixing
        cpu_roots.build();qform.build();bound_fixing.prepare_cpu()
        cpu.project=cpu_roots.project

def settings(pb,device):
    gpu=device=='gpu';cfg=kernel_settings('M4',gpu,bool(pb.cap_product),'gpu_a')
    cfg.update(method='M4',initial='I1',gamma=3.,balance_period=1,check_every=1,
        theta=.3,beta0=.3,mu=5.,beta_min=1e-5,beta_max=10.,K_max=10,fix_v2=True,
        relaxation=1.0,   # multiplier update without over-relaxation
        inner_check30=1,omega30=1.,
        force_fp64_projection23=bool(gpu and not pb.cap_product),
        solver30='fp32_then_bcd' if gpu and pb.cap_product else 'bcd',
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
            from qform import mixed_project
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
    def __init__(self, a, b, L, rhs, gpu=False):
        import slack_rule
        use_slack = slack_rule.enabled()
        super().__init__(a, b, L, rhs, gpu)
        if use_slack:
            # The grid route has one scalar inequality side row.
            self._install_slack_side_root(slack_rule)

    def _install_slack_side_root(self, slack_rule):
        xp = self.k.xp
        gpu = self.k.gpu
        slack_xp = np if gpu else xp
        state = None
        self._slack_log_s = None

        def side_root(la, lb, t1, t2, v, deadline):
            nonlocal state
            tick = time.monotonic()
            calls = 0

            def moments(w):
                nonlocal calls
                if time.monotonic() >= deadline:
                    raise TimeoutError('Structured side deadline')
                o = self.k.apply(lb, t1, t2 + w, 1)
                calls += 1
                r = xp.exp(la + o[0])
                if gpu:
                    moments_device = xp.stack((xp.sum(r * o[2]), xp.sum(r * o[3])))
                    first, second = self.k.host(moments_device)
                    return float(first), -float(second)
                return float(xp.sum(r * o[2])), -float(xp.sum(r * o[3]))

            base_moments = None
            if self._slack_log_s is None:
                base_moments = moments(0.)
                # t1 = T / scale and scale = ||C||_inf for the raw L1 cost.
                # v multiplies D2 on each axis. o[2] and rhs are in raw squared-distance
                # units, so ||C/scale||_inf = 1 and ||A||_inf = 2 * max(D2).
                if gpu:
                    max_offset = self.L - 1
                    side_norm = 2. * (max_offset * max_offset * self.k.spacing**2)
                else:
                    side_norm = 2. * float(xp.max(self.k.D2))
                if side_norm == 0.:
                    raise ValueError('slack Phase I: grid side cost is identically zero')
                # Both axes have exact zero diagonal minima on the shared grid.
                V = slack_rule.scale_v(slack_xp, self.rhs, 0.)
                initial = slack_rule.RowSlack(slack_xp, self.rhs, base_moments[0], V, 1. / side_norm)
                if state is None:
                    state = initial
                    slack_rule.register(f'GridM4_L{self.L}', state)
                else:
                    # start_rule restores the first-step snapshot after a rejected trial.
                    # Reinitialize the mirror from the new base and retain root statistics.
                    state.log_s = initial.log_s
            else:
                state.log_s = self._slack_log_s

            lo, hi = -np.inf, np.inf
            v = 0. if gpu else float(v)
            with np.errstate(over='ignore', invalid='ignore'):
                for iters in range(1, 101):
                    if v == 0. and base_moments is not None:
                        lhs, slope = base_moments
                    else:
                        lhs, slope = moments(v)
                    f = lhs - self.rhs + float(state.value(v))
                    if time.monotonic() >= deadline:
                        raise TimeoutError('Structured side deadline')
                    if abs(f) <= 1e-11:
                        state.commit(v, abs(f), iters)
                        self._slack_log_s = state.log_s
                        self.side_seconds += time.monotonic() - tick
                        self.side_evaluations += calls
                        return v, calls
                    if np.isnan(f):
                        raise RuntimeError('Structured slack side residual is NaN')
                    if f > 0.:
                        lo = v
                    else:
                        hi = v

                    d = slope + float(state.deriv(v))
                    trial = v - f / min(d, -1e-300) if np.isfinite(f) and np.isfinite(d) else np.nan
                    gap = float(self.rhs) - lhs
                    if f > 0. and gap > 0.:
                        if gpu:
                            # Solve s(xs) = gap in log space, including when s(v) overflows.
                            xs = float(state.gamma) * (float(state.log_s) - np.log(gap))
                            # GPU brackets use evaluated signs, including at this trial.
                            if lo < xs < hi:
                                v = xs
                                continue
                        else:
                            # The CPU slack route uses monotonicity to bound the root by xs.
                            sv = float(state.value(v))
                            if sv > f - sv:
                                xs = v + float(state.gamma) * (np.log(sv) - np.log(gap)) if np.isfinite(sv) else \
                                    float(state.gamma) * (float(state.log_s) - np.log(gap))
                                hi = min(hi, xs)
                                trial = xs
                    if np.isfinite(lo) and np.isfinite(hi):
                        if not lo < trial < hi:
                            trial = 0.5 * lo + 0.5 * hi
                    else:
                        step = max(1., abs(v))
                        if not lo < trial < hi or abs(trial - v) > step:
                            trial = v + step if f > 0. else v - step
                    v = trial

            raise RuntimeError('Structured slack side root failed')

        self.side_root = side_root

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
    gm=__import__('sys').modules.get('gridot')                # BIPPA-2D (--grid2d loads gridot): plain sqeuclidean OT on two equal grids
    eg=gm.make(pb,gpu,cfg) if gm is not None else None
    if eg is not None:return eg,cfg,'separable'
    if bound_only(pb):
        en=M4Prime(pb,gpu,cfg)
        if not gpu:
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
    # fused FP64 kernels for the unbounded rowwise route (same iterates).
    import otfast                                   # ot-fast: plain OT (no bounds, no side rows) in scaling form
    f=otfast.install(en)
    if f is not None:
        import types;_vp=en.point
        en.point=lambda:(f.point(en) or _vp())
    import side_fast
    if FAST_SIDE and side_fast.supported(en):
        side_fast.install(en);en.s=cfg['relaxation']
    return en,cfg,'vector'
