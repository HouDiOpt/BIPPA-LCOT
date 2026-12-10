"""Bracketed side Newton without periodic forced bisection."""
import time,types,numpy as np

def side_solve(side,base,w,deadline):
    k=side.k;xp=k.xp
    if getattr(k,"generic_side34",False):
        from generic_side import solve
        return solve(side,base,w,deadline)
    if k.finite and len(side.rows)==1 and side.rows[0].kind=='cost' and side.rows[0].cost_kind=='l1':
        row=side.rows[0]
        if not hasattr(k,'budget_matrix31'):
            matrix=xp.empty((k.m,k.n))
            for s in range(0,k.m,k.block):
                rs=slice(s,min(s+k.block,k.m));matrix[rs]=k.side_block(0,rs,slice(None))
            k.budget_matrix31=matrix
        Q=xp.empty((k.m,k.n));M=k.budget_matrix31
        for s in range(0,k.m,k.block):
            rs=slice(s,min(s+k.block,k.m))
            Q[rs]=k.qblock(base,rs,slice(None))-xp.log(k.capacity*k.a[rs,None]*k.b)
        def values(v):
            f=xp.zeros(1);der=xp.zeros(1)
            rr=xp.zeros(k.m);cc=xp.zeros(k.n)
            for s in range(0,k.m,k.block):
                rs=slice(s,min(s+k.block,k.m));mm=M[rs]
                p=k.expit(Q[rs]-v*mm);P=k.capacity*k.a[rs,None]*k.b*p
                f+=xp.sum(P*mm);der-=xp.sum(P*(1-p)*mm*mm)
                rr[rs]=P.sum(1);cc+=P.sum(0)
            violation=xp.maximum(f-row.rhs,0) if row.sense=='le' else f-row.rhs
            k.primal_screen31=max(float(xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b))))),float(xp.linalg.norm(violation)/(1+xp.linalg.norm(row.rhs))))
            return f-row.rhs,der
        x=w[0].copy();lo=xp.full_like(x,-xp.inf);hi=xp.full_like(x,xp.inf)
        if row.sense=='le':
            if bool(xp.all(values(xp.zeros_like(x))[0]<=0)):return [xp.zeros_like(x)]
            lo[:]=0.;x=xp.maximum(x,0.)
        f,der=values(x)
        for it in range(160):
            if time.monotonic()>deadline:raise TimeoutError('Cached bounded budget deadline')
            if bool(xp.all(xp.abs(f)<=1e-11)):break
            lo=xp.where(f>0,x,lo);hi=xp.where(f<0,x,hi)
            trial=x-f/xp.minimum(der,-1e-300);ok=xp.isfinite(trial)&(trial>lo)&(trial<hi)
            fallback=xp.where(xp.isfinite(lo)&xp.isfinite(hi),(lo+hi)/2,x+xp.where(f>0,1.,-1.)*xp.maximum(1.,xp.abs(x)))
            if row.sense=='le':fallback=xp.maximum(fallback,0.)
            x=xp.where(ok,trial,fallback);f,der=values(x)
        else:raise RuntimeError('Cached bounded budget did not converge')
        side.last_root_stats=[dict(iterations=it+1,cache='fixed base log-kernel and L1 coefficients')]
        return [x]
    if not (k.finite and side.rows and side.rows[0].kind=='rowwise'):return side._original34(base,w,deadline)
    assert len(side.rows)==1;row=side.rows[0]
    if row.sense!='eq' or not bool(xp.all(row.rhs==0)):
        from generic_side import rowwise_project
        return rowwise_project(side,base,w,deadline)
    ans=xp.empty(k.m);g=row.data['V'][:,0];stats=[]
    rr=xp.zeros(k.m);cc=xp.zeros(k.n);side_values=xp.zeros(k.m)
    for s in range(0,k.m,k.block):
        e=min(s+k.block,k.m);rs=slice(s,e);q=k.qblock(base,rs,slice(None))
        U=k.capacity*k.a[rs,None]*k.b;baseq=q-xp.log(U)
        x=w[0][rs].copy();lo=xp.full_like(x,-xp.inf);hi=xp.full_like(x,xp.inf)
        for it in range(160):
            if time.monotonic()>deadline:raise TimeoutError('Bounded rowwise side deadline')
            p=k.expit(baseq-x[:,None]*g);P=U*p;f=(P*g).sum(1);der=-(P*(1-p)*g*g).sum(1)
            done=xp.abs(f)<=1e-11*k.a[rs]
            if bool(xp.all(done)):break
            lo=xp.where((f>0)&~done,x,lo);hi=xp.where((f<0)&~done,x,hi)
            trial=x-f/xp.minimum(der,-1e-300);ok=xp.isfinite(trial)&(trial>lo)&(trial<hi)
            fallback=xp.where(xp.isfinite(lo)&xp.isfinite(hi),(lo+hi)/2,x+xp.where(f>0,1.,-1.)*xp.maximum(1.,xp.abs(x)))
            x=xp.where(done,x,xp.where(ok,trial,fallback))
        else:raise RuntimeError('Bounded rowwise side did not converge')
        ans[rs]=x;stats.append(dict(iterations=it+1,rows=e-s))
        rr[rs]=P.sum(1);cc+=P.sum(0);side_values[rs]=f
    k.primal_screen31=max(float(xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b))))),float(xp.linalg.norm(side_values)/(1+xp.linalg.norm(row.rhs))))
    side.last_root_stats=stats;return [ans]

def install(en):
    if not hasattr(en,"side"):return
    en.side._original34=en.side.solve
    en.side.solve=types.MethodType(side_solve,en.side)
