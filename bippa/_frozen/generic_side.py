"""General multiple scalar side rows; unchanged existing single-row routes."""
import copy
import time
import types
import numpy as np


def required(pb):
    return len(pb.rows)>1 or any(r.kind=='cost' and r.data['cost']['kind'] not in ('sqeuclidean','l1') for r in pb.rows)


def install_kernel(vector):
    if getattr(vector.Kernel,'_general34_installed',False):return
    old_init=vector.Kernel.__init__;old_block=vector.Kernel.side_block
    def initialize(k,pb,gpu,cfg):
        if not required(pb):return old_init(k,pb,gpu,cfg)
        assert all(len(r.rhs)==1 and r.kind in ('cost','dense') and r.sense in ('eq','le') for r in pb.rows)
        from lcot_bench.model import Cost
        proxy=copy.copy(pb);proxy.rows=[]
        old_init(k,proxy,gpu,cfg);k.pb=pb;k.generic_side34=True
        k.rows=[];k.operator_cache34=[]
        for r in pb.rows:
            rr=types.SimpleNamespace(kind=r.kind,sense=r.sense,rhs=k.xp.asarray(r.rhs),data={},cost_kind=None)
            if r.kind=='dense':
                rr.data['M']=k.xp.asarray(r.data['M']);k.operator_cache34.append(rr.data['M'][0])
            else:
                c=Cost(**r.data['cost']);rr.cost_kind=c.kind;rr.host_cost=c
                if c.kind in ('l1','sqeuclidean'):
                    rr.data={key:k.xp.asarray(c.data[key]) for key in ('x','y')}
                    rr.cost_scale=c.scale;rr.multiplier=c.data.get('multiplier',1.)
                    k.operator_cache34.append(None)
                else:
                    array=k.xp.empty(pb.shape,dtype=k.xp.float64)
                    import devgen;devgen.fill(array,c,k.xp,128)   # device generation (bitwise equal)
                    k.operator_cache34.append(array)
            k.rows.append(rr)
    def block(k,index,rs,cs):
        if not getattr(k,'generic_side34',False):return old_block(k,index,rs,cs)
        array=k.operator_cache34[index]
        if array is not None:return array[rs,cs]
        row=k.rows[index];delta=row.data['x'][rs,None,:]-row.data['y'][None,cs,:]
        return (k.xp.abs(delta).sum(2) if row.cost_kind=='l1' else (delta*delta).sum(2))*row.multiplier/row.cost_scale
    vector.Kernel.__init__=initialize;vector.Kernel.side_block=block
    vector.Kernel._general34_installed=True


def solve(side,base,w,deadline):
    """Projected damped Newton for the convex bounded-entropy side dual."""
    k=side.k;xp=k.xp;count=len(k.rows)
    assert k.finite and getattr(k,'generic_side34',False)
    rhs=xp.concatenate([r.rhs for r in k.rows]);le=np.array([r.sense=='le' for r in k.rows])
    le_device=xp.asarray(le);v=xp.concatenate(w);v=xp.where(le_device,xp.maximum(v,0),v)
    def evaluate(x,hessian=True):
        f=xp.zeros(count);H=xp.zeros((count,count));value=rhs@x
        rr=xp.empty(k.m);cc=xp.zeros(k.n)
        for s in range(0,k.m,k.block):
            if time.monotonic()>=deadline:raise TimeoutError('General side Newton deadline')
            rs=slice(s,min(s+k.block,k.m));cs=slice(None)
            matrices=xp.stack([k.side_block(j,rs,cs).ravel() for j in range(count)])
            shape=(rs.stop-rs.start,k.n)
            q=k.qblock(base,rs,cs)-(x@matrices).reshape(shape)
            U=k.capacity*k.a[rs,None]*k.b
            z=q-xp.log(U);prob=k.expit(z);P=U*prob
            f+=matrices@P.ravel();value+=xp.sum(U*xp.logaddexp(0.,z))
            if hessian:H+=(matrices*(P*(1-prob)).ravel())@matrices.T
            rr[rs]=P.sum(1);cc+=P.sum(0)
        return f-rhs,H,value,rr,cc
    f,H,value,rr,cc=evaluate(v);backtracks=0
    for iteration in range(160):
        projected=xp.where(le_device,v-xp.maximum(v+f,0),-f)
        if float(xp.max(xp.abs(projected)))<=1e-11:break
        vv=k.host(v);ff=k.host(f);hh=k.host(H)
        active=(~le)|(vv>0)|(ff>0)
        direction=np.zeros(count);block=hh[np.ix_(active,active)]
        reg=1e-14*max(float(np.max(np.abs(np.diag(block)),initial=0)),1e-300)
        try:direction[active]=np.linalg.solve(block+np.eye(len(block))*reg,ff[active])
        except np.linalg.LinAlgError:direction[active]=np.linalg.lstsq(block,ff[active],rcond=1e-14)[0]
        # Bound the relative Newton displacement before backtracking. A nearly
        # saturated logistic Hessian can produce a finite but enormous step;
        # forty halvings then need not reach a local descent neighborhood.
        # This safeguard applies to the side-root line search.
        radius=1.+float(np.max(np.abs(vv),initial=0.))
        if not np.isfinite(direction).all() or float(ff@direction)<=0:
            direction=np.where(active,ff,0.)
            magnitude=float(np.max(np.abs(direction),initial=0.))
            if magnitude>0:direction*=radius/magnitude
        magnitude=float(np.max(np.abs(direction),initial=0.))
        if magnitude>radius:direction*=radius/magnitude
        direction=xp.asarray(direction);step=1.
        for line in range(40):
            trial=v+step*direction;trial=xp.where(le_device,xp.maximum(trial,0),trial)
            new_f,new_H,new_value,new_rr,new_cc=evaluate(trial)
            slope=float((-f)@(trial-v))
            if slope<=0 and float(new_value)<=float(value)+1e-4*slope+2e-15*max(1.,abs(float(value))):
                v,f,H,value,rr,cc=trial,new_f,new_H,new_value,new_rr,new_cc;break
            step*=.5;backtracks+=1
        else:raise RuntimeError('General side Newton line search failed')
    else:raise RuntimeError('General side Newton did not converge')
    violations=xp.where(le_device,xp.maximum(f,0),f)
    marginal=xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b))))
    k.primal_screen31=max(float(marginal),float(xp.linalg.norm(violations)/(1+xp.linalg.norm(rhs))))
    side.last_root_stats=[dict(iterations=iteration+1,backtracks=backtracks,projected_residual=float(xp.max(xp.abs(projected))),method='coupled scalar projected Newton')]
    return [v[j:j+1] for j in range(count)]


def rowwise_project(side,base,w,deadline):
    """Independent bounded scalar roots with arbitrary RHS and inequality sign."""
    k=side.k;xp=k.xp;row=side.rows[0]
    assert len(side.rows)==1 and row.kind=='rowwise' and row.sense in ('eq','le')
    answer=xp.empty(k.m);g=row.data['V'][:,0];rr=xp.empty(k.m);cc=xp.zeros(k.n);side_values=xp.empty(k.m);stats=[]
    for s in range(0,k.m,k.block):
        e=min(s+k.block,k.m);rs=slice(s,e);U=k.capacity*k.a[rs,None]*k.b
        baseq=k.qblock(base,rs,slice(None))-xp.log(U);rhs=row.rhs[rs]
        x=w[0][rs].copy();lo=xp.full_like(x,-xp.inf);hi=xp.full_like(x,xp.inf)
        inactive=xp.zeros_like(x,dtype=bool)
        if row.sense=='le':
            f0=(U*k.expit(baseq)*g).sum(1)-rhs;inactive=f0<=0
            lo[:]=0.;x=xp.where(inactive,0.,xp.maximum(x,0.))
        for iteration in range(160):
            if time.monotonic()>=deadline:raise TimeoutError('General bounded rowwise side deadline')
            prob=k.expit(baseq-x[:,None]*g);P=U*prob;f=(P*g).sum(1)-rhs
            derivative=-(P*(1-prob)*g*g).sum(1);done=(xp.abs(f)<=1e-11*k.a[rs])|inactive
            if bool(xp.all(done)):break
            lo=xp.where((f>0)&~done,x,lo);hi=xp.where((f<0)&~done,x,hi)
            trial=x-f/xp.minimum(derivative,-1e-300);safe=xp.isfinite(trial)&(trial>lo)&(trial<hi)
            fallback=xp.where(xp.isfinite(lo)&xp.isfinite(hi),(lo+hi)/2,x+xp.where(f>0,1.,-1.)*xp.maximum(1.,xp.abs(x)))
            if row.sense=='le':fallback=xp.maximum(fallback,0.)
            x=xp.where(done,x,xp.where(safe,trial,fallback))
        else:raise RuntimeError('General bounded rowwise side root failed')
        answer[rs]=x;rr[rs]=P.sum(1);cc+=P.sum(0)
        side_values[rs]=xp.maximum(f,0) if row.sense=='le' else f
        stats.append(dict(iterations=iteration+1,rows=e-s,inactive=int(xp.count_nonzero(inactive))))
    k.primal_screen31=max(float(xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b))))),float(xp.linalg.norm(side_values)/(1+xp.linalg.norm(row.rhs))))
    side.last_root_stats=stats;return [answer]
