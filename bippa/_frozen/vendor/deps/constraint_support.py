"""Bounded side-row adapters, preserving the original KKT and CG rules.

Only the calling process is extended. No shared source files are modified.
The explicit-index evaluator remains the independent tiny-model oracle.
"""
import dependency_paths
import copy, time, types
import numpy as np
from scipy import sparse
from lcot_bench.model import Instance, Cost, Rows, dense
from lcot_bench.literature_instances import p3, p4
import lcot_bench.evaluate as em
import env

original_validate = Instance.validate
explicit_evaluate = env.frozen_evaluate

def validate(pb):
    if not (pb.cap_product and pb.rows):
        return original_validate(pb)
    if len(pb.cap_u) or any(r.sense not in ('eq','le') for r in pb.rows):
        raise ValueError('Evaluation requires product bounds and eq/le rows')
    # Validate both portions using the unchanged schema on shallow copies.
    plain = copy.copy(pb); plain.cap_product = 0.; original_validate(plain)
    bounded = copy.copy(pb); bounded.rows = []; original_validate(bounded)
    return pb

def explicit(pb):
    out=copy.deepcopy(pb);m,n=pb.shape
    out.cap_i=np.repeat(np.arange(m),n);out.cap_j=np.tile(np.arange(n),m)
    out.cap_u=(pb.cap_product*pb.a[:,None]*pb.b).ravel();out.cap_product=0.
    return out.validate()

def s6(n):
    pb=p3(n,1,False);pb.cap_product=2.
    pb.manifest.update(family='S6',combination='S4 exact rowwise balance plus S1 product capacity',
                       witness='a*b.T; strict bounds, relative interior of the equality affine space')
    return pb.validate()

def s5_base(n):
    pb=p4(n,n,1);A=Cost('l1',dict(pb.cost.data))
    A.scale=max(float(A.block(s,min(s+128,n)).max()) for s in range(0,n,128))
    return pb,A

def s5(n,ends):
    pb,A=s5_base(n);lo,hi=ends['c_min'],ends['c_max']
    if not hi>lo:raise ValueError('No certified positive Pareto interval')
    pb.rows=[Rows('cost',{'cost':vars(A)},np.array([(lo+hi)/2]),'le',name='normalized L1 budget')]
    pb.manifest.update(family='S5',combination='S1 capacity plus S3 lexicographic budget rule',
                       endpoints=ends,c1=(lo+hi)/2)
    return pb.validate()

def evaluate_blocks(pb,get_block,alpha,beta,w,reference=None,tol=1e-9):
    """Full original-model streamed evaluation, including side and bound duals."""
    pb.validate();m,n=pb.shape;alpha=np.asarray(alpha);beta=np.asarray(beta)
    assert alpha.shape==(m,) and beta.shape==(n,) and len(w)==len(pb.rows)
    for r,v in zip(pb.rows,w):assert np.shape(v)==r.rhs.shape and np.isfinite(v).all()
    assert np.isfinite(alpha).all() and np.isfinite(beta).all()
    row=np.zeros(m);col=np.zeros(n);side=[np.zeros_like(r.rhs) for r in pb.rows]
    sums=dict(pobj=0.,uz=0.,c2=0.,p2=0.,u2=0.,neg2=0.,sneg2=0.,sign2=0.,cap2=0.,comp2=0.)
    mini=np.inf;compmax=0.;sat=pos=relative=0
    for s in range(0,m,128):
        e=min(s+128,m);P,Z=get_block(s,e);P=dense(P);Z=dense(Z)
        assert P.shape==(e-s,n) and Z.shape==P.shape and np.isfinite(P).all() and np.isfinite(Z).all()
        C=pb.cost.block(s,e);U=pb.cap_product*pb.a[s:e,None]*pb.b
        raw=C+alpha[s:e,None]+beta
        for j,(r,v) in enumerate(zip(pb.rows,w)):
            raw+=r.adjoint_block(v,s,e,n)
            if r.kind=='rowwise':side[j][s:e]=(P@r.data['V']-P.sum(1)[:,None]*r.data['X'][s:e]).ravel()
            elif r.kind=='cost':side[j]+=np.sum(P*Cost(**r.data['cost']).block(s,e))
            elif r.kind=='dense':side[j]+=np.einsum('kij,ij->k',r.data['M'][:,s:e],P)
            else:raise ValueError(r.kind)
        S=raw+Z;res=P-U;row[s:e]=P.sum(1);col+=P.sum(0)
        vals=dict(pobj=np.sum(C*P),uz=np.sum(U*Z),c2=np.sum(C*C),p2=np.sum(P*P),u2=np.sum(U*U),
                  neg2=np.sum(np.minimum(P,0)**2),sneg2=np.sum(np.minimum(S,0)**2),
                  sign2=np.sum(np.minimum(Z,0)**2),cap2=np.sum(np.maximum(res,0)**2),
                  comp2=np.sum((P*S)**2)+np.sum((Z*res)**2))
        for key,v in vals.items():sums[key]+=float(v)
        mini=min(mini,float(S.min()));compmax=max(compmax,float(np.abs(P*S).max()),float(np.abs(Z*res).max()))
        sat+=int(np.count_nonzero(np.abs(res)<=tol));pos+=int(np.count_nonzero(Z>tol))
        relative+=int(np.count_nonzero(np.abs(P/U-1)<=1e-7))
    rm=np.r_[row-pb.a,col-pb.b];emarg=np.linalg.norm(rm)/(1+np.linalg.norm(np.r_[pb.a,pb.b]))
    side2=rhs2=sideinf=0.;dobj=float(-pb.a@alpha-pb.b@beta-sums['uz']);eq=act=positive=0
    for r,v,value in zip(pb.rows,w,side):
        res=value-r.rhs;vio=np.maximum(res,0) if r.sense=='le' else res
        side2+=np.sum(vio*vio);rhs2+=np.sum(r.rhs*r.rhs);sideinf=max(sideinf,float(np.max(np.abs(vio))))
        dobj-=float(r.rhs@v)
        if r.sense=='le':
            sums['sign2']+=float(np.sum(np.minimum(v,0)**2));sums['comp2']+=float(np.sum((v*res)**2))
            compmax=max(compmax,float(np.max(np.abs(v*res))));act+=int(np.sum(np.abs(res)<=tol));positive+=int(np.sum(v>tol))
        else:eq+=len(r.rhs)
    es=np.sqrt(side2)/(1+np.sqrt(rhs2));ec=np.sqrt(sums['cap2'])/(1+np.sqrt(sums['u2']))
    ep=max(emarg,es,ec,np.sqrt(sums['neg2'])/(1+np.sqrt(sums['p2'])))
    ed=max(np.sqrt(sums['sneg2']),np.sqrt(sums['sign2']))/(1+np.sqrt(sums['c2']))
    po=sums['pobj'];eg=abs(po-dobj)/(1+abs(po)+abs(dobj))
    return dict(pobj=po,dobj=dobj,eta_p=float(ep),eta_d=float(ed),eta_g=eg,eta_max=float(max(ep,ed,eg)),
        eta_marg=float(emarg),eta_side=float(es),eta_cap=float(ec),min_full_reduced_cost=mini,
        dual_sign_violation=float(np.sqrt(sums['sign2'])),complementarity_l2=float(np.sqrt(sums['comp2'])),complementarity_max=compmax,
        primal_marginal_violation_linf=float(np.max(np.abs(rm))),primal_side_violation_linf=sideinf,
        relative_objective_error=None if reference is None else abs(po-reference)/max(abs(reference),1e-12),
        scale_aware_saturated_bounds=relative,saturated_bounds=sat,positive_bound_multipliers=pos,
        bindingness=dict(imposed_side_rows=sum(len(r.rhs) for r in pb.rows),equality_rows=eq,
            saturated_inequalities=act,positive_inequality_multipliers=positive,imposed_bounds=m*n,
            saturated_bounds=sat,positive_bound_multipliers=pos),
        evaluator='Streamed original-model evaluation with product bounds and side rows')

def evaluate(pb,p,alpha,beta,w,z=None,lambdas=None,reference=None,block_size=128,tol=1e-9):
    if not pb.cap_product:return explicit_evaluate(pb,p,alpha,beta,w,z,lambdas,reference,block_size,tol)
    return evaluate_blocks(pb,lambda s,e:(p[s:e],z[s:e]),alpha,beta,w,reference,tol)

Instance.validate=validate
em.evaluate=evaluate
env.frozen_evaluate=evaluate

def install_lp():
    import stage2.lp as lp
    orig_assemble,orig_decode=lp.assemble,lp.decode
    def assemble(pb,*args,**kwargs):
        if pb.cap_product and pb.rows:
            kwargs['density']=False;d=orig_assemble(pb,*args,**kwargs);m,n=pb.shape;N=m*n
            weights=(pb.a[:,None]*pb.b).ravel();scale=N*weights
            row_scale=np.r_[N*pb.a,N*pb.b,np.ones(sum(len(r.rhs) for r in pb.rows))]
            A=d['A'].multiply(scale[None,:]).tocsr()
            A=sparse.diags(1/row_scale)@A
            rhs=d['rhs']/row_scale
            keep=np.arange(A.shape[0])!=m+n-1
            d.update(A=A[keep].tocsr(),rhs=rhs[keep],eq=d['eq'][keep],
                tags=[tag for tag,take in zip(d['tags'],keep) if take],
                c=d['c']*scale,ub=np.full(N,pb.cap_product),density_weights=weights,
                row_dual_scale=row_scale[keep])
            return d
        return orig_assemble(pb,*args,**kwargs)
    def decode(pb,d,x,pi,rc):
        c=orig_decode(pb,d,x,pi,rc)
        if pb.cap_product and pb.rows:
            for s in range(0,len(pb.a),128):
                e=min(s+128,len(pb.a));raw=pb.cost.block(s,e)+c['alpha'][s:e,None]+c['beta']
                for row,w in zip(pb.rows,c['w']):raw+=row.adjoint_block(w,s,e,len(pb.b))
                c['z'][s:e]=np.maximum(-raw,0)
        return c
    lp.assemble,lp.decode=assemble,decode

def install_vector():
    import vector as v
    old_init,old_block,old_side=v.Kernel.__init__,v.Kernel.side_block,v.Side.solve
    def init(k,pb,gpu,cfg):
        # Kernel storage is unchanged; only the side-cost interpretation expands.
        proxy=copy.copy(pb);proxy.rows=copy.deepcopy(pb.rows)
        for r in proxy.rows:
            if r.kind=='cost' and r.data['cost']['kind']=='l1':r.data['cost']['kind']='sqeuclidean'
        old_init(k,proxy,gpu,cfg);k.pb=pb
        for row,original in zip(k.rows,pb.rows):
            row.cost_kind=original.data['cost']['kind'] if original.kind=='cost' else None
    def side_block(k,j,rs,cs):
        row=k.rows[j]
        if row.kind=='cost' and row.cost_kind=='l1':
            if hasattr(k,'budget_matrix31'):return k.budget_matrix31[rs][:,cs]
            return k.xp.abs(row.data['x'][rs,None,:]-row.data['y'][None,cs,:]).sum(2)/row.cost_scale
        return old_block(k,j,rs,cs)
    def side_solve(side,base,w,deadline):
        k=side.k;xp=k.xp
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
                if it%3==2:ok=xp.zeros_like(ok)
                x=xp.where(ok,trial,fallback);f,der=values(x)
            else:raise RuntimeError('Cached bounded budget did not converge')
            side.last_root_stats=[dict(iterations=it+1,cache='fixed base log-kernel and L1 coefficients')]
            return [x]
        if not (k.finite and side.rows and side.rows[0].kind=='rowwise'):return old_side(side,base,w,deadline)
        assert len(side.rows)==1;row=side.rows[0]
        assert row.sense=='eq' and bool(xp.all(row.rhs==0))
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
                if it%3==2:ok=xp.zeros_like(ok)
                x=xp.where(done,x,xp.where(ok,trial,fallback))
            else:raise RuntimeError('Bounded rowwise side did not converge')
            ans[rs]=x;stats.append(dict(iterations=it+1,rows=e-s))
            rr[rs]=P.sum(1);cc+=P.sum(0);side_values[rs]=f
        k.primal_screen31=max(float(xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b))))),float(xp.linalg.norm(side_values)/(1+xp.linalg.norm(row.rhs))))
        side.last_root_stats=stats;return [ans]
    v.Kernel.__init__=init;v.Kernel.side_block=side_block;v.Side.solve=side_solve
    # Existing implicit GPU descriptors otherwise silently assume squared cost.
    import implicit
    implicit.DEVICE=implicit.DEVICE.replace('if(side==1){for', 'if(side==1||side==3){for').replace('M+=v*v;', 'M+=(side==3?fabs(v):v*v);').replace('(side==1?sw[0]', '((side==1||side==3)?sw[0]')
    old_args=implicit.arguments
    def arguments(k,state):
        args=list(old_args(k,state))
        if k.rows and getattr(k.rows[0],'cost_kind',None)=='l1':args[11]=np.int32(3)
        return tuple(args)
    implicit.arguments=arguments
    return v

install_lp()
