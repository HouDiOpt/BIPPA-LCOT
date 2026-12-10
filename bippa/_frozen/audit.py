"""Independent FP64 device evaluator from original problem data and returned P.

No engine residual/cache is read by evaluate_device. Point construction is timed
as part of the excluded audit, and CPU-oracle validation is performed separately.
"""
import numpy as np

def device_point(pb,en,route):
    if getattr(en,'ot_grid',False):return en.device_point()     # BIPPA-2D
    import cupy as cp
    m,n=pb.shape;P=cp.empty(pb.shape);Z=cp.empty(pb.shape) if pb.cap_product else cp.zeros(0)
    if route=='vector':
        a=en.a*en.objective_scale;b=en.b*en.objective_scale;w=[v*en.objective_scale for v in en.w]
        for s in range(0,m,128):
            e=min(s+128,m);rs=slice(s,e);P[rs]=en.k.recover(en.k.qblock(en.q,rs,slice(None)),rs,slice(None))
    else:
        from runtime import canonical
        _,_,ia,ib=canonical(pb,en.L)
        la=en.la.ravel()[cp.asarray(ia)];lb=en.lb.ravel()[cp.asarray(ib)]
        x=cp.asarray(pb.cost.data['x']);y=cp.asarray(pb.cost.data['y'])
        a=en.alpha.ravel()[cp.asarray(ia)]*en.scale;b=en.beta.ravel()[cp.asarray(ib)]*en.scale;w=[cp.asarray([en.w*en.scale])]
        for s in range(0,m,128):
            e=min(s+128,m);delta=x[s:e,None]-y[None,:]
            P[s:e]=cp.exp(la[s:e,None]+lb[None,:]-en.t1*cp.abs(delta).sum(2)-en.t2*(delta*delta).sum(2))
    # Canonical upper multiplier for the returned duals, using original costs.
    point=dict(P=P,z=Z,alpha=a,beta=b,w=w,lambdas=cp.zeros(len(w)))
    if pb.cap_product:
        C=cost_function(pb.cost);side=[side_function(r) for r in pb.rows]
        for s in range(0,m,128):
            e=min(s+128,m);raw=C(s,e)+a[s:e,None]+b
            for r,v,fn in zip(pb.rows,w,side):raw+=fn(s,e)*(v[s:e,None] if r.kind=='rowwise' else v[0])
            Z[s:e]=cp.maximum(-raw,0)
    return point

def cost_function(cost):
    import cupy as cp
    if cost.kind in ('sqeuclidean','l1'):
        x,y=cp.asarray(cost.data['x']),cp.asarray(cost.data['y']);scale=cost.data.get('multiplier',1.)/cost.scale
        def block(s,e):
            delta=x[s:e,None,:]-y[None,:,:]
            return (cp.abs(delta).sum(2) if cost.kind=='l1' else (delta*delta).sum(2))*scale
        return block
    return lambda s,e:cp.asarray(cost.block(s,e))

def side_function(row):
    import cupy as cp
    from lcot_bench.model import Cost
    if row.kind=='cost':return cost_function(Cost(**row.data['cost']))
    if row.kind=='rowwise':
        assert np.all(row.data['X']==0) and row.data['V'].shape[1]==1
        v=cp.asarray(row.data['V'][:,0]);return lambda s,e:v[None,:]
    if row.kind=='dense':
        M=cp.asarray(row.data['M'][0]);return lambda s,e:M[s:e]
    raise ValueError(row.kind)

def evaluate_device(pb,p,reference=None):
    import cupy as cp
    m,n=pb.shape;a,b=cp.asarray(pb.a),cp.asarray(pb.b);C=cost_function(pb.cost)
    row=cp.zeros(m);col=cp.zeros(n);side=[cp.zeros(r.rhs.shape) for r in pb.rows];fns=[side_function(r) for r in pb.rows]
    sums=cp.zeros(11);minimum=cp.asarray(cp.inf);compmax=cp.asarray(0.)
    for s in range(0,m,128):
        e=min(s+128,m);P=p['P'][s:e];cost=C(s,e);Z=p['z'][s:e] if pb.cap_product else cp.asarray(0.)
        U=pb.cap_product*a[s:e,None]*b if pb.cap_product else cp.asarray(0.)
        raw=cost+p['alpha'][s:e,None]+p['beta']
        for i,(r,w,fn) in enumerate(zip(pb.rows,p['w'],fns)):
            M=fn(s,e);raw+=M*(w[s:e,None] if r.kind=='rowwise' else w[0])
            if r.kind=='rowwise':side[i][s:e]=(P*M).sum(1)
            else:side[i]+=(P*M).sum()
        S=raw+Z;delta=P-U;ps=P*S;uz=Z*delta;row[s:e]=P.sum(1);col+=P.sum(0)
        sums+=cp.stack([(cost*P).sum(),(U*Z).sum(),(cost*cost).sum(),(P*P).sum(),(U*U).sum(),
            (cp.minimum(P,0)**2).sum(),(cp.minimum(S,0)**2).sum(),(cp.minimum(Z,0)**2).sum(),
            (cp.maximum(delta,0)**2).sum() if pb.cap_product else cp.asarray(0.),(ps*ps).sum()+(uz*uz).sum(),cp.asarray(0.)])
        minimum=cp.minimum(minimum,S.min());compmax=cp.maximum(compmax,cp.maximum(cp.abs(ps).max(),cp.abs(uz).max()))
    rm=cp.concatenate((row-a,col-b));em=cp.linalg.norm(rm)/(1+cp.linalg.norm(cp.concatenate((a,b))))
    dobj=-a@p['alpha']-b@p['beta']-sums[1];side2=cp.asarray(0.);rhs2=cp.asarray(0.);sideinf=cp.asarray(0.)
    for r,w,value in zip(pb.rows,p['w'],side):
        rhs=cp.asarray(r.rhs);res=value-rhs;vio=cp.maximum(res,0) if r.sense=='le' else res
        side2+=(vio*vio).sum();rhs2+=(rhs*rhs).sum();sideinf=cp.maximum(sideinf,cp.abs(vio).max());dobj-=rhs@w
        if r.sense=='le':
            sums[7]+=(cp.minimum(w,0)**2).sum();sums[9]+=((w*res)**2).sum();compmax=cp.maximum(compmax,cp.abs(w*res).max())
    es=cp.sqrt(side2)/(1+cp.sqrt(rhs2));ec=cp.sqrt(sums[8])/(1+cp.sqrt(sums[4]))
    ep=cp.maximum(cp.maximum(em,es),cp.maximum(ec,cp.sqrt(sums[5])/(1+cp.sqrt(sums[3]))))
    ed=cp.maximum(cp.sqrt(sums[6]),cp.sqrt(sums[7]))/(1+cp.sqrt(sums[2]));po=sums[0];eg=cp.abs(po-dobj)/(1+cp.abs(po)+cp.abs(dobj))
    values=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,eta_max=cp.maximum(ep,cp.maximum(ed,eg)),
        eta_marg=em,eta_side=es,eta_cap=ec,min_full_reduced_cost=minimum,dual_sign_violation=cp.sqrt(sums[7]),
        complementarity_l2=cp.sqrt(sums[9]),complementarity_max=compmax,primal_marginal_violation_linf=cp.abs(rm).max(),primal_side_violation_linf=sideinf)
    host=cp.asnumpy(cp.stack(list(values.values())));assert np.isfinite(host).all()
    result=dict(zip(values,map(float,host)));result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
    result['evaluator']='independent original-data FP64 GPU audit';return result

def _finish(pb,c,sums,rowh,colh,sideh,mini,compmax,sat,pos,relative,tol,reference,evaluator):
    """Host tail of constraint_support.evaluate_blocks (marginals, side rows, eta), unchanged."""
    m,n=pb.shape
    rm=np.r_[rowh-pb.a,colh-pb.b];emarg=np.linalg.norm(rm)/(1+np.linalg.norm(np.r_[pb.a,pb.b]))
    side2=rhs2=sideinf=0.;dobj=float(-pb.a@c['alpha']-pb.b@c['beta']-sums['uz']);eq=act=positive=0
    for r,v,value in zip(pb.rows,c['w'],sideh):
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
        evaluator=evaluator)

def evaluate_original_device(pb,point,reference=None,tol=1e-9,rows=512):
    """capacity OT (product bounds, no side rows): the benchmark's original-model FP64
    evaluation on the device. The bound dual is Theta = max(-S,0)
    on every entry, S = C + alpha + beta, then the evaluate_blocks quantities and eta formulas.
    point: alpha, beta and either P (dense, host or device) or the packed certificate (bits, keys, values).
    Returns the evaluate_blocks dictionary (host floats)."""
    import cupy as cp
    from device_pricing import unpack
    assert pb.cap_product and not pb.rows,'evaluate_original_device is for capacity OT only'
    m,n=pb.shape;a,b=cp.asarray(pb.a),cp.asarray(pb.b)
    alpha=np.asarray(point['alpha'] if not isinstance(point['alpha'],cp.ndarray) else cp.asnumpy(point['alpha']),np.float64)
    beta=np.asarray(point['beta'] if not isinstance(point['beta'],cp.ndarray) else cp.asnumpy(point['beta']),np.float64)
    assert alpha.shape==(m,) and beta.shape==(n,) and np.isfinite(alpha).all() and np.isfinite(beta).all()
    da,db=cp.asarray(alpha),cp.asarray(beta);C=cost_function(pb.cost)
    packed='P' not in point
    if packed:
        bits=cp.asarray(point['bits']);order=np.argsort(point['keys'],kind='stable')
        skeys=np.asarray(point['keys'])[order];svalues=np.asarray(point['values'])[order]
    row=cp.zeros(m);col=cp.zeros(n);sums=cp.zeros(10);mini=cp.asarray(cp.inf);compmax=cp.asarray(0.);counts=cp.zeros(3,dtype=cp.int64)
    for s in range(0,m,rows):
        e=min(s+rows,m);U=pb.cap_product*a[s:e,None]*b
        if packed:
            P=U*unpack(bits[s:e],np.int64(n),np.int64(bits.shape[1]),size=(e-s)*n).reshape(e-s,n)
            lo,hi=np.searchsorted(skeys,[s*n,e*n]);P.ravel()[cp.asarray(skeys[lo:hi]-s*n)]=cp.asarray(svalues[lo:hi])
        else:P=cp.asarray(point['P'][s:e],dtype=cp.float64)
        cost=C(s,e);raw=cost+da[s:e,None]+db;Z=cp.maximum(-raw,0.)
        S=raw+Z;res=P-U;row[s:e]=P.sum(1);col+=P.sum(0);ps=P*S;zr=Z*res
        sums+=cp.stack([(cost*P).sum(),(U*Z).sum(),(cost*cost).sum(),(P*P).sum(),(U*U).sum(),(cp.minimum(P,0)**2).sum(),
            (cp.minimum(S,0)**2).sum(),(cp.minimum(Z,0)**2).sum(),(cp.maximum(res,0)**2).sum(),(ps*ps).sum()+(zr*zr).sum()])
        mini=cp.minimum(mini,S.min());compmax=cp.maximum(compmax,cp.maximum(cp.abs(ps).max(),cp.abs(zr).max()))
        counts+=cp.stack([cp.count_nonzero(cp.abs(res)<=tol),cp.count_nonzero(Z>tol),cp.count_nonzero(cp.abs(P/U-1)<=1e-7)])
        assert bool(cp.isfinite(P).all())
    host=cp.asnumpy(sums);rowh=cp.asnumpy(row);colh=cp.asnumpy(col)
    sums=dict(zip(('pobj','uz','c2','p2','u2','neg2','sneg2','sign2','cap2','comp2'),map(float,host)))
    sat,pos,relative=map(int,cp.asnumpy(counts))
    return _finish(pb,dict(alpha=alpha,beta=beta,w=[]),sums,rowh,colh,[],float(mini),float(compmax),sat,pos,relative,tol,reference,
        'benchmark original-model FP64 evaluation on the device (Theta = max(-S,0) on all entries)')

def evaluate_original_host(pb,point,reference=None,tol=1e-9):
    """capacity OT, CPU: the benchmark's original-model evaluation (Theta = max(-S,0) on every
    entry, then constraint_support.evaluate_blocks) in one pass. The benchmark computes S once for Theta and again inside
    evaluate_blocks; here it is computed once with the same tiles and operations, so the result is bitwise identical.
    point: alpha, beta and either P (dense) or the packed certificate (bits, keys, values)."""
    assert pb.cap_product and not pb.rows,'evaluate_original_host is for capacity OT only'
    m,n=pb.shape;alpha=np.asarray(point['alpha'],np.float64);beta=np.asarray(point['beta'],np.float64)
    assert alpha.shape==(m,) and beta.shape==(n,) and np.isfinite(alpha).all() and np.isfinite(beta).all()
    packed='P' not in point
    if packed:keys,values=np.asarray(point['keys']),np.asarray(point['values'])
    row=np.zeros(m);col=np.zeros(n)
    sums=dict(pobj=0.,uz=0.,c2=0.,p2=0.,u2=0.,neg2=0.,sneg2=0.,sign2=0.,cap2=0.,comp2=0.)
    mini=np.inf;compmax=0.;sat=pos=relative=0
    for s in range(0,m,128):
        e=min(s+128,m);U=pb.cap_product*pb.a[s:e,None]*pb.b
        if packed:
            P=pb.cap_product*pb.a[s:e,None]*pb.b*np.unpackbits(point['bits'][s:e],axis=1,count=n,bitorder='little')
            take=(keys>=s*n)&(keys<e*n);P.ravel()[keys[take]-s*n]=values[take]
        else:P=np.asarray(point['P'][s:e],dtype=np.float64)
        C=pb.cost.block(s,e);raw=C+alpha[s:e,None]+beta[None,:];Z=np.maximum(-raw,0.0)
        assert np.isfinite(P).all() and np.isfinite(Z).all()
        S=raw+Z;res=P-U;row[s:e]=P.sum(1);col+=P.sum(0)
        vals=dict(pobj=np.sum(C*P),uz=np.sum(U*Z),c2=np.sum(C*C),p2=np.sum(P*P),u2=np.sum(U*U),
                  neg2=np.sum(np.minimum(P,0)**2),sneg2=np.sum(np.minimum(S,0)**2),
                  sign2=np.sum(np.minimum(Z,0)**2),cap2=np.sum(np.maximum(res,0)**2),
                  comp2=np.sum((P*S)**2)+np.sum((Z*res)**2))
        for key,v in vals.items():sums[key]+=float(v)
        mini=min(mini,float(S.min()));compmax=max(compmax,float(np.abs(P*S).max()),float(np.abs(Z*res).max()))
        sat+=int(np.count_nonzero(np.abs(res)<=tol));pos+=int(np.count_nonzero(Z>tol))
        relative+=int(np.count_nonzero(np.abs(P/U-1)<=1e-7))
    return _finish(pb,dict(alpha=alpha,beta=beta,w=[]),sums,row,col,[],mini,compmax,sat,pos,relative,tol,reference,
        'benchmark original-model FP64 evaluation, one pass (Theta = max(-S,0) on all entries)')
