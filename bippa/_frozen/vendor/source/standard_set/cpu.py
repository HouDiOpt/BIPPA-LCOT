"""Contiguous bounded-root reductions with reusable single-thread CPU buffers."""
import time
import numpy as np

def project(k,q,U,target,initial,axis,deadline):
    Q=np.ascontiguousarray(q if axis==1 else q.T)
    UU=np.ascontiguousarray(U if axis==1 else U.T)
    if not hasattr(k,'cpu_root_workspace'):k.cpu_root_workspace={}
    shape=Q.shape
    if shape not in k.cpu_root_workspace:
        k.cpu_root_workspace[shape]={name:np.empty(shape) for name in ('z','E','p','weight','tmp','take')}
    work=k.cpu_root_workspace[shape];z=work['z'];E=work['E']
    ratio=target/UU.sum(1);center=np.log(ratio)-np.log1p(-ratio)
    lo=center-Q.max(1);hi=center-Q.min(1);v=np.clip(initial,lo,hi);v0=v.copy()
    np.add(Q,v0[:,None],out=z);np.clip(z,-746.,680.,out=E);np.exp(E,out=E);E[z<-746.]=0.
    active=np.ones(len(v),dtype=bool)
    for it in range(180):
        if time.monotonic()>=deadline:raise TimeoutError('CPU buffered root deadline')
        idx=np.flatnonzero(active);n=len(idx)
        if not n:break
        p=work['p'][:n];weight=work['weight'][:n];tmp=work['tmp'][:n];take=work['take'][:n]
        diff=v[idx]-v0[idx];np.take(z,idx,axis=0,out=take)
        safe=(take>=-726.)&(take<=680.)&(np.abs(diff[:,None])<=20.)
        np.take(E,idx,axis=0,out=p);np.multiply(p,np.exp(np.clip(diff,-20.,20.))[:,None],out=p)
        np.add(p,1.,out=tmp);np.divide(p,tmp,out=p)
        if not safe.all():
            np.take(Q,idx,axis=0,out=take);np.add(take,v[idx,None],out=take)
            k.expit(take,out=take);np.copyto(p,take,where=~safe)
        np.take(UU,idx,axis=0,out=weight);np.multiply(weight,p,out=weight)
        f=weight.sum(1)-target[idx];done=np.abs(f)<=k.root_tol*target[idx]
        active[idx[done]]=False;k.root_steps+=n
        lo[idx]=np.where(f<0,v[idx],lo[idx]);hi[idx]=np.where(f>0,v[idx],hi[idx])
        np.subtract(1.,p,out=tmp);np.multiply(weight,tmp,out=tmp)
        trial=v[idx]-f/np.maximum(tmp.sum(1),1e-300)
        good=(trial>lo[idx])&(trial<hi[idx])&np.isfinite(trial)
        if it%3==2:good[:]=False
        v[idx]=np.where(done,v[idx],np.where(good,trial,(lo[idx]+hi[idx])*.5))
    if active.any():raise RuntimeError('CPU buffered root failed')
    return v

def anchor_block(anchor,rs,cs):
    k=anchor.k;cost=k.pb.cost
    if not hasattr(anchor,'features_cpu23'):
        def features(coords,ids,weights):
            x=np.asarray(coords)[ids];lo=x.min(1);hi=x.max(1)
            return lo,hi,(weights[:,:,None]*(x==lo[:,None,:])).sum(1),(weights[:,:,None]*x).sum(1),(weights[:,:,None]*x*x).sum(1)
        anchor.features_cpu23=(features(cost.data['x'],anchor.ia,anchor.wa),features(cost.data['y'],anchor.ib,anchor.wb))
    F,G=anchor.features_cpu23;ar=anchor.ga[rs];bc=anchor.gb[cs]
    compressed=k.cfg.get('cpu_anchor_unique23',False)
    if compressed:
        ar,ir=np.unique(ar,return_inverse=True);bc,ic=np.unique(bc,return_inverse=True)
    xl,xh,px,xmean,xsq=(x[ar,None,:] for x in F);yl,yh,py,ymean,ysq=(x[None,bc,:] for x in G)
    sq=(xsq+ysq-2*xmean*ymean).sum(2)
    C=sq if cost.kind=='sqeuclidean' else (px*py*np.abs(xl-yl)+px*(1-py)*np.abs(xl-yh)+(1-px)*py*np.abs(xh-yl)+(1-px)*(1-py)*np.abs(xh-yh)).sum(2)
    st=anchor.state
    out=st.la[ar,None]+st.lb[None,bc]-st.T*C/(k.scale*anchor.scale*cost.scale)
    if st.sw:out+=st.sw[0][0]*sq
    return out[ir[:,None],ic[None,:]] if compressed else out
