"""Implicit mirror coordinates for the mirror updates. Only C is a persistent dense array.

q = la + lb + A*sw - T*C + a fixed implicit coarse anchor. The anchor is
necessary for the frozen I3 initializer; dropping it changes the algorithm.
All other dense allocations are bounded row/column scratch blocks.
"""
from env import *
from unified_rule import Rule
import time,types,copy
import numpy as np


class State:
    def __init__(self,la,lb,sw,T=0.,anchor=None):
        self.la=la;self.lb=lb;self.sw=sw;self.T=T;self.anchor=anchor
    def shifted(self,a=None,b=None,w=None,T=None):
        return State(self.la if a is None else self.la+a,self.lb if b is None else self.lb+b,
            self.sw if w is None else [x+y for x,y in zip(self.sw,w)],self.T if T is None else T,self.anchor)


class Kernel:
    def __init__(self,pb,gpu,cfg):
        if gpu:
            import cupy as xp
            from cupyx.scipy.special import expit,logsumexp
        else:
            xp=np
            from scipy.special import expit,logsumexp
        self.pb=pb;self.gpu=gpu;self.xp=xp;self.expit=expit;self.logsumexp=logsumexp;self.cfg=cfg
        self.m,self.n=pb.shape;self.a=xp.asarray(pb.a);self.b=xp.asarray(pb.b)
        self.capacity=pb.cap_product or np.inf;self.finite=bool(pb.cap_product)
        self.root_tol=2e-10;self.root_steps=0;self.block=cfg.get('vector_block',512 if gpu and cfg.get('port_level',2)>=4 else 128)
        self.C=xp.empty(pb.shape)
        if gpu and cfg.get('port_level',2)>=4 and pb.cost.kind in ('sqeuclidean','l1'):
            from gpu import fill_cost
            fill_cost(self.C,pb.cost)
        else:
            import devgen;devgen.fill(self.C,pb.cost,xp,self.block)   # device generation (bitwise equal)
        self.scale=float(xp.max(xp.abs(self.C)));self.C/=self.scale
        self.rows=[]
        for row in pb.rows:
            rr=types.SimpleNamespace(kind=row.kind,sense=row.sense,rhs=xp.asarray(row.rhs),data={})
            if row.kind=='rowwise':
                assert row.data['V'].shape[1]==1 and np.all(row.data['X']==0)
                rr.data={'V':xp.asarray(row.data['V']),'X':xp.asarray(row.data['X'])}
            elif row.kind=='cost':
                cost=row.data['cost'];assert cost['kind']=='sqeuclidean'
                rr.data={key:xp.asarray(cost['data'][key]) for key in ('x','y')};rr.cost_scale=cost.get('scale',1.)
            elif row.kind=='dense':rr.data={'M':xp.asarray(row.data['M'])}
            else:raise ValueError('Unsupported compact side row '+row.kind)
            self.rows.append(rr)
    def sync(self):
        if self.gpu:self.xp.cuda.get_current_stream().synchronize()
    def host(self,x):return self.xp.asnumpy(x) if self.gpu else np.asarray(x)
    def side_block(self,index,rs,cs):
        row=self.rows[index];xp=self.xp
        if row.kind=='rowwise':return row.data['V'][cs,0][None,:]
        if row.kind=='dense':return row.data['M'][0][rs][:,cs]
        x=row.data['x'][rs];y=row.data['y'][cs]
        return xp.sum((x[:,None,:]-y[None,:,:])**2,axis=2)/row.cost_scale
    def side_coefficient(self,index,v,rs):return v[rs,None] if self.rows[index].kind=='rowwise' else v[0]
    def qblock(self,state,rs,cs):
        out=state.la[rs,None]+state.lb[None,cs]-state.T*self.C[rs,cs]
        if state.anchor is not None:out+=state.anchor.block(rs,cs)
        for j,v in enumerate(state.sw):out+=self.side_coefficient(j,v,rs)*self.side_block(j,rs,cs)
        return out
    def recover(self,q,rs,cs):
        xp=self.xp
        if self.finite:
            U=self.capacity*self.a[rs,None]*self.b[None,cs]
            return U*self.expit(q-xp.log(U))
        return xp.exp(xp.minimum(q,700))
    def project(self,state,target,axis,initial,deadline):
        if self.gpu and self.cfg.get('port_level',2)>=4 and not self.cfg.get('force_fp64_projection23') and not (self.finite and self.cfg.get('bounded_cached23')):
            from gpu import project
            return project(self,state,target,axis,initial,deadline)
        xp=self.xp;size=self.m if axis==1 else self.n;answer=xp.empty(size)
        for s in range(0,size,self.block):
            if time.monotonic()>=deadline:raise TimeoutError('Vector marginal deadline')
            e=min(size,s+self.block);rs=slice(s,e) if axis==1 else slice(None);cs=slice(None) if axis==1 else slice(s,e)
            base=self.qblock(state,rs,cs)
            if not self.finite:
                if not self.gpu and self.cfg.get('port_level',2)>=5 and axis==0:
                    answer[s:e]=xp.log(target[s:e])-self.logsumexp(np.ascontiguousarray(base.T),axis=1)
                else:answer[s:e]=xp.log(target[s:e])-self.logsumexp(base,axis=axis)
                continue
            U=self.capacity*self.a[rs,None]*self.b[None,cs];q=base-xp.log(U)
            if not self.gpu and self.cfg.get('port_level',2)>=5:
                from cpu import project
                answer[s:e]=project(self,q,U,target[s:e],initial[s:e],axis,deadline)
                continue
            if self.cfg.get('port_level',2)>=3:
                from roots import project
                answer[s:e]=project(self,q,U,target[s:e],initial[s:e],axis,deadline)
                continue
            cap=U.sum(axis=axis);ratio=target[s:e]/cap;center=xp.log(ratio)-xp.log1p(-ratio)
            lo=center-xp.max(q,axis=axis);hi=center-xp.min(q,axis=axis)
            v=xp.clip(initial[s:e],lo,hi)
            for it in range(180):
                if time.monotonic()>=deadline:raise TimeoutError('Vector bounded root deadline')
                vv=v[:,None] if axis==1 else v[None,:]
                p=self.expit(q+vv);weighted=U*p;f=weighted.sum(axis=axis)-target[s:e]
                self.root_steps+=1
                if float(xp.max(xp.abs(f)/target[s:e]))<=self.root_tol:break
                lo=xp.where(f<0,v,lo);hi=xp.where(f>0,v,hi)
                der=(weighted*(1-p)).sum(axis=axis)
                trial=v-f/xp.maximum(der,1e-300);safe=(trial>lo)&(trial<hi)&xp.isfinite(trial)
                if it%3==2:safe=xp.zeros_like(safe)
                new=xp.where(safe,trial,(lo+hi)*.5)
                v=xp.where(xp.abs(f)<=self.root_tol*target[s:e],v,new)
            else:raise RuntimeError('Vector marginal did not converge')
            answer[s:e]=v
        return answer
    def stats(self,state,moments=False):
        xp=self.xp;row=xp.empty(self.m);col=xp.zeros(self.n);side=[xp.zeros_like(r.rhs) for r in self.rows]
        first=xp.zeros(self.n);second=xp.zeros(())
        for s in range(0,self.m,self.block):
            rs=slice(s,min(s+self.block,self.m));cs=slice(None)
            P=self.recover(self.qblock(state,rs,cs),rs,cs);row[rs]=P.sum(1);col+=P.sum(0)
            for j,r in enumerate(self.rows):
                M=self.side_block(j,rs,cs)
                if r.kind=='rowwise':side[j][rs]=(P*M).sum(1)
                else:side[j]+=xp.sum(P*M)
                if moments:
                    W=P*(1-P/(self.capacity*self.a[rs,None]*self.b[None,:])) if self.finite else P
                    first+=(W*M).sum(0);second+=xp.sum(W*M*M)
        return row,col,side,first,second


class Side:
    def __init__(self,k):self.k=k;self.rows=k.rows;self.last_root_stats=[]
    def solve(self,base,w,deadline):
        k=self.k;xp=k.xp;answer=[v.copy() for v in w]
        for j,row in enumerate(self.rows):
            assert len(self.rows)==1
            if row.kind=='rowwise':
                assert not k.finite and row.sense=='eq' and bool(xp.all(row.rhs==0))
                v=row.data['V'][:,0];c=float(xp.max(xp.abs(v)))
                assert bool(xp.all((v==0)|(v==c)|(v==-c)))
                result=xp.empty(k.m)
                for s in range(0,k.m,k.block):
                    rs=slice(s,min(s+k.block,k.m));q=k.qblock(base,rs,slice(None))
                    pos=k.logsumexp(xp.where(v[None,:]==c,q,-xp.inf),axis=1)
                    neg=k.logsumexp(xp.where(v[None,:]==-c,q,-xp.inf),axis=1)
                    result[rs]=(pos-neg)/(2*c)
                answer[j]=result;continue
            def values(v):
                st=base.shifted(w=[-v]);f=xp.zeros(1);der=xp.zeros(1)
                for s in range(0,k.m,k.block):
                    rs=slice(s,min(s+k.block,k.m));cs=slice(None)
                    P=k.recover(k.qblock(st,rs,cs),rs,cs);M=k.side_block(j,rs,cs)
                    W=P*(1-P/(k.capacity*k.a[rs,None]*k.b[None,:])) if k.finite else P
                    f+=xp.sum(P*M);der-=xp.sum(W*M*M)
                return f-row.rhs,der
            v=answer[j].copy();lo=xp.full_like(v,-xp.inf);hi=xp.full_like(v,xp.inf)
            inactive=xp.zeros_like(v,dtype=bool)
            if row.sense=='le':inactive=values(xp.zeros_like(v))[0]<=0;lo[:]=0;v=xp.maximum(v,0)
            f,der=values(v)
            for it in range(100):
                if time.monotonic()>=deadline:raise TimeoutError('Vector side deadline')
                done=(xp.abs(f)<=1e-11)|inactive
                if bool(xp.all(done)):break
                lo=xp.where((f>0)&~done,v,lo);hi=xp.where((f<0)&~done,v,hi)
                trial=v-f/xp.minimum(der,-1e-300);safe=xp.isfinite(trial)&(trial>lo)&(trial<hi)
                fallback=xp.where(xp.isfinite(lo)&xp.isfinite(hi),(lo+hi)/2,v+xp.where(f>0,1.,-1.)*xp.maximum(1.,xp.abs(v)))
                if row.sense=='le':fallback=xp.maximum(fallback,0)
                v=xp.where(done,v,xp.where(safe,trial,fallback));f,der=values(v)
            if float(xp.max(xp.where(inactive,0,xp.abs(f))))>1e-9:raise RuntimeError('Vector side root failed')
            answer[j]=xp.where(inactive,0,v)
        return answer
    def conditional(self,base,w,b,deadline,tol,limit):
        k=self.k;xp=k.xp;assert len(self.rows)==1 and self.rows[0].kind!='rowwise' and not k.finite
        row=self.rows[0];v=w[0].copy();le=row.sense=='le';rhs=row.rhs
        if le:v=xp.maximum(v,0)
        def at(v,b):
            st=base.shifted(w=[-v]);b=-k.project(st,k.b,0,-b,deadline);st=st.shifted(b=-b)
            rr,cc,ss,first,second=k.stats(st,True)
            return float(cc.sum()+k.b@b+rhs@v),rhs-ss[0],st,b,cc,first,second
        val,g,q,b,col,first,second=at(v,b)
        for it in range(limit):
            projected=v-xp.maximum(v-g,0) if le else g
            if float(xp.max(xp.abs(projected)))<=tol:break
            if time.monotonic()>=deadline:raise TimeoutError('Vector conditional Newton deadline')
            H=second-xp.sum(first*first/xp.maximum(col,1e-300))+1e-14
            active=le and bool((v<=1e-14)&(g>0));direction=xp.zeros_like(g) if active else -g/H
            step=1.
            for ls in range(30):
                vn=xp.maximum(v+step*direction,0) if le else v+step*direction
                nv,ng,nq,nb,ncol,nfirst,nsecond=at(vn,b)
                if nv<=val+1e-4*float(g@(vn-v))+1e-14:
                    v,val,g,q,b,col,first,second=vn,nv,ng,nq,nb,ncol,nfirst,nsecond;break
                step*=.5
            else:break
        return q,b,[v],it+1


class Vector(Rule):
    vector_state=True
    def __init__(self,pb,gpu,cfg):
        self.cfg=cfg;self.k=k=Kernel(pb,gpu,cfg);xp=k.xp;self.side=Side(k)
        self.objective_scale=k.scale;self.a=xp.zeros(k.m);self.b=xp.zeros(k.n)
        self.w=[xp.zeros_like(r.rhs) for r in k.rows]
        self.q=State(xp.log(k.a)-(np.log1p(-1/k.capacity) if k.finite else 0.),xp.log(k.b),[xp.zeros_like(v) for v in self.w])
        self.zb=xp.zeros(k.n);self.zw=[xp.zeros_like(v) for v in self.w]
        self.rho=self.eps=cfg['beta0'];self.s=cfg['relaxation'];self.it=0;self.meta={}
        self.inner_cap=cfg['K_max'];self.last_pair=(1.,1.);self.history=[]
        self.newton_warm=False;self.v=xp.zeros(k.n+sum(len(r.rhs) for r in k.rows))
    def residual(self,state,w,include_rows):
        k=self.k;xp=k.xp;rr,cc,ss,_,_=k.stats(state)
        r=xp.concatenate((rr-k.a,cc-k.b)) if include_rows else cc-k.b
        rhs=xp.concatenate((k.a,k.b)) if include_rows else k.b
        marginal=float(xp.linalg.norm(r)/(1+xp.linalg.norm(rhs)));side2=rhs2=prim2=0.
        for row,val,v in zip(k.rows,ss,w):
            g=row.rhs-val;res=v-xp.maximum(v-g,0) if row.sense=='le' else g
            side2+=float(xp.sum(res*res));rhs2+=float(xp.sum(row.rhs**2))
            vio=xp.maximum(-g,0) if row.sense=='le' else g;prim2+=float(xp.sum(vio*vio))
        self.level1_primal_lower_bound=max(float(xp.linalg.norm(r)/(1+xp.sqrt(xp.sum(k.a*k.a)+xp.sum(k.b*k.b)))),np.sqrt(prim2)/(1+np.sqrt(rhs2)))
        return max(marginal,np.sqrt(side2)/(1+np.sqrt(rhs2)))
    def step(self,deadline):
        k=self.k;xp=k.xp;limit=self.inner_budget();target=self.cfg['theta']*max(self.last_pair)
        target=min(target,self.cfg.get('inner_accuracy_cap23',float('inf')))
        if self.cfg['method'].startswith('M4'):
            rho=self.rho;newT=self.q.T+1/rho
            base=self.q.shifted(b=-self.zb/rho,w=[-v/rho for v in self.zw],T=newT)
            a=self.a/rho;b=self.b/rho
            for it in range(limit):
                b=-k.project(base.shifted(a=-a),k.b,0,-b,deadline)
                a=-k.project(base.shifted(b=-b),k.a,1,-a,deadline)
                qx=base.shifted(a=-a,b=-b)
                if (it+1)%5 and it+1<limit:continue
                rr,cc,_,_,_=k.stats(qx)
                res=float(xp.linalg.norm(xp.concatenate((rr-k.a,cc-k.b)))/(1+xp.linalg.norm(xp.concatenate((k.a,k.b)))))
                if res<=target:break
            xmeta=dict(variant='fused_bcd',iterations=it+1,residual=res)
            by=self.q.shifted(a=-a,b=-b,T=newT)
            w=self.side.solve(by,[v/rho for v in self.w],deadline)
            self.q=by.shifted(w=[-v for v in w]);self.zb=(1-self.s)*self.zb
            self.zw=[(1-self.s)*z+self.s*rho*v for z,v in zip(self.zw,w)]
            self.a=rho*a;self.b=rho*b;self.w=[rho*v for v in w];count=it+1
        elif self.cfg['method'].startswith('M3'):
            eps=self.eps;base=self.q.shifted(T=self.q.T+1/eps)
            a=self.a/eps;b=self.b/eps;w=[v/eps for v in self.w]
            for it in range(limit):
                a=-k.project(base.shifted(b=-b,w=[-v for v in w]),k.a,1,-a,deadline)
                if self.cfg.get('m3_joint_side23') and not k.finite and self.side.rows and self.side.rows[0].kind!='rowwise':
                    # Conditional Newton eliminates the column multipliers;
                    # exact full residuals still decide inner acceptance.
                    _,b,w,_=self.side.conditional(base.shifted(a=-a),w,b,deadline,
                        min(1e-10,target*.1),int(self.cfg['m3_joint_side23']))
                else:
                    b=-k.project(base.shifted(a=-a,w=[-v for v in w]),k.b,0,-b,deadline)
                    w=self.side.solve(base.shifted(a=-a,b=-b),w,deadline)
                q=base.shifted(a=-a,b=-b,w=[-v for v in w]);res=self.residual(q,w,True)
                if res<=target:break
            self.a=eps*a;self.b=eps*b;self.w=[eps*v for v in w];self.q=q;count=it+1
        else:
            rho=self.rho;newT=self.q.T+1/rho
            bx=self.q.shifted(b=-self.zb/rho,w=[-v/rho for v in self.zw],T=newT)
            shift=k.project(bx,k.a,1,-self.a/rho,deadline)
            by=self.q.shifted(a=shift,T=newT);b=self.b/rho;w=[v/rho for v in self.w]
            if self.side.rows and self.side.rows[0].kind!='rowwise':
                rhsnorm=np.sqrt(sum(float(xp.sum(r.rhs*r.rhs)) for r in self.side.rows))
                q,b,w,count=self.side.conditional(by,w,b,deadline,target*(1+rhsnorm),limit)
                res=self.residual(q,w,False)
            else:
                for it in range(limit):
                    b=-k.project(by.shifted(w=[-v for v in w]),k.b,0,-b,deadline)
                    w=self.side.solve(by.shifted(b=-b),w,deadline)
                    q=by.shifted(b=-b,w=[-v for v in w]);res=self.residual(q,w,False)
                    if res<=target:break
                count=it+1
            self.zb=(1-self.s)*self.zb+self.s*rho*b
            self.zw=[(1-self.s)*z+self.s*rho*v for z,v in zip(self.zw,w)]
            self.q=q;self.a=-rho*shift;self.b=rho*b;self.w=[rho*v for v in w]
        used,next_cap=self.grow_inner(res<=target);self.it+=1
        self.meta=dict(sweeps=count,r_inner=res,inner_target=target,inner_converged=res<=target,K_max=used,next_inner_cap=next_cap)
        if self.cfg['method'].startswith('M4'):self.meta['X_solver']=xmeta
        k.sync()
    def adapt(self,ev):self.balance(ev,self.it%self.cfg.get('balance_period',1)==0)
    def point(self):
        k=self.k;P=np.empty(k.pb.shape);Z=np.empty(k.pb.shape) if k.finite else np.zeros(0)
        a=k.host(self.a)*self.objective_scale;b=k.host(self.b)*self.objective_scale;w=[k.host(v)*self.objective_scale for v in self.w]
        for s in range(0,k.m,k.block):
            rs=slice(s,min(s+k.block,k.m));cs=slice(None)
            P[rs]=k.host(k.recover(k.qblock(self.q,rs,cs),rs,cs))
            if k.finite:
                raw=k.host(k.C[rs])*self.objective_scale+a[rs,None]+b[None,:]
                for row,v in zip(k.pb.rows,w):raw+=row.adjoint_block(v,s,min(s+k.block,k.m),k.n)
                Z[rs]=np.maximum(-raw,0)
        return dict(P=P,alpha=a,beta=b,w=w,z=Z,lambdas=np.zeros(len(w)))


class Anchor:
    """I3 coarse state, evaluated from the fine cost cache and compact maps.

    No coarse dense q or extra dense cost is retained. The scratch aggregation
    preserves the original mass-weighted 2x2 construction.
    """
    def __init__(self,k,small,ga,gb,ia,ib,wa,wb):
        self.k=k;self.state=small.q;self.scale=small.objective_scale
        xp=k.xp;self.ga=xp.asarray(ga);self.gb=xp.asarray(gb)
        self.ia=xp.asarray(ia.reshape(-1,4));self.ib=xp.asarray(ib.reshape(-1,4))
        self.wa=xp.asarray(wa.reshape(-1,4));self.wb=xp.asarray(wb.reshape(-1,4))
    def block(self,rs,cs):
        if not self.k.gpu and self.k.cfg.get('port_level',2)>=5:
            from cpu import anchor_block
            return anchor_block(self,rs,cs)
        if self.k.gpu and self.k.cfg.get('port_level',2)>=4:
            from gpu import anchor_block
            return anchor_block(self,rs,cs)
        k=self.k;xp=k.xp;ar=self.ga[rs];bc=self.gb[cs]
        ur,ir=xp.unique(ar,return_inverse=True);uc,ic=xp.unique(bc,return_inverse=True)
        ri=self.ia[ur].ravel();ci=self.ib[uc].ravel()
        def aggregate(A):
            Q=A*self.wa[ur].ravel()[:,None]*self.wb[uc].ravel()[None,:]
            return Q.reshape(len(ur),4,len(uc),4).sum((1,3))
        C=aggregate(k.C[ri[:,None],ci[None,:]])
        state=self.state;out=state.la[ur,None]+state.lb[None,uc]-state.T*C/self.scale
        for j,v in enumerate(state.sw):
            M=k.side_block(j,ri,ci)
            out+=v[0]*aggregate(M)
        return out[ir[:,None],ic[None,:]]
