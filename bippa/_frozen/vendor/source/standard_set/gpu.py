"""Fused device-local marginal roots; FP32 exp, FP64 state and reductions."""
import numpy as np
_kernels={}

def fill_cost(out,cost):
    """GPU cost construction; only compact coordinates cross from the CPU."""
    import cupy as cp
    x=cp.asarray(cost.data['x']);y=cp.asarray(cost.data['y'])
    kernel=cp.ElementwiseKernel('raw float64 x, raw float64 y, int64 n, int64 d, int64 squared, float64 scale','float64 out',
        'long r=i/n,c=i%n;double value=0.;for(int h=0;h<d;h++){double v=x[r*d+h]-y[c*d+h];value+=squared?v*v:fabs(v);}out=value/scale;',
        'compact_standard_cost23')
    kernel(x,y,np.int64(out.shape[1]),np.int64(x.shape[1]),np.int64(cost.kind=='sqeuclidean'),np.float64(cost.scale),out)

SOURCE=r'''
extern "C" __global__ void project(const double* Q,const double* massout,const double* massin,
 const double* logout,const double* login,const double* hint,double cap,double othersum,
 int n,double tol,double* answer,int* failed){
 int i=blockIdx.x,t=threadIdx.x;double z[MAXITEMS];float E[MAXITEMS];
 __shared__ double buf[2][256],v,v0,lo,hi,lo0,hi0,factor,mx,mn;
 __shared__ int done,exact,scaled;
 double high=-1.e300,low=1.e300;int count=0;
 for(int j=t;j<n;j+=256){double x=Q[(long)i*n+j];
  if(cap>0)x-=log(cap)+logout[i]+login[j];
  z[count++]=x;high=fmax(high,x);low=fmin(low,x);}
 buf[0][t]=high;buf[1][t]=low;__syncthreads();
 for(int d=128;d;d/=2){if(t<d){buf[0][t]=fmax(buf[0][t],buf[0][t+d]);buf[1][t]=fmin(buf[1][t],buf[1][t+d]);}__syncthreads();}
 if(!t){mx=buf[0][0];mn=buf[1][0];done=0;exact=0;v0=hint[i];
  if(cap>0){double ratio=1/(cap*othersum),center=log(ratio)-log1p(-ratio);
   lo0=center-mx;hi0=center-mn;lo=lo0;hi=hi0;v=fmax(lo,fmin(hi,v0));v0=v;}
  else scaled=(mn+v0-logout[i]>=-20.&&mx+v0-logout[i]<=20.);
 }__syncthreads();
 if(cap<=0){double total=0.;
  for(int h=0;h<count;h++){double x=scaled?z[h]+v0-logout[i]:z[h]-mx;
   total+=x<-104.?0.:(double)expf((float)x);}
  buf[0][t]=total;__syncthreads();
  for(int d=128;d;d/=2){if(t<d)buf[0][t]+=buf[0][t+d];__syncthreads();}
  if(!t)answer[i]=scaled?v0-log(buf[0][0]):logout[i]-mx-log(buf[0][0]);return;
 }
 for(int h=0;h<count;h++){double x=z[h]+v0;E[h]=x<-104.?0.f:expf((float)fmax(-104.,fmin(20.,x)));}
 for(int it=0;it<180;it++){
  if(!t)factor=exp(fmax(-20.,fmin(20.,v-v0)));__syncthreads();
  double total=0.,deriv=0.;int h=0;
  for(int j=t;j<n;j+=256,h++){double p,x=z[h]+v0;
   if(!exact&&x>=-20.&&x<=20.&&fabs(v-v0)<=20.){double u=(double)E[h]*factor;p=u/(1+u);}
   else{double u=z[h]+v,e=exp(-fabs(u));p=u>=0?1/(1+e):e/(1+e);}
   double P=cap*massout[i]*massin[j]*p;total+=P;deriv+=P*(1-p);
  }
  buf[0][t]=total;buf[1][t]=deriv;__syncthreads();
  for(int d=128;d;d/=2){if(t<d){buf[0][t]+=buf[0][t+d];buf[1][t]+=buf[1][t+d];}__syncthreads();}
  if(!t){double f=buf[0][0]-massout[i];
   if(fabs(f)<=tol*massout[i]){
    if(exact)done=1;else{exact=1;lo=lo0;hi=hi0;}
   }else{if(f<0)lo=v;if(f>0)hi=v;double trial=v-f/fmax(buf[1][0],1.e-300);
    v=trial>lo&&trial<hi&&isfinite(trial)&&it%3!=2?trial:(lo+hi)*.5;}
  }__syncthreads();if(done)break;
 }
 if(!t){answer[i]=v;if(!done)atomicMax(failed,1);}
}
'''

def project(k,state,target,axis,initial,deadline):
    if k.cfg.get('implicit_project23') and all(r.kind!='dense' for r in k.rows):
        from implicit_project23 import project as implicit_project
        return implicit_project(k,state,target,axis,initial,deadline)
    import cupy as cp
    import time
    size=k.m if axis==1 else k.n;nin=k.n if axis==1 else k.m
    count=(nin+255)//256
    if count not in _kernels:
        _kernels[count]=cp.RawKernel(SOURCE.replace('MAXITEMS',str(count)),'project',options=('--std=c++11',))
    if not hasattr(k,'root_failed'):k.root_failed=cp.zeros(1,dtype=cp.int32)
    if not hasattr(k,'loga23'):k.loga23=cp.log(k.a);k.logb23=cp.log(k.b)
    inp=k.b if axis==1 else k.a;log_in=k.logb23 if axis==1 else k.loga23
    output=k.a if axis==1 else k.b;log_out=k.loga23 if axis==1 else k.logb23
    other=float(k.pb.b.sum() if axis==1 else k.pb.a.sum());answer=cp.empty(size)
    for s in range(0,size,k.block):
        if time.monotonic()>=deadline:raise TimeoutError('Fused projection deadline')
        e=min(size,s+k.block);rs=slice(s,e) if axis==1 else slice(None);cs=slice(None) if axis==1 else slice(s,e)
        Q=k.qblock(state,rs,cs)
        if axis==0:Q=cp.ascontiguousarray(Q.T)
        _kernels[count]((e-s,),(256,),(Q,output[s:e],inp,log_out[s:e],log_in,initial[s:e],
            np.float64(k.capacity if k.finite else 0.),np.float64(other),np.int32(nin),np.float64(k.root_tol),answer[s:e],k.root_failed))
    return answer


_anchor=None
def anchor_block(anchor,rs,cs):
    import cupy as cp
    global _anchor
    if not hasattr(anchor,'features23'):
        k=anchor.k
        def features(coords,ids,weights):
            ids=k.host(ids);weights=k.host(weights);x=np.asarray(coords)[ids]
            lo=x.min(1);hi=x.max(1);p=(weights[:,:,None]*(x==lo[:,None,:])).sum(1)
            mean=(weights[:,:,None]*x).sum(1);square=(weights[:,:,None]*x*x).sum(1)
            return cp.asarray(np.concatenate((lo,hi,p,mean,square),axis=1))
        cost=k.pb.cost
        assert cost.kind in ('l1','sqeuclidean')
        F=features(cost.data['x'],anchor.ia,anchor.wa);G=features(cost.data['y'],anchor.ib,anchor.wb)
        anchor.features23=(F,G,cost.kind,cost.data['x'].shape[1],cost.scale)
    if _anchor is None:
        _anchor=cp.ElementwiseKernel('raw int64 ri, raw int64 ci, raw float64 F, raw float64 G, raw float64 la, raw float64 lb, int64 nc, int64 d, int64 kind, float64 T, float64 side',
            'float64 out',r'''
            long r=ri[i/nc],c=ci[i%nc];double cost=0.,sq=0.;
            for(int h=0;h<d;h++){
                double xl=F[r*5*d+h],xh=F[r*5*d+d+h],px=F[r*5*d+2*d+h];
                double yl=G[c*5*d+h],yh=G[c*5*d+d+h],py=G[c*5*d+2*d+h];
                sq+=F[r*5*d+4*d+h]+G[c*5*d+4*d+h]-2*F[r*5*d+3*d+h]*G[c*5*d+3*d+h];
                cost+=px*py*fabs(xl-yl)+px*(1-py)*fabs(xl-yh)+(1-px)*py*fabs(xh-yl)+(1-px)*(1-py)*fabs(xh-yh);
            }
            out=la[r]+lb[c]-T*(kind?sq:cost)+side*sq;
            ''','implicit_coarse_anchor23')
    F,G,kind,dim,costscale=anchor.features23;k=anchor.k
    ar=anchor.ga[rs];bc=anchor.gb[cs];state=anchor.state
    side=state.sw[0][0] if state.sw else cp.asarray(0.)
    # The side cost uses the same grid coordinates and unit scale.
    T=state.T/(k.scale*anchor.scale*costscale)
    out=cp.empty((len(ar),len(bc)))
    _anchor(ar,bc,F,G,state.la,state.lb,np.int64(len(bc)),np.int64(dim),np.int64(kind=='sqeuclidean'),np.float64(T),side,out)
    return out
