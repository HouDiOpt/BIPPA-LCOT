"""Cached-exponential bounded roots; active rows and a device-local Newton loop."""
import time
import numpy as np

SOURCE=r'''
extern "C" __global__ void cached_root(const double* q,const double* E,const double* U,
 const double* target,const double* initial,const double* lower,const double* upper,
 int n,double tol,double* answer,int* failed){
 int i=blockIdx.x,j=threadIdx.x;long offset=(long)i*n;
 __shared__ double sums[2][256],v,lo,hi,v0,t;
 __shared__ int done;
 if(!j){v=initial[i];v0=v;lo=lower[i];hi=upper[i];done=0;}__syncthreads();
 for(int it=0;it<180;it++){
  if(!j)t=exp(fmax(-20.,fmin(20.,v-v0)));__syncthreads();
  double mass=0.,deriv=0.;
  for(int k=j;k<n;k+=256){double z0=q[offset+k]+v0,p;
   if(z0>=-726.&&z0<=680.&&fabs(v-v0)<=20.){double z=E[offset+k]*t;p=z/(1+z);}
   else{double z=q[offset+k]+v,e=exp(-fabs(z));p=z>=0?1/(1+e):e/(1+e);}
   double wt=U[offset+k]*p;mass+=wt;deriv+=wt*(1-p);
  }
  sums[0][j]=mass;sums[1][j]=deriv;__syncthreads();
  for(int d=128;d;d/=2){if(j<d){sums[0][j]+=sums[0][j+d];sums[1][j]+=sums[1][j+d];}__syncthreads();}
  if(!j){double f=sums[0][0]-target[i];
   if(fabs(f)<=tol*target[i])done=1;
   else{if(f<0)lo=v;if(f>0)hi=v;double vn=v-f/fmax(sums[1][0],1.e-300);
    bool safe=vn>lo&&vn<hi&&isfinite(vn)&&it%3!=2;v=safe?vn:(lo+hi)*.5;}
  }__syncthreads();if(done)break;
 }
 if(!j){answer[i]=v;if(!done)atomicMax(failed,1);}
}
'''
_kernel=None

def project(k,q,U,target,initial,axis,deadline):
    xp=k.xp
    Q=q if axis==1 else q.T;UU=U if axis==1 else U.T
    if k.gpu:
        Q=xp.ascontiguousarray(Q);UU=xp.ascontiguousarray(UU)
    ratio=target/UU.sum(1);center=xp.log(ratio)-xp.log1p(-ratio)
    lo=center-Q.max(1);hi=center-Q.min(1);v=xp.clip(initial,lo,hi);v0=v.copy()
    z=Q+v0[:,None];E=xp.exp(xp.clip(z,-746.,680.));E=xp.where(z<-746.,0.,E)
    if k.gpu:
        global _kernel
        if _kernel is None:_kernel=xp.RawKernel(SOURCE,'cached_root',options=('--std=c++11',))
        out=xp.empty_like(v)
        if not hasattr(k,'root_failed'):k.root_failed=xp.zeros(1,dtype=xp.int32)
        _kernel((len(v),),(256,),(Q,E,UU,target,v,lo,hi,np.int32(Q.shape[1]),np.float64(k.root_tol),out,k.root_failed))
        return out
    active=np.ones(len(v),dtype=bool)
    for it in range(180):
        if time.monotonic()>=deadline:raise TimeoutError('Cached root deadline')
        idx=np.flatnonzero(active)
        if not len(idx):break
        diff=v[idx]-v0[idx];safe=(z[idx]>=-726.)&(z[idx]<=680.)&(np.abs(diff[:,None])<=20.)
        product=E[idx]*np.exp(np.clip(diff,-20.,20.))[:,None]
        p=product/(1+product)
        if not safe.all():p=np.where(safe,p,k.expit(Q[idx]+v[idx,None]))
        weight=UU[idx]*p;f=weight.sum(1)-target[idx];done=np.abs(f)<=k.root_tol*target[idx]
        active[idx[done]]=False;k.root_steps+=len(idx)
        lo[idx]=np.where(f<0,v[idx],lo[idx]);hi[idx]=np.where(f>0,v[idx],hi[idx])
        der=(weight*(1-p)).sum(1);trial=v[idx]-f/np.maximum(der,1e-300)
        good=(trial>lo[idx])&(trial<hi[idx])&np.isfinite(trial)
        if it%3==2:good[:]=False
        v[idx]=np.where(done,v[idx],np.where(good,trial,(lo[idx]+hi[idx])*.5))
    if active.any():raise RuntimeError('Cached bounded root failed')
    return v
