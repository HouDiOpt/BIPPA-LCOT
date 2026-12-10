"""Exact sorted-prefix negative slack norm; O(L^3 log^2 L), O(L^2) output.
One block per (source-x,target-y), bitonic sort and Welford prefix statistics.
Only two scalar reductions cross the device boundary. No transport matrix.
"""
import cupy as cp
_CODE=r'''
extern "C" __global__ void dual(const double* a,const double* b,const double* D,
 double* norms,double* minima,int L){
 extern __shared__ double sh[];double* z=sh;double* mean=sh+L;double* ss=sh+2*L;
 int p=threadIdx.x,x=blockIdx.x/L,v=blockIdx.x%L;
 z[p]=a[x*L+p]+D[p*L+v];__syncthreads();
 for(int k=2;k<=L;k*=2)for(int j=k/2;j>0;j/=2){
  int q=p^j;if(q>p){double zp=z[p],zq=z[q];bool up=(p&k)==0;
   if((zp>zq)==up){z[p]=zq;z[q]=zp;}}
  __syncthreads();
 }
 if(p==0){double m=0,s=0;for(int j=0;j<L;j++){
  double d=z[j]-m;m+=d/(j+1);s+=d*(z[j]-m);mean[j]=m;ss[j]=s;}}
 __syncthreads();
 double shift=b[p*L+v]+D[x*L+p],minimum=z[0]+shift;
 int lo=0,hi=L;while(lo<hi){int mid=(lo+hi)/2;if(z[mid]<-shift)lo=mid+1;else hi=mid;}
 double val=lo?ss[lo-1]+lo*(mean[lo-1]+shift)*(mean[lo-1]+shift):0;
 __syncthreads();z[p]=val;mean[p]=minimum;__syncthreads();
 for(int j=L/2;j>0;j/=2){if(p<j){z[p]+=z[p+j];mean[p]=fmin(mean[p],mean[p+j]);}__syncthreads();}
 if(p==0){norms[blockIdx.x]=z[0];minima[blockIdx.x]=mean[0];}
}
'''
_KERNEL=cp.RawKernel(_CODE,'dual',options=('--fmad=false',))
def dual_stats_gpu(alpha,beta,D):
    L=alpha.shape[0]
    if L&(L-1) or L>512:raise ValueError('GPU prefix requires power-of-two L <= 512')
    norms=cp.empty(L*L);mins=cp.empty_like(norms)
    _KERNEL((L*L,),(L,),(cp.ascontiguousarray(alpha),cp.ascontiguousarray(beta),cp.ascontiguousarray(D),norms,mins,cp.int32(L)),shared_mem=24*L)
    return float(cp.sum(norms)),float(cp.min(mins))
