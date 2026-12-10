// Native CUDA candidate: CUB block radix sort + stable suffix Welford scan.
// CUB is provided by CUDA Toolkit, BSD-3-Clause, NVIDIA/cub (now CCCL).
// No third-party solver code is copied or changed.
#include <cub/block/block_radix_sort.cuh>
#include <math.h>
template<int ITEMS> __device__ __forceinline__
void dual_body(double *out, const double *A, const double *B, int L, double scale) {
 constexpr int NT=256, N=NT*ITEMS;
 using Sort = cub::BlockRadixSort<double,NT,ITEMS>;
 struct Stats {double vals[N],mu[N],m2[N],sm[NT],ss[NT],sn[NT],sums[NT];};
 union Storage {typename Sort::TempStorage sort; Stats stats;};
 extern __shared__ __align__(16) unsigned char raw[];
 Storage &s=*reinterpret_cast<Storage*>(raw);
 int t=threadIdx.x, x=blockIdx.x%L, l=blockIdx.x/L;
 double a[ITEMS];
 #pragma unroll
 for(int q=0;q<ITEMS;++q) {int i=t*ITEMS+q;double d=i-l;a[q]=i<L?A[i+x*L]-d*d/scale:-INFINITY;}
 Sort(s.sort).Sort(a);
 __syncthreads();
 #pragma unroll
 for(int q=0;q<ITEMS;++q)s.stats.vals[t*ITEMS+q]=a[q];
 __syncthreads();
 double mean=0.,moment=0.,count=0.;
 #pragma unroll
 for(int q=ITEMS-1;q>=0;--q){int h=t*ITEMS+q;double v=a[q];if(isfinite(v)){count+=1.;double d=v-mean;mean+=d/count;moment+=d*(v-mean);}s.stats.mu[h]=mean;s.stats.m2[h]=moment;}
 s.stats.sm[t]=mean;s.stats.ss[t]=moment;s.stats.sn[t]=count;
 __syncthreads();
 for(int offset=1;offset<NT;offset*=2){
  double m=mean,z=moment,n=count;
  if(t+offset<NT){double n2=s.stats.sn[t+offset],m2=s.stats.sm[t+offset],z2=s.stats.ss[t+offset];
   if(n2>0.){if(n==0.){m=m2;z=z2;n=n2;}else{double d=m2-m,nn=n+n2;z+=z2+d*d*(n*n2/nn);m+=d*(n2/nn);n=nn;}}}
  __syncthreads();mean=m;moment=z;count=n;
  s.stats.sm[t]=mean;s.stats.ss[t]=moment;s.stats.sn[t]=count;__syncthreads();
 }
 if(t<NT-1){double n2=s.stats.sn[t+1],m2=s.stats.sm[t+1],z2=s.stats.ss[t+1],n=0.;
  #pragma unroll
  for(int q=ITEMS-1;q>=0;--q){int h=t*ITEMS+q;n+=isfinite(a[q]);double m=s.stats.mu[h],z=s.stats.m2[h];
   if(n2>0.){if(n==0.){m=m2;z=z2;}else{double d=m2-m,nn=n+n2;z+=z2+d*d*(n*n2/nn);m+=d*(n2/nn);}s.stats.mu[h]=m;s.stats.m2[h]=z;}}}
 __syncthreads();
 double total=0.;
 for(int j=t;j<L;j+=NT){double b=B[l+j*L];if(isfinite(b)){double d=x-j,shift=b-d*d/scale;int lo=0,hi=N;
  while(lo<hi){int mid=(lo+hi)/2;if(s.stats.vals[mid]<=-shift)lo=mid+1;else hi=mid;}
  if(lo<N){double q=s.stats.mu[lo]+shift;total+=s.stats.m2[lo]+(N-lo)*q*q;}}}
 s.stats.sums[t]=total;__syncthreads();
 for(int off=NT/2;off>0;off/=2){if(t<off)s.stats.sums[t]+=s.stats.sums[t+off];__syncthreads();}
 if(t==0)out[blockIdx.x]=s.stats.sums[0];
}
#define KERNEL(I) extern "C" __global__ void dual_cub_##I(double *out,const double *A,const double *B,int L,double scale){dual_body<I>(out,A,B,L,scale);}
KERNEL(1) KERNEL(2) KERNEL(4) KERNEL(8)
