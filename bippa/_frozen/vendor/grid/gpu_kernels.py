"""FP64 CUDA coordinate contractions, with O(L) distance-transform maxima."""
import cupy as cp
_CODE=r'''
#define INFINITY (__longlong_as_double(0x7ff0000000000000LL))
extern "C" __global__ void maxima(const double* H,double* mx,int L,double a,double b){
 int x=blockDim.x*blockIdx.x+threadIdx.x;if(x>=L)return;
 if(a<0 || b<0){for(int p=0;p<L;p++){double best=-INFINITY;for(int q=0;q<L;q++)best=fmax(best,H[x*L+q]-a*abs(p-q)-b*(p-q)*(p-q));mx[x*L+p]=best;}return;}
 double slopes[512],inter[512],starts[512];
 for(int direction=0;direction<2;direction++){
  int tail=0,head=0;double best=-INFINITY;
  for(int p=0;p<L;p++){
   int pp=direction?L-1-p:p;double h=H[x*L+pp],val=-INFINITY;
   if(b==0){best=fmax(best,h+a*p);val=best-a*p;}
   else {
    if(isfinite(h)){
     double m=2*b*p,c=h-b*p*p+a*p,z=-INFINITY;
     while(tail>head){z=(inter[tail-1]-c)/(m-slopes[tail-1]);if(z>starts[tail-1])break;tail--;}
     if(tail==head)z=-INFINITY;
     slopes[tail]=m;inter[tail]=c;starts[tail]=z;tail++;
    }
    while(head+1<tail && starts[head+1]<=p)head++;
    if(head<tail)val=slopes[head]*p+inter[head]-b*p*p-a*p;
   }
   if(direction)mx[x*L+pp]=fmax(mx[x*L+pp],val);else mx[x*L+pp]=val;
  }
 }
}
extern "C" __global__ void contract(const double* H,const double* E1,const double* E2,
 const double* E22,const double* M,const double* V,const double* pen,const double* D1,
 const double* D2,const double* maxima,double* out,double* o1,double* o2,double* o22,
 double* om,double* ov,int L,double g1,double g2,int mode){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=L*L)return;
 int x=i/L,p=i%L;double mx=maxima[i],total=0,e1=0,e2=0,e22=0,mean=0,var=0;
 if(!isfinite(mx)){out[i]=-INFINITY;return;}
 for(int q=0;q<L;q++){
  int j=x*L+q,k=p*L+q;double w=exp(H[j]-pen[k]-mx);if(w==0)continue;
  double next=total+w;
  if(mode==1){double c1=D1[k],c2=D2[k];e1+=w*(E1[j]+c1);e2+=w*(E2[j]+c2);e22+=w*(E22[j]+2*c2*E2[j]+c2*c2);}
  else if(mode==3){mean+=w*M[j];var+=w*(V[j]+D2[k]*M[j]);}
  else if(mode==2){double z=M[j]+g1*D1[k]+g2*D2[k],delta=z-mean;mean+=delta*w/next;var+=w*V[j]+delta*delta*total*w/next;}
  total=next;
 }
 out[i]=mx+log(total);
 if(mode==1){o1[i]=e1/total;o2[i]=e2/total;o22[i]=e22/total;}
 else if(mode==2){om[i]=mean;ov[i]=var/total;}
 else if(mode==3){om[i]=mean/total;ov[i]=var/total;}
}
'''
_MAX=cp.RawKernel(_CODE,'maxima',options=('--fmad=false',))
_CON=cp.RawKernel(_CODE,'contract',options=('--fmad=false',))
def stage_gpu(H,E1,E2,E22,M,V,pen,D1,D2,a,b,g1,g2,mode):
    L=H.shape[0]
    if L>512:raise ValueError('GPU hull workspace supports L<=512')
    mx=cp.empty_like(H);out=tuple(cp.zeros_like(H) for _ in range(6))
    _MAX(((L+31)//32,),(32,),(H,mx,cp.int32(L),cp.float64(a),cp.float64(b)))
    _CON(((L*L+127)//128,),(128,),
         (H,E1,E2,E22,M,V,pen,D1,D2,mx,*out,cp.int32(L),cp.float64(g1),cp.float64(g2),cp.int32(mode)))
    return out

def max_transform_gpu(h,a,b):
    L=h.shape[0];h=cp.ascontiguousarray(h);out=cp.empty_like(h)
    _MAX(((L+31)//32,),(32,),(h,out,cp.int32(L),cp.float64(a),cp.float64(b)))
    h=cp.ascontiguousarray(out.T);out=cp.empty_like(h)
    _MAX(((L+31)//32,),(32,),(h,out,cp.int32(L),cp.float64(a),cp.float64(b)))
    return out.T
