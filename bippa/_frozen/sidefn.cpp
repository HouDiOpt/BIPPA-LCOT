// CPU kernels for R > 4 scalar side rows (FastScalarN). Same quantities as ypass / kkt_scalar
// in side_fast.cpp for any R; column chunks of CH entries keep the R rows of D in L2 while the R x R sums are formed.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif
#if defined(__x86_64__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif
static inline void ftz(){
#if defined(__x86_64__)
 _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
 _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
}
static inline void* allocate_workspace(std::size_t bytes){
#if defined(_WIN32)
 return _aligned_malloc(bytes, 64);
#else
 return std::aligned_alloc(64, bytes);
#endif
}
static inline void free_workspace(void* buffer){
#if defined(_WIN32)
 _aligned_free(buffer);
#else
 std::free(buffer);
#endif
}
static inline double vexp(double x){            // verbatim copy of side_fast.cpp vexp
 x=x>709.?709.:x;
 const bool under=x<-700.;
 double xc=x<-700.?-700.:x;
 double kd=std::nearbyint(xc*1.4426950408889634);
 double r=xc-kd*0.693145751953125;
 r-=kd*1.42860682030941723212e-6;
 double p=1./6227020800.;
 p=p*r+1./479001600.;p=p*r+1./39916800.;p=p*r+1./3628800.;p=p*r+1./362880.;
 p=p*r+1./40320.;p=p*r+1./5040.;p=p*r+1./720.;p=p*r+1./120.;p=p*r+1./24.;
 p=p*r+1./6.;p=p*r+.5;p=p*r+1.;p=p*r+1.;
 int64_t ki=(int64_t)kd;
 int64_t k1=ki/2,k2=ki-k1;
 int64_t b1=(k1+1023)<<52,b2=(k2+1023)<<52;double s1,s2;
 std::memcpy(&s1,&b1,8);std::memcpy(&s2,&b2,8);
 double y=p*s1*s2;
 return under?0.:y;
}
static const int CH=256;
// out[0] = sum Y, out[1+r] = <D_r, Y>, out[1+R+r*R+s] = <D_r D_s, Y>, Y = exp(la_i + lb_j + E_ij + sum_r c_r D_r,ij).
// Per column chunk: Dc = D rows (zero-padded to R4 = 4 ceil(R/4)), Wc = Y * Dc; H += Wc Dc^T on 4 x 4 register blocks
// (upper triangle of blocks; H symmetric).
extern "C" void ypass_n(const double* E,const double* D,int R,int m,int n,const double* la,const double* lb,
 const double* coef,double* out){
 ftz();const int64_t N=(int64_t)m*n;const int R4=(R+3)/4*4;
 std::vector<double> H((size_t)R4*R4,0.),f(R4,0.);double s0=0.;
 double* Dc=(double*)allocate_workspace(sizeof(double)*R4*CH);double* Wc=(double*)allocate_workspace(sizeof(double)*R4*CH);
 std::fill(Dc,Dc+(size_t)R4*CH,0.);std::fill(Wc,Wc+(size_t)R4*CH,0.);
 alignas(64) double z[CH];
 for(int i=0;i<m;i++){const int64_t o=(int64_t)i*n;const double a=la[i];
  for(int j0=0;j0<n;j0+=CH){const int L=std::min(CH,n-j0);
   if(L<CH){std::fill(Dc,Dc+(size_t)R4*CH,0.);std::fill(Wc,Wc+(size_t)R4*CH,0.);}
   #pragma omp simd
   for(int t=0;t<L;t++)z[t]=a+lb[j0+t]+E[o+j0+t];
   for(int r=0;r<R;r++){const double c=coef[r];const double* Dr=D+r*N+o+j0;double* dc=Dc+(size_t)r*CH;
    #pragma omp simd
    for(int t=0;t<L;t++){dc[t]=Dr[t];z[t]+=c*Dr[t];}}
   double sc=0.;
   #pragma omp simd reduction(+:sc)
   for(int t=0;t<L;t++){z[t]=vexp(std::min(z[t],700.));sc+=z[t];}
   s0+=sc;
   for(int r=0;r<R;r++){const double* dc=Dc+(size_t)r*CH;double* w=Wc+(size_t)r*CH;double fr=0.;
    #pragma omp simd reduction(+:fr)
    for(int t=0;t<L;t++){w[t]=z[t]*dc[t];fr+=w[t];}
    f[r]+=fr;}
   for(int rb=0;rb<R4;rb+=4)for(int sb=rb;sb<R4;sb+=4){
    const double *w0=Wc+(size_t)rb*CH,*w1=w0+CH,*w2=w1+CH,*w3=w2+CH,*d0=Dc+(size_t)sb*CH,*d1=d0+CH,*d2=d1+CH,*d3=d2+CH;
    double h00=0,h01=0,h02=0,h03=0,h10=0,h11=0,h12=0,h13=0,h20=0,h21=0,h22=0,h23=0,h30=0,h31=0,h32=0,h33=0;
    #pragma omp simd reduction(+:h00,h01,h02,h03,h10,h11,h12,h13,h20,h21,h22,h23,h30,h31,h32,h33)
    for(int t=0;t<CH;t++){const double a0=w0[t],a1=w1[t],a2=w2[t],a3=w3[t],b0=d0[t],b1=d1[t],b2=d2[t],b3=d3[t];
     h00+=a0*b0;h01+=a0*b1;h02+=a0*b2;h03+=a0*b3;h10+=a1*b0;h11+=a1*b1;h12+=a1*b2;h13+=a1*b3;
     h20+=a2*b0;h21+=a2*b1;h22+=a2*b2;h23+=a2*b3;h30+=a3*b0;h31+=a3*b1;h32+=a3*b2;h33+=a3*b3;}
    double hb[4][4]={{h00,h01,h02,h03},{h10,h11,h12,h13},{h20,h21,h22,h23},{h30,h31,h32,h33}};
    for(int x=0;x<4;x++)for(int y=0;y<4;y++)H[(size_t)(rb+x)*R4+sb+y]+=hb[x][y];}
  }}
 free_workspace(Dc);free_workspace(Wc);
 out[0]=s0;
 for(int r=0;r<R;r++){out[1+r]=f[r];for(int s=0;s<R;s++){const int rb=r/4*4,sb=s/4*4;
  out[1+R+r*R+s]=sb>=rb?H[(size_t)r*R4+s]:H[(size_t)s*R4+r];}}
}
// Charged statistics (as kkt_scalar): P = exp(la + lb - T C + sum sw_r D_r), raw = scale (C + A_i + B_j + sum W_r D_r);
// rs (m x 5): sum P, scale sum P C, sum (P raw)^2, sum P^2, sum min(raw,0)^2; col sums; side[r] = <D_r, P>.
extern "C" void kkt_n(const double* C,double T,const double* sw,const double* D,int R,int m,int n,const double* la,
 const double* lb,const double* A,const double* B,const double* W,double scale,double* rs,double* col,double* side){
 ftz();const int64_t N=(int64_t)m*n;for(int j=0;j<n;j++)col[j]=0.;std::vector<double> sd(R,0.);
 alignas(64) double z[CH],u[CH];
 for(int i=0;i<m;i++){const int64_t o=(int64_t)i*n;const double a=la[i],Ai=A[i];double v0=0,v1=0,v2=0,v3=0,v4=0;
  for(int j0=0;j0<n;j0+=CH){const int L=std::min(CH,n-j0);const double* Cc=C+o+j0;
   #pragma omp simd
   for(int t=0;t<L;t++){z[t]=a+lb[j0+t]-T*Cc[t];u[t]=Cc[t]+Ai+B[j0+t];}
   for(int r=0;r<R;r++){const double q=sw[r],w=W[r];const double* Dr=D+r*N+o+j0;
    #pragma omp simd
    for(int t=0;t<L;t++){z[t]+=q*Dr[t];u[t]+=w*Dr[t];}}
   #pragma omp simd reduction(+:v0,v1,v2,v3,v4)
   for(int t=0;t<L;t++){double P=vexp(std::min(z[t],700.)),raw=scale*u[t],ps=P*raw,ng=std::min(raw,0.);
    v0+=P;v1+=scale*P*Cc[t];v2+=ps*ps;v3+=P*P;v4+=ng*ng;col[j0+t]+=P;z[t]=P;}
   for(int r=0;r<R;r++){const double* Dr=D+r*N+o+j0;double s=0.;
    #pragma omp simd reduction(+:s)
    for(int t=0;t<L;t++)s+=z[t]*Dr[t];
    sd[r]+=s;}
  }
  double* q=rs+(int64_t)i*5;q[0]=v0;q[1]=v1;q[2]=v2;q[3]=v3;q[4]=v4;}
 for(int r=0;r<R;r++)side[r]=sd[r];
}
