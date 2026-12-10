// Plain-OT fast path (unbounded, no side rows): scaling-form kernel build and one fused FP64 statistics pass.
// vexp: the FP64 polynomial exponential of simd_p1.cpp / engine_cap_cpu (relative error ~1e-16, 0 below -700).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
typedef long long ll;
#pragma omp declare simd notinbranch
static inline double vexp(double x){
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
extern "C" {
// K_ij = exp(la_i + lb_j - T C_ij - M_i), M_i = max_j (la_i + lb_j - T C_ij)
void okbuild(const double* C,const double* la,const double* lb,double T,int m,int n,double* K,double* M){
 for(int i=0;i<m;i++){
  const double* c=C+(ll)i*n;double* k=K+(ll)i*n;double li=la[i];double mx=-1e308;
  #pragma omp simd reduction(max:mx)
  for(int j=0;j<n;j++){double e=li+lb[j]-T*c[j];k[j]=e;mx=e>mx?e:mx;}
  #pragma omp simd
  for(int j=0;j<n;j++)k[j]=vexp(k[j]-mx);
  M[i]=mx;
 }
}
// P = u_i K_ij v_j, raw = scale (C + al_i + be_j). out row i: [0] sum P, [1] scale sum P C, [3] sum (P raw)^2,
// [4] sum P^2, [9] max |P raw|, [11] max (-raw)^+, [12] sum min(raw,0)^2; col += column sums.
void ostats(const double* K,const double* C,const double* u,const double* v,const double* al,const double* be,
            double scale,int m,int n,double* out,double* col){
 for(int j=0;j<n;j++)col[j]=0.;
 for(int i=0;i<m;i++){
  const double* k=K+(ll)i*n;const double* c=C+(ll)i*n;double ui=u[i],ai=al[i];
  double s0=0,s1=0,s3=0,s4=0,s9=0,s11=0,s12=0;
  #pragma omp simd reduction(+:s0,s1,s3,s4,s12) reduction(max:s9,s11)
  for(int j=0;j<n;j++){
   double P=ui*k[j]*v[j];double raw=scale*(c[j]+ai+be[j]);double ps=P*raw;double ng=raw<0.?raw:0.;
   s0+=P;s1+=P*c[j];s3+=ps*ps;s4+=P*P;s12+=ng*ng;
   double aps=std::fabs(ps);s9=aps>s9?aps:s9;s11=-ng>s11?-ng:s11;
   col[j]+=P;
  }
  double* o=out+(ll)i*13;std::memset(o,0,13*sizeof(double));
  o[0]=s0;o[1]=scale*s1;o[3]=s3;o[4]=s4;o[9]=s9;o[11]=s11;o[12]=s12;
 }
}
// dense plan P = u_i K_ij v_j (export)
void oplan(const double* K,const double* u,const double* v,int m,int n,double* P){
 for(int i=0;i<m;i++){const double* k=K+(ll)i*n;double* p=P+(ll)i*n;double ui=u[i];
  #pragma omp simd
  for(int j=0;j<n;j++)p[j]=ui*k[j]*v[j];}
}
}
