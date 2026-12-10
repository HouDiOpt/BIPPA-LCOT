// SIMD versions of the generic multi-row bounded route kernels (gside_cpu.geval, generic_stats.observe pass).
// Same formulas and association order per entry as gside_cpu.cpp / generic_stats.py; the row loops are split into
// vectorisable passes (k outer, j inner) and the within-row sums are SIMD reductions (across rows: Neumaier, as before).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <xmmintrin.h>
#include <pmmintrin.h>
typedef long long ll;
static inline void ftz(){_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);}
#pragma omp declare simd notinbranch
static inline double vexp(double x){
 x=x>709.?709.:x; const bool under=x<-700.; double xc=x<-700.?-700.:x;
 double kd=std::nearbyint(xc*1.4426950408889634); double r=xc-kd*0.693145751953125; r-=kd*1.42860682030941723212e-6;
 double p=1./6227020800.;
 p=p*r+1./479001600.;p=p*r+1./39916800.;p=p*r+1./3628800.;p=p*r+1./362880.;
 p=p*r+1./40320.;p=p*r+1./5040.;p=p*r+1./720.;p=p*r+1./120.;p=p*r+1./24.;
 p=p*r+1./6.;p=p*r+.5;p=p*r+1.;p=p*r+1.;
 int64_t ki=(int64_t)kd; int64_t k1=ki/2,k2=ki-k1; int64_t b1=(k1+1023)<<52,b2=(k2+1023)<<52;double s1,s2;
 std::memcpy(&s1,&b1,8);std::memcpy(&s2,&b2,8); double y=p*s1*s2; return under?0.:y;
}
extern "C" void vsoft(int n, const double* z, double* ez, double* lp);
// log1p(e) for e in [0,1]: u = 1+e, log(u) by the fdlibm kernel (|error| < 1 ulp), plus the log1p correction (e-(u-1))/u.
#pragma omp declare simd notinbranch
static inline double vlog1p01(double e){
 double u=1.+e,c=(e-(u-1.))/u;bool big=u>1.4142135623730951;double k=big?1.:0.;double f=(big?u*.5:u)-1.;
 double hfsq=.5*f*f,s=f/(2.+f),z=s*s,w=z*z;
 double R=z*(6.666666666666735130e-01+w*(2.857142874366239149e-01+w*(1.818357216161805012e-01+w*1.479819860511658591e-01)))
        +w*(3.999999999940941908e-01+w*(2.222219843214978396e-01+w*1.531383769920937332e-01));
 return k*6.93147180369123816490e-01+((f-(hfsq-s*(hfsq+R)))+(k*1.90821492927058770002e-10+c));
}
static inline void nadd(double& s,double& c,double x){double t=s+x;c+=std::fabs(s)>=std::fabs(x)?(s-t)+x:(x-t)+s;s=t;}

extern "C" void geval_v(int m,int n,int R,const double* la,const double* lb,const double* G,const int64_t* Dp,const double* rp,
 const double* cc,const double* x,const double* lua,const double* lub,const double* ca,const double* b,int hess,
 double* f,double* H,double* value,double* rr,double* ccol){
 const double** D=(const double**)Dp;
 double v=0.,vc=0.,fl[16]={0},fc[16]={0},Hl[256]={0},Hc[256]={0};
 for(int j=0;j<n;j++)ccol[j]=0.;
 bool zeroshift=true;for(ll t=0;t<(ll)R*m;t++)if(rp[t]!=0.)zeroshift=false;for(ll t=0;t<(ll)R*n;t++)if(cc[t]!=0.)zeroshift=false;
 std::vector<double> dbuf(zeroshift?1:(size_t)R*n),zb(n),eb(n),lb1(n),Pb(n),Wb(n);
 double* Z=zb.data();double* E=eb.data();double* L1=lb1.data();double* PB=Pb.data();double* WB=Wb.data();
 for(int i=0;i<m;i++){
  const double* g=G+(ll)i*n;double li=la[i],lu=lua[i],ci=ca[i],rs=0.,vr=0.;
  const double* drow[16];
  for(int k=0;k<R;k++){const double* d=D[k]+(ll)i*n;
   if(zeroshift){drow[k]=d;continue;}
   const double* ck=cc+(ll)k*n;double r=rp[(ll)k*m+i];double* dd=dbuf.data()+(size_t)k*n;drow[k]=dd;
   #pragma omp simd
   for(int j=0;j<n;j++)dd[j]=d[j]-r-ck[j];}
  // s_j = sum_k x_k D'_kj in k order (same rounding as the scalar loop)
  #pragma omp simd
  for(int j=0;j<n;j++)WB[j]=0.;
  for(int k=0;k<R;k++){const double* dd=drow[k];double xk=x[k];
   #pragma omp simd
   for(int j=0;j<n;j++)WB[j]+=xk*dd[j];}
  #pragma omp simd
  for(int j=0;j<n;j++)Z[j]=(li+lb[j]+g[j])-WB[j]-(lu+lub[j]);
  #pragma omp simd
  for(int j=0;j<n;j++){double e=vexp(-std::fabs(Z[j]));E[j]=e;L1[j]=vlog1p01(e);}
  #pragma omp simd reduction(+:vr,rs)
  for(int j=0;j<n;j++){double z=Z[j],ez=E[j],U=ci*b[j];double s=1./(1.+ez);double p=z>=0?s:ez*s,P=U*p;
   vr+=U*((z>0?z:0.)+L1[j]);PB[j]=P;WB[j]=P*(1.-p);rs+=P;ccol[j]+=P;}
  for(int k=0;k<R;k++){const double* dk=drow[k];double s=0.;
   #pragma omp simd reduction(+:s)
   for(int j=0;j<n;j++)s+=dk[j]*PB[j];
   nadd(fl[k],fc[k],s);
   if(hess)for(int l=0;l<=k;l++){const double* dl=drow[l];double h=0.;
    #pragma omp simd reduction(+:h)
    for(int j=0;j<n;j++)h+=(dk[j]*WB[j])*dl[j];
    nadd(Hl[k*16+l],Hc[k*16+l],h);}}
  rr[i]=rs;nadd(v,vc,vr);
 }
 v+=vc;
 for(int k=0;k<R;k++){fl[k]+=fc[k];for(int l=0;l<=k;l++)Hl[k*16+l]+=Hc[k*16+l];}
 for(int k=0;k<R;k++){f[k]=fl[k];for(int l=0;l<R;l++)H[k*R+l]=hess?(l<=k?Hl[k*16+l]:Hl[l*16+k]):0.;}
 *value=v;
}

// generic_stats.observe dense pass (original coordinates): q = la + lb + G, P = U expit(q - log U),
// raw = scale C + scale a + scale b + sum_k scale w_k M_k. Outputs row, col, side[R], sums[8], min S, max comp.
extern "C" void gkkt(int m,int n,int R,const double* la,const double* lb,const double* G,const double* C,double scale,
 const double* ea,const double* eb,const double* w,const int64_t* Mp,const double* ca,const double* b,
 double* row,double* col,double* side,double* sums,double* minS,double* cmax){
 ftz(); const double** M=(const double**)Mp;
 std::vector<double> Pb(n),Rb(n),lgb(n);double* PB=Pb.data();double* RB=Rb.data();double* LG=lgb.data();
 for(int j=0;j<n;j++){col[j]=0.;LG[j]=std::log(b[j]);}
 for(int k=0;k<R;k++)side[k]=0.;
 double S0=0,S1=0,S2=0,S3=0,S4=0,S5=0,S6=0,S7=0,mn=INFINITY,cm=0.;
 for(int i=0;i<m;i++){const double* g=G+(ll)i*n;const double* c=C+(ll)i*n;double li=la[i],lu=std::log(ca[i]),ci=ca[i],sa=scale*ea[i],rs=0.;
  #pragma omp simd reduction(+:rs)
  for(int j=0;j<n;j++){double q=li+lb[j]+g[j];double z=q-(lu+LG[j]);double e=vexp(-std::fabs(z));double s=1./(1.+e);
   double P=ci*b[j]*(z>=0?s:e*s);PB[j]=P;RB[j]=scale*c[j]+sa+scale*eb[j];rs+=P;col[j]+=P;}
  row[i]=rs;
  for(int k=0;k<R;k++){const double* mk=M[k]+(ll)i*n;double wk=scale*w[k],sd=0.;
   #pragma omp simd reduction(+:sd)
   for(int j=0;j<n;j++){RB[j]+=wk*mk[j];sd+=PB[j]*mk[j];}
   side[k]+=sd;}
  double s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0,mi=INFINITY,cx=0.;
  #pragma omp simd reduction(+:s0,s1,s2,s3,s4,s5,s6,s7) reduction(min:mi) reduction(max:cx)
  for(int j=0;j<n;j++){double P=PB[j],raw=RB[j],U=ci*b[j];double Z=raw<0?-raw:0.,S=raw+Z,ps=P*S,uz=(P-U)*Z;
   s0+=P*(scale*c[j]);s1+=U*Z;s2+=P*P;s3+=U*U;double pm=P<0?P:0.;s4+=pm*pm;double pu=P-U>0?P-U:0.;s5+=pu*pu;
   double sm=S<0?S:0.;s6+=sm*sm;s7+=ps*ps+uz*uz;mi=S<mi?S:mi;double a1=std::fabs(ps),a2=std::fabs(uz);double am=a1>a2?a1:a2;cx=am>cx?am:cx;}
  S0+=s0;S1+=s1;S2+=s2;S3+=s3;S4+=s4;S5+=s5;S6+=s6;S7+=s7;mn=mi<mn?mi:mn;cm=cx>cm?cx:cm;}
 sums[0]=S0;sums[1]=S1;sums[2]=S2;sums[3]=S3;sums[4]=S4;sums[5]=S5;sums[6]=S6;sums[7]=S7;*minS=mn;*cmax=cm;
}
