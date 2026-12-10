// SIMD FP64 kernels for the CPU early steps of BPPA-BI (bounded vector route, no anchor, at most one
// row-wise side row). Same formulas as qform_roots.cpp, cpu_roots.cpp and engine_cap_cpu.cpp (qsums, kktb,
// rwroot) and generic_side.rowwise_project; the loops are written branch-free so that the compiler emits
// AVX-512 code (8 doubles per instruction), the exponential is the FP64 polynomial vexp of engine_cap_cpu
// (relative error ~1e-16), and the sums are SIMD reductions (reassociated FP64 sums). Iterates therefore
// agree with the scalar kernels to rounding level; each numerical criterion (root tolerance, KKT statistics,
// switch gate, FP64 certificate) is unchanged.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <vector>
#include <algorithm>
#include <xmmintrin.h>
#include <pmmintrin.h>
typedef long long ll;
static double now(){timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+1e-9*ts.tv_nsec;}
static inline void ftz(){_MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);_MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);}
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
// logistic sigma(q) = 1/(1+e^{-q}) without overflow
static inline double sig(double q){double e=vexp(-std::fabs(q));double s=1./(1.+e);return q>=0.?s:e*s;}

// Bounded marginal roots from potentials (generalises qroots: optional rank-one term s_out[i]*t_in[j], which is the
// row-wise side row coefficient sw_i * V_j). For output index i: x_ij = lout_i - gout_i + lin_j - gin_j - T*M_ij
// + s_i t_j; find v_i with sum_j win_j sigma(x_ij + v_i) = target_i/(cap*target_i) (= 1/cap), as in qroots.
extern "C" int vroots(const double* M,int rows,int cols,const double* lout,const double* lin,double T,const double* gout,
 const double* gin,const double* win,double wsum,double cap,const double* sout,const double* tin,const double* target,
 const double* initial,double tol,double deadline,double* answer,int64_t* count){
 ftz(); std::vector<double> Rv(cols),xv(cols),bv(cols);*count=0;double* R=Rv.data();double* X=xv.data();double* B=bv.data();
 for(int j=0;j<cols;j++)B[j]=lin[j]-gin[j];
 double ratio=1./(cap*wsum),center=std::log(ratio)-std::log1p(-ratio);
 for(int i=0;i<rows;i++){
  if((i&63)==0&&now()>=deadline)return -2;
  const double* c=M+(ll)i*cols;double s=lout[i]-gout[i],mx=-1e300,mn=1e300;
  if(sout){double si=sout[i];
   #pragma omp simd reduction(max:mx) reduction(min:mn)
   for(int j=0;j<cols;j++){double q=s+B[j]-T*c[j]+si*tin[j];X[j]=q;mx=q>mx?q:mx;mn=q<mn?q:mn;}}
  else{
   #pragma omp simd reduction(max:mx) reduction(min:mn)
   for(int j=0;j<cols;j++){double q=s+B[j]-T*c[j];X[j]=q;mx=q>mx?q:mx;mn=q<mn?q:mn;}}
  double lo=center-mx,hi=center-mn,v=std::max(lo,std::min(hi,initial[i])),v0=v,goal=target[i]/(cap*target[i]);
  #pragma omp simd
  for(int j=0;j<cols;j++)R[j]=vexp(-(X[j]+v0));
  bool done=false;
  for(int it=0;it<180;it++){
   double diff=v-v0;
   if(std::fabs(diff)>20.){v0=v;diff=0.;
    #pragma omp simd
    for(int j=0;j<cols;j++)R[j]=vexp(-(X[j]+v0));}
   double g=std::exp(-diff),mass=0.,der=0.;
   #pragma omp simd reduction(+:mass,der)
   for(int j=0;j<cols;j++){double t=R[j]*g;double p=1./(1.+t);double w=win[j]*p;mass+=w;der+=w*(1.-p);}
   ++*count;double f=mass-goal;
   if(std::fabs(f)<=tol*goal){done=true;break;}
   if(f<0)lo=v;if(f>0)hi=v;
   double trial=v-f/std::max(der,1e-300);
   bool safe=trial>lo&&trial<hi&&std::isfinite(trial)&&it%3!=2;
   v=safe?trial:(lo+hi)*.5;
  }
  answer[i]=v;if(!done)return i+1;
 }
 return 0;
}

// cpu_roots.roots34 with the same Newton/bisection rule; Q, U dense row blocks.
extern "C" int roots34v(const double* Q,const double* U,const double* target,const double* initial,const double* lower,
 const double* upper,int rows,int cols,double tol,double deadline,int forced,double* answer,int64_t* count){
 ftz(); std::vector<double> Rv(cols);double* R=Rv.data();*count=0;
 for(int i=0;i<rows;i++){
  if(now()>=deadline)return -2;
  const double* q=Q+(ll)i*cols;const double* u=U+(ll)i*cols;
  double lo=lower[i],hi=upper[i],v=std::max(lo,std::min(hi,initial[i])),v0=v;
  #pragma omp simd
  for(int j=0;j<cols;j++)R[j]=vexp(-(q[j]+v0));
  bool done=false;
  for(int it=0;it<180;it++){
   double diff=v-v0;
   if(std::fabs(diff)>20.){v0=v;diff=0.;
    #pragma omp simd
    for(int j=0;j<cols;j++)R[j]=vexp(-(q[j]+v0));}
   double g=std::exp(-diff),mass=0.,der=0.;
   #pragma omp simd reduction(+:mass,der)
   for(int j=0;j<cols;j++){double t=R[j]*g;double p=1./(1.+t);double w=u[j]*p;mass+=w;der+=w*(1.-p);}
   ++*count;double f=mass-target[i];
   if(std::fabs(f)<=tol*target[i]){done=true;break;}
   if(f<0)lo=v;if(f>0)hi=v;
   double trial=v-f/std::max(der,1e-300);
   bool safe=trial>lo&&trial<hi&&std::isfinite(trial)&&(!forced||it%3!=2);
   v=safe?trial:(lo+hi)*.5;
  }
  answer[i]=v;if(!done)return i+1;
 }
 return 0;
}

// Row sums, column sums and row-wise side values of P = U sigma(theta) (qsums / qstats).
extern "C" void vsums(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,const double* C,
 const double* a,const double* b,double cap,double* row,double* col,double* side){
 ftz(); std::vector<double> lg(n);for(int j=0;j<n;j++){lg[j]=std::log(b[j]);col[j]=0.;}
 const double* LG=lg.data();
 for(int i=0;i<m;i++){const double* c=C+(ll)i*n;double lu=std::log(cap*a[i]),li=la[i]-lu,si=sw?sw[i]:0.,ua=cap*a[i],r=0.,sd=0.;
  if(V){
   #pragma omp simd reduction(+:r,sd)
   for(int j=0;j<n;j++){double x=li+lb[j]+si*V[j]-T*c[j]-LG[j];double P=ua*b[j]*sig(x);r+=P;sd+=P*V[j];col[j]+=P;}}
  else{
   #pragma omp simd reduction(+:r)
   for(int j=0;j<n;j++){double x=li+lb[j]-T*c[j]-LG[j];double P=ua*b[j]*sig(x);r+=P;col[j]+=P;}}
  row[i]=r;if(side)side[i]=sd;}
}

// engine_cap_cpu.kktb (12 per-row statistics of the bounded vector route, cheap.observe layout), SIMD.
extern "C" void vkkt(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,const double* C,
 const double* a,const double* b,const double* aa,const double* bb,const double* w,double scale,double cap,double* col,double* out){
 ftz(); std::vector<double> lg(n),zv(n);for(int j=0;j<n;j++){lg[j]=std::log(b[j]);col[j]=0.;zv[j]=0.;}
 const double* LG=lg.data();const double* Vz=V?V:zv.data();
 for(int i=0;i<m;i++){const double* c=C+(ll)i*n;double lu=std::log(cap*a[i]);
  double li=la[i]-lu,si=sw?sw[i]:0.,wi=(sw&&w)?w[i]:0.,ai=aa[i],ua=cap*a[i];
  double v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v9=0,v10=0,v11=0;
  #pragma omp simd reduction(+:v0,v1,v2,v3,v4,v5,v6,v10) reduction(max:v9,v11)
  for(int j=0;j<n;j++){double mm=Vz[j];double x=li+lb[j]+si*mm-T*c[j]-LG[j];double U=ua*b[j];
   double P=U*sig(x);
   double raw=scale*(c[j]+ai+bb[j]+wi*mm);double Z=raw<0?-raw:0.,S=raw+Z,ps=P*S,uz=(P-U)*Z;
   v0+=P;v1+=scale*P*c[j];v2+=U*Z;v3+=ps*ps+uz*uz;v4+=P*P;
   double pm=P<0?P:0.;v5+=pm*pm;double pu=P-U>0?P-U:0.;v6+=pu*pu;
   double aps=std::fabs(ps),auz=std::fabs(uz);double cm=aps>auz?aps:auz;v9=v9>cm?v9:cm;v10+=P*mm;
   v11=v11>Z?v11:Z;col[j]+=P;}
  double* o=out+(ll)i*12;o[0]=v0;o[1]=v1;o[2]=v2;o[3]=v3;o[4]=v4;o[5]=v5;o[6]=v6;o[7]=0.;o[8]=0.;o[9]=v9;o[10]=v10;o[11]=v11;}
}

// qform qkkt (bound-only layout: o[5]=o[7]=o[8]=o[10]=0, o[11]=max(v11,0)), SIMD.
extern "C" void vqkkt(const double* C,int m,int n,const double* la,const double* lb,double T,const double* ga,const double* gb,
 const double* a,const double* b,double cap,const double* aa,const double* bb,double scale,double* st,double* col){
 ftz(); for(int j=0;j<n;j++)col[j]=0.;
 for(int i=0;i<m;i++){
  const double* c=C+(ll)i*n;double s=la[i]-ga[i],ui=cap*a[i],ai=aa[i];
  double v0=0,v1=0,v2=0,v3=0,v4=0,v6=0,v9=0,v11=0;
  #pragma omp simd reduction(+:v0,v1,v2,v3,v4,v6) reduction(max:v9,v11)
  for(int j=0;j<n;j++){
   double q=s+lb[j]-gb[j]-T*c[j];
   double U=ui*b[j],P=U*sig(q);
   double raw=scale*(c[j]+ai+bb[j]),Z=std::max(-raw,0.),S=raw+Z,ps=P*S,uz=(P-U)*Z;
   v0+=P;v1+=scale*P*c[j];v2+=U*Z;v3+=ps*ps+uz*uz;v4+=P*P;
   double over=std::max(P-U,0.);v6+=over*over;
   double aps=std::fabs(ps),auz=std::fabs(uz);double cm=aps>auz?aps:auz;v9=v9>cm?v9:cm;double nr=-raw;v11=v11>nr?v11:nr;col[j]+=P;
  }
  double* o=st+(ll)i*12;
  o[0]=v0;o[1]=v1;o[2]=v2;o[3]=v3;o[4]=v4;o[5]=0.;o[6]=v6;o[7]=0.;o[8]=0.;o[9]=v9;o[10]=0.;o[11]=std::max(v11,0.);
 }
}

// engine_cap_cpu.rwroot (row-wise equality side root on the nonzero columns of g), SIMD inner loops.
extern "C" int vrwroot(int m,int n,int na,const int* cols,const double* la,const double* lb,const double* sw,const double* g,
 double T,const double* C,double kappa,const double* a,const double* b,double* x,double tol,int maxit,
 double* rr,double* cc,double* sv,int* iters){
 ftz(); int bad=0; std::vector<double> zv(na),uv(na),gv(na),lg(n);double* z=zv.data();double* u=uv.data();double* gg=gv.data();
 for(int j=0;j<n;j++){lg[j]=std::log(b[j]);cc[j]=0.;}
 const double* LG=lg.data();
 for(int i=0;i<m;i++){
  const double* c=C+(ll)i*n;double lu=std::log(kappa*a[i]),li=la[i],si=sw[i],ka=kappa*a[i];
  #pragma omp simd
  for(int k=0;k<na;k++){int j=cols[k];gg[k]=g[j];z[k]=li+lb[j]+si*g[j]-T*c[j]-lu-LG[j];u[k]=ka*b[j];}
  double xv=x[i],lo=-INFINITY,hi=INFINITY,ti=tol*a[i],f=0.;int it;
  for(it=0;it<maxit;it++){
   double ff=0.,der=0.;
   #pragma omp simd reduction(+:ff,der)
   for(int k=0;k<na;k++){double e=vexp(-(z[k]-xv*gg[k]));double p=1./(1.+e),P=u[k]*p;ff+=P*gg[k];der-=P*(1.-p)*gg[k]*gg[k];}
   f=ff;if(std::fabs(f)<=ti)break;
   if(f>0)lo=xv;if(f<0)hi=xv;
   double dd=der<-1e-300?der:-1e-300,trial=xv-f/dd;
   bool ok=std::isfinite(trial)&&trial>lo&&trial<hi;
   double fb=(std::isfinite(lo)&&std::isfinite(hi))?(lo+hi)/2:xv+(f>0?1.:-1.)*(std::fabs(xv)>1.?std::fabs(xv):1.);
   xv=ok?trial:fb;}
  if(it>=maxit)bad++;
  iters[i]=it+1;x[i]=xv;sv[i]=f;
  double s=0.,sx=si-xv;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++){double zz=li+lb[j]+sx*g[j]-T*c[j]-lu-LG[j];double P=ka*b[j]/(1.+vexp(-zz));s+=P;cc[j]+=P;}
  rr[i]=s;}
 return bad;
}

// generic_side.rowwise_project (one row-wise row, sense eq or le, arbitrary rhs), one row at a time; same Newton,
// bracket and fallback rule as the numpy block loop (rows that are done keep their value there as well).
extern "C" int vrwproj(int m,int n,const double* la,const double* lb,const double* sw,const double* g,double T,const double* C,
 double cap,const double* a,const double* b,const double* rhs,int le,const double* x0,double* x,double* rr,double* cc,
 double* sv,int* iters,int* inact,double deadline){
 ftz(); std::vector<double> zv(n),lg(n),Pv(n),pv(n);double* z=zv.data();double* P=Pv.data();double* pr=pv.data();
 for(int j=0;j<n;j++){lg[j]=std::log(b[j]);cc[j]=0.;}
 const double* LG=lg.data();int bad=0;
 for(int i=0;i<m;i++){
  if((i&63)==0&&now()>=deadline)return -2;
  const double* c=C+(ll)i*n;double lu=std::log(cap*a[i]),li=la[i]-lu,si=sw[i],ua=cap*a[i];
  #pragma omp simd
  for(int j=0;j<n;j++)z[j]=li+lb[j]+si*g[j]-T*c[j]-LG[j];
  double xi=x0[i],lo=-INFINITY,hi=INFINITY;bool inactive=false;
  if(le){double f0=0.;
   #pragma omp simd reduction(+:f0)
   for(int j=0;j<n;j++)f0+=ua*b[j]*sig(z[j])*g[j];
   f0-=rhs[i];inactive=f0<=0.;lo=0.;xi=inactive?0.:std::max(xi,0.);}
  double f=0.;int it;bool done=false;
  for(it=0;it<160;it++){
   double ff=0.,der=0.;
   #pragma omp simd reduction(+:ff,der)
   for(int j=0;j<n;j++){double p=sig(z[j]-xi*g[j]);double PP=ua*b[j]*p;P[j]=PP;ff+=PP*g[j];der-=PP*(1.-p)*g[j]*g[j];}
   f=ff-rhs[i];done=std::fabs(f)<=1e-11*a[i]||inactive;
   if(done)break;
   if(f>0)lo=xi;if(f<0)hi=xi;
   double trial=xi-f/std::min(der,-1e-300);bool safe=std::isfinite(trial)&&trial>lo&&trial<hi;
   double fb=(std::isfinite(lo)&&std::isfinite(hi))?(lo+hi)/2:xi+(f>0?1.:-1.)*std::max(1.,std::fabs(xi));
   if(le)fb=std::max(fb,0.);
   xi=safe?trial:fb;}
  if(!done)bad++;
  double s=0.;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++){s+=P[j];cc[j]+=P[j];}
  x[i]=xi;rr[i]=s;sv[i]=le?std::max(f,0.):f;iters[i]=it+1;inact[i]=inactive;}
 return bad;
}

// Dense export of the bounded vector route: P = U sigma(theta), Z = max(-raw,0), raw = scale*C + a_i + b_j + w_i V_j.
extern "C" void vpoint(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,const double* C,
 const double* a,const double* b,double cap,double scale,const double* aa,const double* bb,const double* ww,double* P,double* Z){
 ftz(); std::vector<double> lg(n),zv(n);for(int j=0;j<n;j++){lg[j]=std::log(b[j]);zv[j]=0.;}
 const double* LG=lg.data();const double* Vz=V?V:zv.data();
 for(int i=0;i<m;i++){const double* c=C+(ll)i*n;double lu=std::log(cap*a[i]),li=la[i]-lu,si=sw?sw[i]:0.,ua=cap*a[i],ai=aa[i],wi=ww?ww[i]:0.;
  double* p=P+(ll)i*n;double* zz=Z+(ll)i*n;
  #pragma omp simd
  for(int j=0;j<n;j++){double x=li+lb[j]+si*Vz[j]-T*c[j]-LG[j];p[j]=ua*b[j]*sig(x);double raw=scale*c[j]+ai+bb[j]+wi*Vz[j];zz[j]=raw<0.?-raw:0.;}}
}

// One coordinate stage of the exact separable log contraction (vendor/grid/kernels._stage) for modes 0, 1 and 3,
// with the per-line maxima mx[x,p] precomputed (distance_max). Vectorised over q; w = 0 terms add nothing, so the
// numba loop's skip is not needed for these modes. Mode 2 (sequential running mean) stays in numba.
extern "C" void vstage(int L,const double* H,const double* E1,const double* E2,const double* E22,const double* M,const double* V,
 const double* pen,const double* D1,const double* D2,const double* MX,int mode,double* out,double* o1,double* o2,double* o22,
 double* om,double* ov){
 ftz();
 for(int x=0;x<L;x++){const double* h=H+(ll)x*L;
  for(int p=0;p<L;p++){double mx=MX[(ll)x*L+p];ll o=(ll)x*L+p;
   if(!std::isfinite(mx)){out[o]=-INFINITY;o1[o]=o2[o]=o22[o]=om[o]=ov[o]=0.;continue;}
   const double* pp=pen+(ll)p*L;double total=0.;
   if(mode==0){
    #pragma omp simd reduction(+:total)
    for(int q=0;q<L;q++)total+=vexp(h[q]-pp[q]-mx);
    o1[o]=o2[o]=o22[o]=om[o]=ov[o]=0.;}
   else if(mode==1){const double* e1=E1+(ll)x*L;const double* e2=E2+(ll)x*L;const double* e22=E22+(ll)x*L;
    const double* d1=D1+(ll)p*L;const double* d2=D2+(ll)p*L;double s1=0.,s2=0.,s22=0.;
    #pragma omp simd reduction(+:total,s1,s2,s22)
    for(int q=0;q<L;q++){double w=vexp(h[q]-pp[q]-mx);double c1=d1[q],c2=d2[q];total+=w;s1+=w*(e1[q]+c1);s2+=w*(e2[q]+c2);
     s22+=w*(e22[q]+2*c2*e2[q]+c2*c2);}
    o1[o]=s1/total;o2[o]=s2/total;o22[o]=s22/total;om[o]=ov[o]=0.;}
   else{const double* mm=M+(ll)x*L;const double* vv=V+(ll)x*L;const double* d2=D2+(ll)p*L;double sm=0.,sv=0.;
    #pragma omp simd reduction(+:total,sm,sv)
    for(int q=0;q<L;q++){double w=vexp(h[q]-pp[q]-mx);total+=w;sm+=w*mm[q];sv+=w*(vv[q]+d2[q]*mm[q]);}
    om[o]=sm/total;ov[o]=sv/total;o1[o]=o2[o]=o22[o]=0.;}
   out[o]=mx+std::log(total);
  }}
}

// Blocked transpose (16 x 16 tiles, contiguous stores). B (n x m) = A^T.
extern "C" void vtranspose(const double* A,int m,int n,double* B){
 const int bs=16;
 for(int i0=0;i0<m;i0+=bs)for(int j0=0;j0<n;j0+=bs){int i1=std::min(m,i0+bs),j1=std::min(n,j0+bs);
  for(int j=j0;j<j1;j++)for(int i=i0;i<i1;i++)B[(ll)j*m+i]=A[(ll)i*n+j];}
}

// dup.certificate dense pass on the CPU (original instance, all rows at once): S_ij = C_ij + A_i + B_j [+ XR_i (V_j - X_i)]
// + sum_r W_r D_r(i,j) in the association of engine Model.S; po += sum C P, val_r += sum D_r P, rwv_i = sum_j G_ij P_ij,
// neg2 += sum min(S,0)^2. C dense (C) or rank one (cf, cg); D_r dense (Mp[r]) or rank one (fp[r], gp[r]).
extern "C" void dcert(int m,int n,int R,const double* P,const double* C,const double* cf,const double* cg,const long long* Mp,
 const long long* fp,const long long* gp,int hasG,const double* V,const double* X,const double* A,const double* B,const double* XR,
 const double* W,double* po,double* val,double* rwv,double* neg2){
 std::vector<double> sv(n),cv(n);double* S=sv.data();double* CV=cv.data();double tpo=0.,tng=0.;std::vector<double> tv(R>0?R:1,0.);
 for(int i=0;i<m;i++){const double* p=P+(ll)i*n;
  if(C){const double* c=C+(ll)i*n;
   #pragma omp simd
   for(int j=0;j<n;j++){CV[j]=c[j];S[j]=(c[j]+A[i])+B[j];}}
  else{double fi=cf[i];
   #pragma omp simd
   for(int j=0;j<n;j++){CV[j]=fi*cg[j];S[j]=(CV[j]+A[i])+B[j];}}
  if(hasG){double x=XR[i],xi=X[i],g=0.;
   #pragma omp simd reduction(+:g)
   for(int j=0;j<n;j++){double G=V[j]-xi;S[j]=S[j]+x*G;g+=G*p[j];}
   rwv[i]=g;}
  double ps=0.;
  #pragma omp simd reduction(+:ps)
  for(int j=0;j<n;j++)ps+=CV[j]*p[j];
  tpo+=ps;
  for(int r=0;r<R;r++){double w=W[r],s=0.;
   if(Mp[r]){const double* M=(const double*)Mp[r]+(ll)i*n;
    #pragma omp simd reduction(+:s)
    for(int j=0;j<n;j++){S[j]=S[j]+w*M[j];s+=M[j]*p[j];}}
   else{double fi=((const double*)fp[r])[i];const double* g=(const double*)gp[r];
    #pragma omp simd reduction(+:s)
    for(int j=0;j<n;j++){double d=fi*g[j];S[j]=S[j]+w*d;s+=d*p[j];}}
   tv[r]+=s;}
  double ng=0.;
  #pragma omp simd reduction(+:ng)
  for(int j=0;j<n;j++){double s=S[j]<0.?S[j]:0.;ng+=s*s;}
  tng+=ng;}
 *po=tpo;*neg2=tng;for(int r=0;r<R;r++)val[r]=tv[r];
}

// dup.Reduced.expand on the CPU: out_ij = Pred[rc_i, cc_j] * fa_i * fb_j (same two products as the numpy expression).
extern "C" void dexpand(int m,int n,int K,const double* Pred,const long long* rc,const long long* cc,const double* fa,const double* fb,double* out){
 for(int i=0;i<m;i++){const double* pr=Pred+(ll)rc[i]*K;double* o=out+(ll)i*n;double f=fa[i];
  #pragma omp simd
  for(int j=0;j<n;j++)o[j]=pr[cc[j]]*f*fb[j];}
}

// Lifted row-wise inequalities. The slack state is read-only until Python commits the accepted increment.
extern "C" int vrwproj_slack(int m, int n, const double* la, const double* lb, const double* sw,
 const double* g, double T, const double* C, double cap, const double* a, const double* b,
 const double* rhs, const double* x0, const double* log_s, const double* gamma,
 double* x, double* rr, double* cc, double* sv, double* abs_f, int* iters, double deadline){
 ftz();
 std::vector<double> zv(n), lg(n), Pv(n);
 double* z = zv.data();
 double* P = Pv.data();
 for(int j = 0; j < n; j++){
  lg[j] = std::log(b[j]);
  cc[j] = 0.;
 }
 const double* LG = lg.data();
 for(int i = 0; i < m; i++){
  if((i & 63) == 0 && now() >= deadline) return -2;
  const double* c = C + (ll)i*n;
  const double ua = cap*a[i], li = la[i] - std::log(ua), si = sw[i];
  #pragma omp simd
  for(int j = 0; j < n; j++) z[j] = li + lb[j] + si*g[j] - T*c[j] - LG[j];

  double xi = x0[i], lo = -INFINITY, hi = INFINITY;
  double plan_f = 0., f = 0.;
  int it;
  for(it = 0; it < 160; it++){
   if(!std::isfinite(xi)) return i + 1;
   double ff = 0., der = 0.;
   #pragma omp simd reduction(+:ff,der)
   for(int j = 0; j < n; j++){
    double p = sig(z[j] - xi*g[j]);
    double PP = ua*b[j]*p;
    P[j] = PP;
    ff += PP*g[j];
    der -= PP*(1. - p)*g[j]*g[j];
   }
   // Evaluate RowSlack.value and RowSlack.deriv in the native loop.
   double slack = std::exp(log_s[i] - xi/gamma[i]);
   plan_f = ff - rhs[i];
   f = plan_f + slack;
   if(std::fabs(f) <= 1e-11*a[i]) break;
   der -= slack/gamma[i];
   if(f > 0.) lo = xi;
   if(f < 0.) hi = xi;
   // slack-only step (upper bracket with s(xs) = c - A(P(xi)) when f > 0 and that gap is positive).
   if(f > 0. && plan_f < 0.){
    double xs = gamma[i]*(log_s[i] - std::log(-plan_f));
    if(xs > xi && xs < hi){ xi = xs; continue; }   // trial only; the sign at xs sets the bracket
   }
   double trial = xi - f/std::min(der, -1e-300);
   bool safe = std::isfinite(trial) && trial > lo && trial < hi;
   double fb = (std::isfinite(lo) && std::isfinite(hi)) ? (lo + hi)/2 :
               xi + (f > 0. ? 1. : -1.)*std::max(1., std::fabs(xi));
   xi = safe ? trial : fb;
  }
  if(it == 160) return i + 1;

  double mass = 0.;
  #pragma omp simd reduction(+:mass)
  for(int j = 0; j < n; j++){
   mass += P[j];
   cc[j] += P[j];
  }
  x[i] = xi;
  rr[i] = mass;
  sv[i] = std::max(plan_f, 0.);
  abs_f[i] = std::fabs(f);
  iters[i] = it + 1;
 }
 return 0;
}
