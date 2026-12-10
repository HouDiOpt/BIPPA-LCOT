// CPU (one thread) versions of the engine's fused CUDA kernels (engine.KSRC), same names and arguments.
// F is sorted by row; Fi, Fj int32; D is R x nF row-major. exp via side_fast's vexp (no subnormal results).
#include <cmath>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <xmmintrin.h>
#include <pmmintrin.h>
#endif
typedef long long ll;
static inline void ftz(){
#if defined(__x86_64__)
 _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_ON);
 _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_ON);
#endif
}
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
extern "C++" {
// log1p(e) for e in [0,1] (u = 1+e, fdlibm log kernel, |error| < 1 ulp, plus the log1p correction).
#pragma omp declare simd notinbranch
static inline double vlog1p01(double e){
 double u=1.+e,c=(e-(u-1.))/u;bool big=u>1.4142135623730951;double k=big?1.:0.;double f=(big?u*.5:u)-1.;
 double hfsq=.5*f*f,s=f/(2.+f),z=s*s,w=z*z;
 double R=z*(6.666666666666735130e-01+w*(2.857142874366239149e-01+w*(1.818357216161805012e-01+w*1.479819860511658591e-01)))
        +w*(3.999999999940941908e-01+w*(2.222219843214978396e-01+w*1.531383769920937332e-01));
 return k*6.93147180369123816490e-01+((f-(hfsq-s*(hfsq+R)))+(k*1.90821492927058770002e-10+c));
}
template<int RR,int HG> static void pcomp_t(ll nF,int R_,const int* Fi,const int* Fj,const double* base,const double* ua,
 const double* ub,const double* ux,const double* uv,const double* G,const double* D,double* P){
 const int R=RR<0?R_:RR;
 // two passes (exponent into P, then vexp in place): the fused gather + vexp loop does not vectorise
 for(ll e=0;e<nF;e++){int i=Fi[e];double z=base[e]-ua[i]-ub[Fj[e]];if(HG)z-=ux[i]*G[e];
  for(int k=0;k<R;k++)z-=uv[k]*D[(ll)k*nF+e];P[e]=z;}
 #pragma omp simd
 for(ll e=0;e<nF;e++){double z=P[e];P[e]=vexp(z<700.?z:700.);}
}
}
#define DISPATCH(F,R,HG,ARGS) do{ if(HG){switch(R){case 0:F<0,1>ARGS;break;case 1:F<1,1>ARGS;break;case 2:F<2,1>ARGS;break;\
 case 3:F<3,1>ARGS;break;default:F<-1,1>ARGS;}} else {switch(R){case 0:F<0,0>ARGS;break;case 1:F<1,0>ARGS;break;\
 case 2:F<2,0>ARGS;break;case 3:F<3,0>ARGS;break;default:F<-1,0>ARGS;}} }while(0)
void pcomp(ll nF,int R,int hasG,const int* Fi,const int* Fj,const double* base,const double* ua,const double* ub,
 const double* ux,const double* uv,const double* G,const double* D,double* P){
 ftz(); DISPATCH(pcomp_t,R,hasG,(nF,R,Fi,Fj,base,ua,ub,ux,uv,G,D,P));
}
void dz(ll nF,int R,int hasG,const int* Fi,const int* Fj,const double* da,const double* db,const double* dx,
 const double* dv,const double* G,const double* D,double* out){
 double mx=out[0];
 for(ll e=0;e<nF;e++){int i=Fi[e];double z=da[i]+db[Fj[e]];if(hasG)z+=dx[i]*G[e];
  for(int k=0;k<R;k++)z+=dv[k]*D[(ll)k*nF+e];z=std::fabs(z);mx=z>mx?z:mx;}
 out[0]=mx;
}
extern "C++" {
template<int RR,int HG> static void tcomp_t(ll nF,int R_,const int* Fj,const double* P,const double* D,const double* yb,
 const double* yv,double* t){
 const int R=RR<0?R_:RR;
 #pragma omp simd
 for(ll e=0;e<nF;e++){double s=yb[Fj[e]];for(int k=0;k<R;k++)s+=yv[k]*D[(ll)k*nF+e];t[e]=P[e]*s;}
}
}
void tcomp(ll nF,int R,const int* Fj,const double* P,const double* D,const double* yb,const double* yv,double* t){
 DISPATCH(tcomp_t,R,0,(nF,R,Fj,P,D,yb,yv,t));
}
void t2comp(ll nF,int hasG,const int* Fi,const double* P,const double* G,const double* z0,const double* z1,double* t){
 for(ll e=0;e<nF;e++){int i=Fi[e];double s=z0[i];if(hasG)s+=z1[i]*G[e];t[e]-=P[e]*s;}
}
void seglse(const double* x,const ll* ptr,const int* perm,int useperm,int nseg,double* out){
 ftz();
 for(int w=0;w<nseg;w++){double mx=-INFINITY,s=0.;
  for(ll e=ptr[w];e<ptr[w+1];e++){double v=x[useperm?perm[e]:e];mx=v>mx?v:mx;}
  if(mx==-INFINITY){out[w]=-INFINITY;continue;}
  for(ll e=ptr[w];e<ptr[w+1];e++)s+=vexp(x[useperm?perm[e]:e]-mx);
  out[w]=mx+std::log(s);}
}
void quadk(ll nF,int hasG,const int* Fi,const double* P,const double* G,const double* i11,const double* i12,
 const double* i22,double* out){
 for(ll e=0;e<nF;e++){int i=Fi[e];double p=P[e];double v=i11[i];if(hasG){double g=G[e];v+=2*i12[i]*g+i22[i]*g*g;}out[e]=p*p*v;}
}
void lmap(ll nF,int hasG,const int* Fi,const double* P,const double* G,const double* z0,const double* z1,double* out){
 for(ll e=0;e<nF;e++){int i=Fi[e];double v=z0[i];if(hasG)v+=z1[i]*G[e];out[e]=P[e]*v;}
}
void scatadd(ll nF,const int* idx,const double* x,double* out){
 for(ll e=0;e<nF;e++)out[idx[e]]+=x[e];
}
void segsum(const double* x,const ll* ptr,const int* perm,int useperm,int nseg,double* out){
 // SIMD reductions (gathers through perm)
 if(useperm){for(int w=0;w<nseg;w++){double s=0.;
   #pragma omp simd reduction(+:s)
   for(ll e=ptr[w];e<ptr[w+1];e++)s+=x[perm[e]];out[w]=s;}}
 else{for(int w=0;w<nseg;w++){double s=0.;
   #pragma omp simd reduction(+:s)
   for(ll e=ptr[w];e<ptr[w+1];e++)s+=x[e];out[w]=s;}}
}
}

// Dense pricing / certificate pass over all m*n entries without forming S:
// S_ij = C_ij + A_i + B_j + XR_i (V_j - X_i) + sum_r W_r D_r(i,j), C and D_r dense (row-major) or rank one (f_i g_j).
// Entries off F (F row-sorted, columns ascending within a row) with S < thr are written to keys/vals up to cap;
// returns their count. neg2 += sum over ALL entries of min(S, 0)^2; smin = min S over the reported entries.
extern "C" ll price(int m,int n,const double* C,const double* cf,const double* cg,int R,const ll* Mp,const ll* fp,const ll* gp,
 const double* W,int hasG,const double* V,const double* X,const double* XR,const double* A,const double* B,
 const ll* rptr,const int* Fj,double thr,ll* keys,double* vals,ll cap,double* smin,double* neg2){
 ftz();
 ll cnt=0;double sm=0.,ng=0.;
 double* row=new double[n];
 for(int i=0;i<m;i++){
  if(C){const double* c=C+(ll)i*n;for(int j=0;j<n;j++)row[j]=c[j]+B[j];}
  else{double fi=cf[i];for(int j=0;j<n;j++)row[j]=fi*cg[j]+B[j];}
  double ai=A[i];
  if(hasG){double x=XR[i],xi=X[i];ai-=x*xi;for(int j=0;j<n;j++)row[j]+=x*V[j];}
  for(int r=0;r<R;r++){double w=W[r];if(w==0.)continue;
   if(Mp[r]){const double* M=(const double*)Mp[r]+(ll)i*n;for(int j=0;j<n;j++)row[j]+=w*M[j];}
   else{const double* f=(const double*)fp[r];const double* g=(const double*)gp[r];double wf=w*f[i];for(int j=0;j<n;j++)row[j]+=wf*g[j];}}
  ll e=rptr[i],ee=rptr[i+1];
  for(int j=0;j<n;j++){double s=row[j]+ai;if(s<0.)ng+=s*s;
   if(s<thr){while(e<ee&&Fj[e]<j)e++;
    if(!(e<ee&&Fj[e]==j)){if(cnt<cap){keys[cnt]=(ll)i*n+j;vals[cnt]=s;}cnt++;if(s<sm)sm=s;}}}
 }
 delete[] row;*smin=sm;*neg2+=ng;return cnt;
}

// ---- fused row-ordered passes of the CPU Newton step (F sorted by row, rptr[m] = nF) ----
extern "C" {
// Newton statistics in one pass: row_i, col_j (+=), rowG_i, rowGG_i, RD0[k m + i] = sum_row P D_k,
// RG[k m + i] = sum_row P G D_k, sd2[k] += sum P D_k^2; returns #entries with P >= keep a_i.
ll stat(int m,int R,int hasG,const ll* rptr,const int* Fj,const double* P,const double* G,const double* D,const double* a,
 double keep,double* row,double* col,double* rowG,double* rowGG,double* RD0,double* RG,double* sd2){
 ll nF=rptr[m],cnt=0;double* acc=new double[3*(R>0?R:1)];
 for(int i=0;i<m;i++){double s=0.,sg=0.,sgg=0.,th=keep*a[i];for(int k=0;k<3*R;k++)acc[k]=0.;
  for(ll e=rptr[i];e<rptr[i+1];e++){double p=P[e];s+=p;col[Fj[e]]+=p;cnt+=p>=th;double pg=0.;
   if(hasG){double g=G[e];pg=p*g;sg+=pg;sgg+=pg*g;}
   for(int k=0;k<R;k++){double d=D[(ll)k*nF+e],pd=p*d;acc[k]+=pd;acc[R+k]+=pd*d;acc[2*R+k]+=pg*d;}}
  row[i]=s;if(hasG){rowG[i]=sg;rowGG[i]=sgg;}
  for(int k=0;k<R;k++){RD0[(ll)k*m+i]=acc[k];sd2[k]+=acc[R+k];RG[(ll)k*m+i]=acc[2*R+k];}}
 delete[] acc;return cnt;
}
// Schur product in one pass: t_e = P_e (yb_j + yv.D_e); (r0, r1)_i = row sums of (t, t Ge); z = L_i^-1 r;
// u_e = t_e - P_e (z0_i + z1_i Ge_e); oc_j += u_e, ov_k += D_ke u_e (oc, ov zeroed by the caller).
}
template<int RR,int HG> static void sx_t(int m,int R_,const ll* rptr,const int* Fj,const double* P,const double* D,const double* Ge,
 const double* i11,const double* i12,const double* i22,const double* yb,const double* yv,double* oc,double* ov){
 const int R=RR<0?R_:RR;ll nF=rptr[m];double acc[8]={0,0,0,0,0,0,0,0};double* av=RR<0?new double[R>0?R:1]():acc;
 double y[8];for(int k=0;k<(R<8?R:8);k++)y[k]=yv[k];const double* yy=RR<0?yv:y;
 for(int i=0;i<m;i++){double r0=0.,r1=0.;ll s=rptr[i],ee=rptr[i+1];
  #pragma omp simd reduction(+:r0,r1)
  for(ll e=s;e<ee;e++){double t=yb[Fj[e]];for(int k=0;k<R;k++)t+=yy[k]*D[(ll)k*nF+e];t*=P[e];r0+=t;if(HG)r1+=t*Ge[e];}
  double z0=i11[i]*r0+i12[i]*r1,z1=i12[i]*r0+i22[i]*r1;
  for(ll e=s;e<ee;e++){double t=yb[Fj[e]];for(int k=0;k<R;k++)t+=yy[k]*D[(ll)k*nF+e];double p=P[e];
   double u=p*t-p*(z0+(HG?z1*Ge[e]:0.));oc[Fj[e]]+=u;for(int k=0;k<R;k++)av[k]+=D[(ll)k*nF+e]*u;}}
 for(int k=0;k<R;k++)ov[k]+=av[k];if(RR<0)delete[] av;
}
extern "C" {
void sx(int m,int R,int hasG,const ll* rptr,const int* Fj,const double* P,const double* D,const double* Ge,
 const double* i11,const double* i12,const double* i22,const double* yb,const double* yv,double* oc,double* ov){
 DISPATCH(sx_t,R,hasG,(m,R,rptr,Fj,P,D,Ge,i11,i12,i22,yb,yv,oc,ov));
}
// Jacobi diagonal piece: oc_j += P_e^2 (i11_i + 2 i12_i Ge_e + i22_i Ge_e^2).
void quadcol(int m,int hasG,const ll* rptr,const int* Fj,const double* P,const double* Ge,const double* i11,
 const double* i12,const double* i22,double* oc){
 for(int i=0;i<m;i++){double a=i11[i],b=i12[i],c=i22[i];
  for(ll e=rptr[i];e<rptr[i+1];e++){double p=P[e],v=a;if(hasG){double g=Ge[e];v+=2*b*g+c*g*g;}oc[Fj[e]]+=p*p*v;}}
}
// reduced cost on F: out_e = c_e + A_i + B_j + XR_i G_e + W.D_e.
void sval(int m,int R,int hasG,const ll* rptr,const int* Fj,const double* c,const double* A,const double* B,const double* XR,
 const double* W,const double* G,const double* D,double* out){
 ll nF=rptr[m];
 for(int i=0;i<m;i++){double ai=A[i],xi=hasG?XR[i]:0.;
  for(ll e=rptr[i];e<rptr[i+1];e++){double s=c[e]+ai+B[Fj[e]];if(hasG)s+=xi*G[e];for(int k=0;k<R;k++)s+=W[k]*D[(ll)k*nF+e];out[e]=s;}}
}
}
extern "C" {
// log-sum-exp by rows (segments rptr) or by columns (entry order, scatter into Fj); exponentials in blocks so vexp
// vectorises. out has m (rows) or n (columns) entries; empty segments give -inf.
void lsefast(int m,int n,int rows,const ll* rptr,const int* Fj,const double* x,double* out){
 ftz(); const int BL=2048; double buf[BL]; ll nF=rptr[m];
 if(rows){
  for(int i=0;i<m;i++){ll s=rptr[i],ee=rptr[i+1];double mx=-INFINITY;for(ll e=s;e<ee;e++)mx=x[e]>mx?x[e]:mx;
   if(mx==-INFINITY){out[i]=-INFINITY;continue;}double t=0.;
   for(ll b=s;b<ee;b+=BL){int L=(int)(ee-b<BL?ee-b:BL);
    #pragma omp simd reduction(+:t)
    for(int k=0;k<L;k++)t+=vexp(x[b+k]-mx);}
   out[i]=mx+std::log(t);}
  return;}
 double* mx=new double[n];double* sm=new double[n]();for(int j=0;j<n;j++)mx[j]=-INFINITY;
 for(ll e=0;e<nF;e++){int j=Fj[e];mx[j]=x[e]>mx[j]?x[e]:mx[j];}
 for(ll b=0;b<nF;b+=BL){int L=(int)(nF-b<BL?nF-b:BL);
  for(int k=0;k<L;k++)buf[k]=x[b+k]-mx[Fj[b+k]];
  #pragma omp simd
  for(int k=0;k<L;k++)buf[k]=vexp(buf[k]);
  for(int k=0;k<L;k++)sm[Fj[b+k]]+=buf[k];}
 for(int j=0;j<n;j++)out[j]=mx[j]==-INFINITY?-INFINITY:mx[j]+std::log(sm[j]);
 delete[] mx;delete[] sm;
}
}

// ---- bounded (Fermi-Dirac) kernel, capLCOT: P = U sigma(z), H = U sigma(z) sigma(-z) = P (1 - P/U) ----
extern "C" {
// z_e = base_e - ua_i - ub_j - ux_i G_e - uv.D_e; writes Z, P, H; returns sum_e U_e softplus(z_e).
double pcompb(ll nF,int R,int hasG,const int* Fi,const int* Fj,const double* base,const double* ua,const double* ub,
 const double* ux,const double* uv,const double* G,const double* D,const double* U,double* Z,double* P,double* H){
 ftz(); double sp=0.;
 for(ll e=0;e<nF;e++){int i=Fi[e];double z=base[e]-ua[i]-ub[Fj[e]];if(hasG)z-=ux[i]*G[e];
  for(int k=0;k<R;k++)z-=uv[k]*D[(ll)k*nF+e];Z[e]=z;}
 // one fused SIMD pass (P, H and the softplus sum share t = exp(-|z|); log1p by the vectorised fdlibm kernel)
 #pragma omp simd reduction(+:sp)
 for(ll e=0;e<nF;e++){double z=Z[e];double t=vexp(-std::fabs(z));double s=1./(1.+t);double u=U[e];
  P[e]=z>=0.?u*s:u*t*s;H[e]=u*t*s*s;sp+=u*((z>0.?z:0.)+vlog1p01(t));}
 return sp;
}
}

// Bounded dense pricing / certificate / fixed-sum pass over all m*n entries (capLCOT), S formed row by row as in price().
// up: W mask (uint8, row-major). Entries off F at 0 with S < -thr, and entries in W with S > thr, are reported
// (keys/vals, up to cap; from U flagged in fromU) and the reported ones of the latter leave W (up cleared) when clear != 0;
// entries beyond cap are left unchanged (the next pass reports them).
// After the update: rowU_i, colU_j (+=), rowUG_i, sUC, sUD_r = sums over W of U, U G, U C, U D_r with U = kappa a_i b_j;
// theta = sum over all entries of U max(-S, 0). Returns the number of reported entries.
extern "C" ll priceb(int m,int n,const double* C,const double* cf,const double* cg,int R,const ll* Mp,const ll* fp,const ll* gp,
 const double* W,int hasG,const double* V,const double* X,const double* XR,const double* A,const double* B,
 const ll* rptr,const int* Fj,double thr,int clear,double kappa,const double* a,const double* b,unsigned char* up,
 ll* keys,double* vals,unsigned char* fromU,ll cap,double* rowU,double* colU,double* rowUG,double* sUC,double* sUD,double* theta){
 ftz();
 ll cnt=0;double th=0.,suc=0.;double* row=new double[n];double* cc=new double[n];double* sud=new double[R>0?R:1]();
 for(int i=0;i<m;i++){
  if(C){const double* c=C+(ll)i*n;for(int j=0;j<n;j++){cc[j]=c[j];row[j]=c[j]+B[j];}}
  else{double fi=cf[i];for(int j=0;j<n;j++){cc[j]=fi*cg[j];row[j]=cc[j]+B[j];}}
  double ai=A[i];
  if(hasG){double x=XR[i],xi=X[i];ai-=x*xi;for(int j=0;j<n;j++)row[j]+=x*V[j];}
  for(int r=0;r<R;r++){double w=W[r];if(w==0.)continue;
   if(Mp[r]){const double* M=(const double*)Mp[r]+(ll)i*n;for(int j=0;j<n;j++)row[j]+=w*M[j];}
   else{const double* f=(const double*)fp[r];const double* g=(const double*)gp[r];double wf=w*f[i];for(int j=0;j<n;j++)row[j]+=wf*g[j];}}
  ll e=rptr[i],ee=rptr[i+1];unsigned char* u=up+(ll)i*n;double ka=kappa*a[i],ru=0.,rug=0.,xi=hasG?X[i]:0.;
  for(int j=0;j<n;j++){double s=row[j]+ai,U=ka*b[j];if(s<0.)th-=U*s;
   if(u[j]){
    if(s>thr){if(cnt<cap){keys[cnt]=(ll)i*n+j;vals[cnt]=s;fromU[cnt]=1;if(clear)u[j]=0;}cnt++;}
    if(u[j]){ru+=U;colU[j]+=U;suc+=U*cc[j];if(hasG)rug+=U*(V[j]-xi);
     for(int r=0;r<R;r++){double d=Mp[r]?((const double*)Mp[r])[(ll)i*n+j]:((const double*)fp[r])[i]*((const double*)gp[r])[j];sud[r]+=U*d;}}
   } else if(s<-thr){while(e<ee&&Fj[e]<j)e++;
    if(!(e<ee&&Fj[e]==j)){if(cnt<cap){keys[cnt]=(ll)i*n+j;vals[cnt]=s;fromU[cnt]=0;}cnt++;}}}
  rowU[i]=ru;rowUG[i]=rug;
 }
 for(int r=0;r<R;r++)sUD[r]=sud[r];
 delete[] row;delete[] cc;delete[] sud;*sUC=suc;*theta=th;return cnt;
}

// ---- Phase I side update, bounded row-wise equality with zero right-hand side: fused per-row bracketed Newton ----
// Same iteration as side_roots.side_solve: root x_i of f(x) = sum_j U_ij sigma(z_ij - x g_j) g_j, z = q - log U,
// q_ij = la_i + lb_j + sw_i g_j - T C_ij; only the na columns with g_j != 0 enter f. Row and column sums of the final
// plan over all n columns go to rr, cc (+=), f to sv. Returns the number of rows that did not converge in maxit steps.
extern "C" int rwroot(int m,int n,int na,const int* cols,const double* la,const double* lb,const double* sw,const double* g,
 double T,const double* C,double kappa,const double* a,const double* b,double* x,double tol,int maxit,
 double* rr,double* cc,double* sv,int* iters){
 ftz(); int bad=0; double* z=new double[na];double* u=new double[na];double* gg=new double[na];double* zf=new double[n];
 double* lgb=new double[n];for(int j=0;j<n;j++)lgb[j]=std::log(b[j]);
 for(int i=0;i<m;i++){
  const double* c=C+(ll)i*n;double lu=std::log(kappa*a[i]),li=la[i],si=sw[i];
  for(int k=0;k<na;k++){int j=cols[k];gg[k]=g[j];z[k]=li+lb[j]+si*g[j]-T*c[j]-lu-lgb[j];u[k]=kappa*a[i]*b[j];}
  double xv=x[i],lo=-INFINITY,hi=INFINITY,ti=tol*a[i],f=0.;int it;
  for(it=0;it<maxit;it++){
   double ff=0.,der=0.;
   for(int k=0;k<na;k++){double e=vexp(-(z[k]-xv*gg[k]));double p=1./(1.+e),P=u[k]*p;ff+=P*gg[k];der-=P*(1.-p)*gg[k]*gg[k];}
   f=ff;if(std::fabs(f)<=ti)break;
   if(f>0)lo=xv;if(f<0)hi=xv;
   double dd=der<-1e-300?der:-1e-300,trial=xv-f/dd;
   bool ok=std::isfinite(trial)&&trial>lo&&trial<hi;
   double fb=(std::isfinite(lo)&&std::isfinite(hi))?(lo+hi)/2:xv+(f>0?1.:-1.)*(std::fabs(xv)>1.?std::fabs(xv):1.);
   xv=ok?trial:fb;}
  if(it>=maxit)bad++;
  iters[i]=it+1;x[i]=xv;sv[i]=f;
  double s=0.;for(int j=0;j<n;j++){double zz=li+lb[j]+(si-xv)*g[j]-T*c[j]-lu-lgb[j];double P=kappa*a[i]*b[j]/(1.+vexp(-zz));s+=P;cc[j]+=P;}
  rr[i]=s;}
 delete[] z;delete[] u;delete[] gg;delete[] zf;delete[] lgb;return bad;
}

// ---- Phase I (vector route, bounded, no anchor) fused statistics on the CPU ----
// q_ij = la_i + lb_j + sw_i V_j - T C_ij (sw, V null: no row-wise row). P = U sigma(q - log U), U = cap a_i b_j.
// kktb: one-to-one port of cheap.SOURCE 'kkt' (12 statistics per row, side == 2 or 0), col += P.
extern "C" void kktb(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,const double* C,
 const double* a,const double* b,const double* aa,const double* bb,const double* w,double scale,double cap,double* col,double* out){
 ftz(); double* lgb=new double[n];for(int j=0;j<n;j++)lgb[j]=std::log(b[j]);
 for(int i=0;i<m;i++){const double* c=C+(ll)i*n;double v[12]={0,0,0,0,0,0,0,0,0,0,0,0};double lu=std::log(cap*a[i]);
  double li=la[i],si=sw?sw[i]:0.,wi=(sw&&w)?w[i]:0.,ai=aa[i];
  for(int j=0;j<n;j++){double mm=V?V[j]:0.;double z=li+lb[j]+si*mm-T*c[j];double U=cap*a[i]*b[j];
   double x=z-lu-lgb[j];double e=vexp(-std::fabs(x));double P=U*(x>=0?1/(1+e):e/(1+e));
   double raw=scale*(c[j]+ai+bb[j]+wi*mm);double Z=raw<0?-raw:0.,S=raw+Z,ps=P*S,uz=(P-U)*Z;
   v[0]+=P;v[1]+=scale*P*c[j];v[2]+=U*Z;v[3]+=ps*ps+uz*uz;v[4]+=P*P;
   double pm=P<0?P:0.;v[5]+=pm*pm;double pu=P-U>0?P-U:0.;v[6]+=pu*pu;
   double cm=std::fabs(ps)>std::fabs(uz)?std::fabs(ps):std::fabs(uz);v[9]=v[9]>cm?v[9]:cm;v[10]+=P*mm;
   v[11]=v[11]>Z?v[11]:Z;col[j]+=P;}
  for(int h=0;h<12;h++)out[(ll)i*12+h]=v[h];}
 delete[] lgb;
}
// qsums: row_i, col_j (+=), rowwise side_i = sum_j P_ij V_j of the same plan (vector.Kernel.stats, moments=False).
extern "C" void qsums(int m,int n,const double* la,const double* lb,const double* sw,const double* V,double T,const double* C,
 const double* a,const double* b,double cap,double* row,double* col,double* side){
 ftz(); double* lgb=new double[n];for(int j=0;j<n;j++)lgb[j]=std::log(b[j]);
 for(int i=0;i<m;i++){const double* c=C+(ll)i*n;double lu=std::log(cap*a[i]),li=la[i],si=sw?sw[i]:0.,r=0.,sd=0.;
  for(int j=0;j<n;j++){double mm=V?V[j]:0.;double x=li+lb[j]+si*mm-T*c[j]-lu-lgb[j];double e=vexp(-std::fabs(x));
   double P=cap*a[i]*b[j]*(x>=0?1/(1+e):e/(1+e));r+=P;sd+=P*mm;col[j]+=P;}
  row[i]=r;side[i]=sd;}
 delete[] lgb;
}

// ---- Exact witness sweep and value ----
extern "C" {
// f_i = la_i - LSE_j(g_j - D_ij/eps), then g_j = lb_j - LSE_i(f_i - D_ij/eps). Exponentials in blocks (vexp vectorises).
void wsweep(int m,int n,const double* D,double eps,const double* la,const double* lb,double* f,double* g){
 ftz(); const double ie=1./eps; double* z=new double[n]; double* cm=new double[n]; double* cs=new double[n]();
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double mx=-INFINITY;
  #pragma omp simd reduction(max:mx)
  for(int j=0;j<n;j++){z[j]=g[j]-d[j]*ie;mx=z[j]>mx?z[j]:mx;}
  double s=0.;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++)s+=vexp(z[j]-mx);
  f[i]=la[i]-mx-std::log(s);}
 for(int j=0;j<n;j++)cm[j]=-INFINITY;
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double fi=f[i];
  #pragma omp simd
  for(int j=0;j<n;j++){double v=fi-d[j]*ie;cm[j]=v>cm[j]?v:cm[j];}}
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double fi=f[i];
  #pragma omp simd
  for(int j=0;j<n;j++)cs[j]+=vexp(fi-d[j]*ie-cm[j]);}
 for(int j=0;j<n;j++)g[j]=lb[j]-cm[j]-std::log(cs[j]);
 delete[] z;delete[] cm;delete[] cs;
}
// <D, exp(f_i + g_j - D_ij/eps)> on a dense D.
double wvalue(int m,int n,const double* D,double eps,const double* f,const double* g){
 ftz(); const double ie=1./eps; double t=0.;
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double fi=f[i],s=0.;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++)s+=vexp(fi+g[j]-d[j]*ie)*d[j];
  t+=s;}
 return t;
}
}
// ---- lcot-overhead: fused witness kernels (one thread) --------------------------------------------
// wsweep1: one log-domain Sinkhorn sweep (rows, then columns at the new f) with ONE read of D. The row LSE is exact
// (two passes over the row buffer z, cache resident); the column LSE uses the shift c_j = lb_j - g_j (the previous
// column LSE), accumulated in the same row loop. Returns 0 on success; 1 if a column sum left the safe range (the
// caller then repeats the sweep with the exact kernel wsweep from the saved g).
extern "C" int wsweep1(int m,int n,const double* D,double eps,const double* la,const double* lb,double* f,double* g){
 ftz(); const double ie=1./eps; double* z=new double[n]; double* sh=new double[n]; double* cs=new double[n](); double amax=-INFINITY;
 for(int j=0;j<n;j++)sh[j]=lb[j]-g[j];
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double mx=-INFINITY;
  #pragma omp simd reduction(max:mx)
  for(int j=0;j<n;j++){z[j]=g[j]-d[j]*ie;mx=z[j]>mx?z[j]:mx;}
  double s=0.;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++)s+=vexp(z[j]-mx);
  double fi=la[i]-mx-std::log(s);f[i]=fi;double am=-INFINITY;
  #pragma omp simd reduction(max:am)
  for(int j=0;j<n;j++){double v=fi-d[j]*ie-sh[j];am=v>am?v:am;cs[j]+=vexp(v);}
  amax=am>amax?am:amax;}
 int bad=!(amax<600.);
 for(int j=0;j<n&&!bad;j++)if(!(cs[j]>1e-280&&cs[j]<1e280))bad=1;
 if(!bad)for(int j=0;j<n;j++)g[j]=lb[j]-sh[j]-std::log(cs[j]);
 delete[] z;delete[] sh;delete[] cs;return bad;
}
// wtop: per row the K largest z_ij = f_i + g_j - D_ij/eps (ties: smaller j first); keys i*n + j (row-major order).
extern "C" void wtop(int m,int n,const double* D,double eps,const double* f,const double* g,int K,ll* keys){
 ftz(); const double ie=1./eps; double* bv=new double[K]; int* bj=new int[K];
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double fi=f[i];int c=0;
  for(int j=0;j<n;j++){double v=fi+g[j]-d[j]*ie;
   if(c<K){int p=c++;while(p>0&&bv[p-1]<v){bv[p]=bv[p-1];bj[p]=bj[p-1];p--;}bv[p]=v;bj[p]=j;}
   else if(v>bv[K-1]){int p=K-1;while(p>0&&bv[p-1]<v){bv[p]=bv[p-1];bj[p]=bj[p-1];p--;}bv[p]=v;bj[p]=j;}}
  for(int k=0;k<K;k++)keys[(ll)i*K+k]=(ll)i*n+bj[k];}
 delete[] bv;delete[] bj;
}
// rowtopk_c: per row the K smallest xs*X_ij (only entries with msgn*co_ij > 0 when co; finite values only); ties to the
// smaller j; out[i*K+k] = j or -1.
extern "C" void rowtopk_c(int m,long long n,const double* X,double xs,int K,const double* co,double msgn,int* out){
 double bv[16];int bj[16];
 for(int i=0;i<m;i++){const double* x=X+(ll)i*n;const double* c=co?co+(ll)i*n:0;int cnt=0;
  for(long long j=0;j<n;j++){if(c&&!(msgn*c[j]>0))continue;double v=xs*x[j];if(!(v<1e300&&v>-1e300))continue;
   if(cnt<K){int p=cnt++;while(p>0&&bv[p-1]>v){bv[p]=bv[p-1];bj[p]=bj[p-1];p--;}bv[p]=v;bj[p]=(int)j;}
   else if(v<bv[K-1]){int p=K-1;while(p>0&&bv[p-1]>v){bv[p]=bv[p-1];bj[p]=bj[p-1];p--;}bv[p]=v;bj[p]=(int)j;}}
  for(int k=0;k<K;k++)out[(ll)i*K+k]=k<cnt?bj[k]:-1;}
}
// coltopk_c: per column the K smallest sg*X_ij over all rows (ties to the smaller i); out[k*n+j] = i*n + j.
extern "C" void coltopk_c(int m,long long n,const double* X,double sg,int K,ll* out){
 double* bv=new double[(ll)K*n];int* bi=new int[(ll)K*n];int* cnt=new int[n]();
 for(int i=0;i<m;i++){const double* x=X+(ll)i*n;
  for(long long j=0;j<n;j++){double v=sg*x[j];double* b=bv+j*K;int* q=bi+j*K;int c=cnt[j];
   if(c<K){int p=c;cnt[j]=c+1;while(p>0&&b[p-1]>v){b[p]=b[p-1];q[p]=q[p-1];p--;}b[p]=v;q[p]=i;}
   else if(v<b[K-1]){int p=K-1;while(p>0&&b[p-1]>v){b[p]=b[p-1];q[p]=q[p-1];p--;}b[p]=v;q[p]=i;}}}
 for(long long j=0;j<n;j++)for(int k=0;k<K;k++)out[(ll)k*n+j]=(ll)bi[j*K+(k<cnt[j]?k:0)]*n+j;
 delete[] bv;delete[] bi;delete[] cnt;
}
// wsweep2: one Sinkhorn sweep with ONE exponential per entry: the row pass stores e_ij = exp(z_ij - mx_i) for the
// row LSE and the column update reuses it, g_j <- g_j - log(sum_i (a_i / s_i) e_ij / b_j) (exact identity of the
// log-domain column update at the new f). Returns 1 (g unchanged) if a column sum left the safe range.
extern "C" int wsweep2(int m,int n,const double* D,double eps,const double* la,const double* lb,double* f,double* g){
 ftz(); const double ie=1./eps; double* z=new double[n]; double* cs=new double[n]();
 for(int i=0;i<m;i++){const double* d=D+(ll)i*n;double mx=-INFINITY;
  #pragma omp simd reduction(max:mx)
  for(int j=0;j<n;j++){z[j]=g[j]-d[j]*ie;mx=z[j]>mx?z[j]:mx;}
  double s=0.;
  #pragma omp simd reduction(+:s)
  for(int j=0;j<n;j++){double e=vexp(z[j]-mx);z[j]=e;s+=e;}
  double ls=std::log(s);f[i]=la[i]-mx-ls;double w=std::exp(la[i]-ls);
  #pragma omp simd
  for(int j=0;j<n;j++)cs[j]+=w*z[j];}
 int bad=0;
 for(int j=0;j<n;j++){double c=cs[j]*std::exp(-lb[j]);if(!(c>1e-280&&c<1e280)){bad=1;break;}cs[j]=c;}
 if(!bad)for(int j=0;j<n;j++)g[j]-=std::log(cs[j]);
 delete[] z;delete[] cs;return bad;
}
// csort: stable counting sort of F by column (equals argsort(Fj, kind='stable')): perm (int32) and cptr (n+1).
extern "C" void csort(ll nF,int n,const int* Fj,int* perm,ll* cptr){
 for(int j=0;j<=n;j++)cptr[j]=0;
 for(ll e=0;e<nF;e++)cptr[Fj[e]+1]++;
 for(int j=0;j<n;j++)cptr[j+1]+=cptr[j];
 ll* pos=new ll[n];for(int j=0;j<n;j++)pos[j]=cptr[j];
 for(ll e=0;e<nF;e++)perm[pos[Fj[e]]++]=(int)e;
 delete[] pos;
}
// rptr from row-sorted Fi: rptr[i] = first entry of row i (equals searchsorted(Fi, arange(m+1)))
extern "C" void rptr_c(ll nF,int m,const int* Fi,ll* rptr){
 ll e=0;for(int i=0;i<=m;i++){while(e<nF&&Fi[e]<i)e++;rptr[i]=e;}
}
