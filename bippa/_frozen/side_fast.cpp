// Fused FP64 CPU kernels for unbounded problems with one row-wise side row: log P_ij = la_i + lb_j + sw_i g_j - T C_ij. One thread, one read of C (or its
// cached transpose C^T) per pass; plans are never stored.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>

// Vectorizable FP64 exp: x = k ln2 + r, |r| <= ln2/2, degree-13 Taylor (error < 1e-16
// relative), 2^k from the exponent bits. Input is clamped at 709. Arguments below -700 give 0
// (no subnormal results: subnormal arithmetic is ~100x slower; e^-700 < 1e-304).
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
static inline double vexp(double x){
 x=x>709.?709.:x;
 const bool under=x<-700.;
 double xc=x<-700.?-700.:x;
 double kd=std::nearbyint(xc*1.4426950408889634);
 // Cody-Waite: ln2_hi has 32 significant bits, so kd*ln2_hi is exact for |kd| < 2^20
 double r=xc-kd*0.693145751953125;
 r-=kd*1.42860682030941723212e-6;
 double p=1./6227020800.;
 p=p*r+1./479001600.;p=p*r+1./39916800.;p=p*r+1./3628800.;p=p*r+1./362880.;
 p=p*r+1./40320.;p=p*r+1./5040.;p=p*r+1./720.;p=p*r+1./120.;p=p*r+1./24.;
 p=p*r+1./6.;p=p*r+.5;p=p*r+1.;p=p*r+1.;
 int64_t ki=(int64_t)kd;
 // split 2^k so that k in [-1075, 1024] stays representable
 int64_t k1=ki/2,k2=ki-k1;
 int64_t b1=(k1+1023)<<52,b2=(k2+1023)<<52;double s1,s2;
 std::memcpy(&s1,&b1,8);std::memcpy(&s2,&b2,8);
 double y=p*s1*s2;
 return under?0.:y;
}

static inline double lse_row(const double* x,int n){
 double mx=-INFINITY;
 #pragma omp simd reduction(max:mx)
 for(int j=0;j<n;j++)mx=std::max(mx,x[j]);
 if(!std::isfinite(mx))return mx;
 double s=0.;
 #pragma omp simd reduction(+:s)
 for(int j=0;j<n;j++)s+=vexp(x[j]-mx);
 return mx+std::log(s);
}

// out_i = logsumexp_j (la_i + lb_j + sw_i g_j - T C_ij)
extern "C" void rowlse(const double* C,int m,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,double* out){
 ftz();
 std::vector<double> x(n);
 for(int i=0;i<m;i++){
  const double* c=C+(int64_t)i*n;const double a=la[i],s=sw[i];
  double* xx=x.data();
  #pragma omp simd
  for(int j=0;j<n;j++)xx[j]=a+lb[j]+s*g[j]-T*c[j];
  out[i]=lse_row(xx,n);
 }
}

// Column projection on C^T (n x m): shift_j = log b_j - logsumexp_i q_ij, and the row sums
// rr_i = sum_j exp(q_ij + shift_j) of the column-projected plan.
extern "C" void colproj(const double* CT,int m,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,const double* bmass,double* shift,double* rr){
 ftz();
 std::vector<double> x(m);
 for(int i=0;i<m;i++)rr[i]=0.;
 for(int j=0;j<n;j++){
  const double* c=CT+(int64_t)j*m;const double base=lb[j],gj=g[j];
  double mx=-INFINITY;double* xx=x.data();
  #pragma omp simd reduction(max:mx)
  for(int i=0;i<m;i++){double v=la[i]+base+sw[i]*gj-T*c[i];xx[i]=v;mx=std::max(mx,v);}
  double s=0.;
  #pragma omp simd reduction(+:s)
  for(int i=0;i<m;i++){double e=vexp(xx[i]-mx);xx[i]=e;s+=e;}
  shift[j]=std::log(bmass[j])-(mx+std::log(s));
  const double f=bmass[j]/s;
  #pragma omp simd
  for(int i=0;i<m;i++)rr[i]+=xx[i]*f;
 }
}

// Rowwise +-c side root (equality, zero rhs): v_i = (lse_{g_j=+c} q_ij - lse_{g_j=-c} q_ij)/(2c).
extern "C" void sidepm(const double* C,int m,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,const int* pos,int np,const int* neg,int nn,
 double c,double* v){
 ftz();
 std::vector<double> x(std::max(np,nn));
 for(int i=0;i<m;i++){
  const double* ci=C+(int64_t)i*n;const double a=la[i],s=sw[i];
  for(int k=0;k<np;k++){int j=pos[k];x[k]=a+lb[j]+s*g[j]-T*ci[j];}
  double lp=lse_row(x.data(),np);
  for(int k=0;k<nn;k++){int j=neg[k];x[k]=a+lb[j]+s*g[j]-T*ci[j];}
  double ln=lse_row(x.data(),nn);
  v[i]=(lp-ln)/(2*c);
 }
}

// Charged balance statistics (cheap.observe side==2 plus the negative reduced cost of
// balance_stats). raw = scale*(C + A_i + B_j + W_i g_j); P = exp(min(q,700)).
// rs (m x 7): sum P, scale*sum P C, sum (P raw)^2, sum P^2, sum P g, max(-raw,0), sum min(raw,0)^2
extern "C" void kkt(const double* C,int m,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,const double* A,const double* B,const double* W,
 double scale,double* rs,double* col){
 ftz();
 for(int j=0;j<n;j++)col[j]=0.;
 for(int i=0;i<m;i++){
  const double* c=C+(int64_t)i*n;const double a=la[i],s=sw[i],Ai=A[i],Wi=W[i];
  double v0=0,v1=0,v3=0,v4=0,v10=0,v11=0,v7=0;
  #pragma omp simd reduction(+:v0,v1,v3,v4,v10,v7) reduction(max:v11)
  for(int j=0;j<n;j++){
   double q=a+lb[j]+s*g[j]-T*c[j];double P=vexp(std::min(q,700.));
   double raw=scale*(c[j]+Ai+B[j]+Wi*g[j]);double ps=P*raw;
   v0+=P;v1+=scale*P*c[j];v3+=ps*ps;v4+=P*P;v10+=P*g[j];
   v11=std::max(v11,-raw);double ng=std::min(raw,0.);v7+=ng*ng;col[j]+=P;
  }
  double* o=rs+(int64_t)i*7;o[0]=v0;o[1]=v1;o[2]=v3;o[3]=v4;o[4]=v10;o[5]=std::max(v11,0.);o[6]=v7;
 }
}

// General row-wise side root: per row i find x_i with
//   f_i(x) = sum_j exp(z_ij - x g_j) g_j - rhs_i = 0,  z_ij = la_i + lb_j + sw_i g_j - T C_ij,
// and for 'le' rows x_i >= 0 with x_i = 0 when f_i(0) <= 0. Safeguarded Newton in a bracket
// (frozen rowwise_project steps: Newton inside the bracket, else bisection or an expanding step),
// stop at |f| <= tol * a_i. Returns the number of rows that did not converge.
extern "C" int siderow(const double* C,int m,int n,const double* la,const double* lb,
 const double* sw,const double* g,double T,const double* rhs,int le,const double* x0,
 const double* amass,double tol,double* out,double* fval){
 ftz();
 std::vector<double> z(n);int fails=0;
 for(int i=0;i<m;i++){
  const double* c=C+(int64_t)i*n;const double a=la[i],s=sw[i];double* zz=z.data();
  #pragma omp simd
  for(int j=0;j<n;j++)zz[j]=a+lb[j]+s*g[j]-T*c[j];
  auto F=[&](double x,double& d){double f=0.,dd=0.;
   #pragma omp simd reduction(+:f,dd)
   for(int j=0;j<n;j++){double P=vexp(std::min(zz[j]-x*g[j],700.));f+=P*g[j];dd+=P*g[j]*g[j];}
   d=-dd;return f-rhs[i];};
  double lo=-INFINITY,hi=INFINITY,x=x0[i],d,f;
  if(le){double f0=F(0.,d);if(f0<=0){out[i]=0.;fval[i]=f0;continue;}lo=0.;x=std::max(x,0.);}
  f=F(x,d);bool ok=false;
  for(int it=0;it<160;it++){
   if(std::abs(f)<=tol*amass[i]){ok=true;break;}
   if(f>0)lo=x;else hi=x;
   double trial=x-f/std::min(d,-1e-300);
   bool safe=std::isfinite(trial)&&trial>lo&&trial<hi;
   double fb=(std::isfinite(lo)&&std::isfinite(hi))?.5*(lo+hi):x+(f>0?1.:-1.)*std::max(1.,std::abs(x));
   if(le)fb=std::max(fb,0.);
   x=safe?trial:fb;f=F(x,d);
  }
  if(!ok&&std::abs(f)>tol*amass[i])fails++;
  out[i]=x;fval[i]=f;
 }
 return fails;
}

// ---- scalar side rows: q_ij = la_i + lb_j + E_ij, E = -T C + sum_r c_r D_r ----------
// D: R contiguous m x n arrays.
extern "C" void form_base(const double* C,const double* D,int R,int m,int n,double T,const double* coef,double* E){
 ftz();const int64_t N=(int64_t)m*n;
 #pragma omp simd
 for(int64_t k=0;k<N;k++)E[k]=-T*C[k];
 for(int r=0;r<R;r++){const double* Dr=D+r*N;const double c=coef[r];if(c==0.)continue;
  #pragma omp simd
  for(int64_t k=0;k<N;k++)E[k]+=c*Dr[k];}
}
extern "C" void transpose(const double* A,int m,int n,double* B){
 const int b=16;   // 16x16 tiles, column-major inner order (contiguous stores; 3-4x faster, same values)
 for(int i0=0;i0<m;i0+=b)for(int j0=0;j0<n;j0+=b){int i1=std::min(m,i0+b),j1=std::min(n,j0+b);
  for(int j=j0;j<j1;j++)for(int i=i0;i<i1;i++)B[(int64_t)j*m+i]=A[(int64_t)i*n+j];}
}
// Y-block pass: Y = exp(la_i + lb_j + E_ij + sum_r c_r D_r,ij); returns sum Y (out[0]),
// f_r = <D_r, Y> (out[1..R]), H_rs = <D_r D_s, Y> (out[1+R..]).
extern "C" void ypass(const double* E,const double* D,int R,int m,int n,const double* la,const double* lb,
 const double* coef,double* out){
 ftz();const int64_t N=(int64_t)m*n;double acc[1+4+16]={0};
 for(int i=0;i<m;i++){
  const int64_t o=(int64_t)i*n;const double a=la[i];
  double s0=0,f0=0,f1=0,f2=0,f3=0,h00=0,h01=0,h02=0,h03=0,h11=0,h12=0,h13=0,h22=0,h23=0,h33=0;
  const double c0=R>0?coef[0]:0.,c1=R>1?coef[1]:0.,c2=R>2?coef[2]:0.,c3=R>3?coef[3]:0.;
  const double* D0=D+o;const double* D1=R>1?D+N+o:D0;const double* D2=R>2?D+2*N+o:D0;const double* D3=R>3?D+3*N+o:D0;
  #pragma omp simd reduction(+:s0,f0,f1,f2,f3,h00,h01,h02,h03,h11,h12,h13,h22,h23,h33)
  for(int j=0;j<n;j++){
   double d0=D0[j],d1=R>1?D1[j]:0.,d2=R>2?D2[j]:0.,d3=R>3?D3[j]:0.;
   double Y=vexp(std::min(a+lb[j]+E[o+j]+c0*d0+c1*d1+c2*d2+c3*d3,700.));
   s0+=Y;f0+=Y*d0;f1+=Y*d1;f2+=Y*d2;f3+=Y*d3;
   h00+=Y*d0*d0;h01+=Y*d0*d1;h02+=Y*d0*d2;h03+=Y*d0*d3;h11+=Y*d1*d1;h12+=Y*d1*d2;h13+=Y*d1*d3;h22+=Y*d2*d2;h23+=Y*d2*d3;h33+=Y*d3*d3;
  }
  double f[4]={f0,f1,f2,f3};double H[4][4]={{h00,h01,h02,h03},{h01,h11,h12,h13},{h02,h12,h22,h23},{h03,h13,h23,h33}};
  acc[0]+=s0;for(int r=0;r<R;r++){acc[1+r]+=f[r];for(int s=0;s<R;s++)acc[1+R+r*R+s]+=H[r][s];}
 }
 for(int k=0;k<1+R+R*R;k++)out[k]=acc[k];
}
// Charged statistics, scalar rows: P = exp(la + lb - T C + sum sw_r D_r),
// raw = scale*(C + A_i + B_j + sum W_r D_r). rs (m x 5): sum P, scale*sum P C, sum (P raw)^2,
// sum P^2, sum min(raw,0)^2; col sums; side[r] = <D_r, P>.
extern "C" void kkt_scalar(const double* C,double T,const double* sw,const double* D,int R,int m,int n,const double* la,
 const double* lb,const double* A,const double* B,const double* W,double scale,double* rs,double* col,double* side){
 ftz();const int64_t N=(int64_t)m*n;for(int j=0;j<n;j++)col[j]=0.;double sd[4]={0,0,0,0};
 const double w0=R>0?W[0]:0.,w1=R>1?W[1]:0.,w2=R>2?W[2]:0.,w3=R>3?W[3]:0.;
 const double q0=R>0?sw[0]:0.,q1=R>1?sw[1]:0.,q2=R>2?sw[2]:0.,q3=R>3?sw[3]:0.;
 for(int i=0;i<m;i++){
  const int64_t o=(int64_t)i*n;const double a=la[i],Ai=A[i];
  const double* D0=D+o;const double* D1=R>1?D+N+o:D0;const double* D2=R>2?D+2*N+o:D0;const double* D3=R>3?D+3*N+o:D0;
  double v0=0,v1=0,v2=0,v3=0,v4=0,s0=0,s1=0,s2=0,s3=0;
  #pragma omp simd reduction(+:v0,v1,v2,v3,v4,s0,s1,s2,s3)
  for(int j=0;j<n;j++){
   double d0=D0[j],d1=R>1?D1[j]:0.,d2=R>2?D2[j]:0.,d3=R>3?D3[j]:0.,c=C[o+j];
   double P=vexp(std::min(a+lb[j]-T*c+q0*d0+q1*d1+q2*d2+q3*d3,700.));
   double raw=scale*(c+Ai+B[j]+w0*d0+w1*d1+w2*d2+w3*d3);double ps=P*raw,ng=std::min(raw,0.);
   v0+=P;v1+=scale*P*c;v2+=ps*ps;v3+=P*P;v4+=ng*ng;col[j]+=P;s0+=P*d0;s1+=P*d1;s2+=P*d2;s3+=P*d3;
  }
  double* r=rs+(int64_t)i*5;r[0]=v0;r[1]=v1;r[2]=v2;r[3]=v3;r[4]=v4;sd[0]+=s0;sd[1]+=s1;sd[2]+=s2;sd[3]+=s3;
 }
 for(int r=0;r<R;r++)side[r]=sd[r];
}

// Lifted rowwise inequality roots. The log centre preserves the mirror state
// when the linear centre underflows and a negative increment restores it.
extern "C" int siderow_slack(const double* C, int m, int n, const double* la, const double* lb,
 const double* sw, const double* g, double T, const double* rhs, const double* centre,
 const double* log_centre, double gamma, const double* x0, const double* amass, double tol,
 double* out, double* fval, int* max_iters) {
    ftz();
    std::vector<double> z(n);
    int fails = 0;
    *max_iters = 0;
    double gmax = 0.;
    for (int j = 0; j < n; ++j) gmax = std::max(gmax, std::abs(g[j]));
    for (int i = 0; i < m; ++i) {
        const double* c = C + (int64_t)i * n;
        const double a = la[i], s = sw[i], target = rhs[i];
        double* zz = z.data();
        #pragma omp simd
        for (int j = 0; j < n; ++j) zz[j] = a + lb[j] + s * g[j] - T * c[j];

        const double log_s = std::isnormal(centre[i]) ? std::log(centre[i]) : log_centre[i];
        double last_slack = 0.;
        const double atol = tol * std::min(amass[i], 1. + std::abs(target));
        auto evaluate = [&](double x, double& derivative) {
            double lhs = 0., curvature = 0.;
            #pragma omp simd reduction(+:lhs,curvature)
            for (int j = 0; j < n; ++j) {
                const double P = vexp(std::min(zz[j] - x * g[j], 700.));
                lhs += P * g[j];
                curvature += P * g[j] * g[j];
            }
            const double slack = std::exp(log_s - x / gamma);
            last_slack = slack;
            derivative = -curvature - slack / gamma;
            return (lhs - target) + slack;
        };

        double lo = -INFINITY, hi = INFINITY, x = x0[i], f = NAN, derivative;
        {   // start as the frozen kernel does, at x = 0. With the plan gap g0 = c - A(P(0)) the
            // slack-only root xs = gamma (log s - log g0) brackets the root together with 0 and, gamma being small,
            // is nearly the root (most rows: 2-3 evaluations instead of a long Newton walk from the warm start).
            double d0;
            const double f0 = evaluate(0., d0), gap0 = last_slack - f0;
            *max_iters = std::max(*max_iters, 1);
            if (std::abs(f0) <= atol) { out[i] = 0.; fval[i] = f0; continue; }
            if (f0 > 0.) {
                lo = 0.; x = std::max(x, 0.);
                if (gap0 > 0.) x = gamma * (log_s - std::log(gap0));
            } else {
                hi = 0.;
                x = gap0 > 0. ? gamma * (log_s - std::log(gap0)) : std::min(x, 0.);
            }
            if (gap0 > 0. && x > lo && x < hi) {
                // At xs the residual is exactly A(P(xs)) - A(P(0)). Each plan entry scales by exp(-x g_j) <=
                // exp(|x| gmax), so |f(xs)| <= curv0 |xs| exp(|xs| gmax) (mean value bound). Accept without another
                // pass when this bound is a tenth of the tolerance.
                const double curv0 = -d0 - last_slack / gamma;
                const double bound = curv0 * std::abs(x) * std::exp(std::abs(x) * gmax);
                if (bound <= .1 * atol) { out[i] = x; fval[i] = -curv0 * x; continue; }
            }
            if (!(x > lo && x < hi)) x = std::isfinite(lo) && std::isfinite(hi) ? .5 * (lo + hi) : (f0 > 0. ? 1. : -1.);
        }
        for (int it = 1; it <= 160; ++it) {
            f = evaluate(x, derivative);
            *max_iters = std::max(*max_iters, it);
            if (std::abs(f) <= atol || std::isnan(f) || it == 160) break;
            if (f > 0.) lo = x;
            else hi = x;
            // slack-only step. For f > 0 with a positive gap c - A(P(x)) = slack - f, the point
            // xs with s(xs) = gap satisfies f(xs) <= 0 (A(P(.)) decreases), so it is an upper bracket and nearly the
            // root when the slack dominates; Newton would crawl by about gamma per iteration there.
            const double gap = last_slack - f;
            if (f > 0. && gap > 0. && std::isfinite(last_slack)) {
                const double xs = gamma * (log_s - std::log(gap));
                if (xs > x && xs < hi) { x = xs; continue; }   // trial only: the bracket is set by the sign evaluated there
            }

            const double radius = std::max(1., std::abs(x));
            const double trial = x - f / std::min(derivative, -1e-300);
            if (std::isfinite(trial) && trial > lo && trial < hi && std::abs(trial - x) <= radius) {
                x = trial;
            } else if (std::isfinite(lo) && std::isfinite(hi)) {
                x = .5 * lo + .5 * hi;
            } else {
                x += f > 0. ? radius : -radius;
            }
        }
        out[i] = x;
        fval[i] = f;
        if (!std::isfinite(f) || std::abs(f) > atol) ++fails;
    }
    return fails;
}
