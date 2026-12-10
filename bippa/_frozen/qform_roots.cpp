// Q-form fused CPU marginal roots for U = cap*a*b^T, no side rows, no anchor.
// The argument theta = la_r + lb_c - T*C_rc - log(cap) - log a_r - log b_c is
// formed on the fly from one dense array (C or its cached transpose); U is never
// formed: sum_j U_ij p_ij = cap*out_i*sum_j in_j p_ij. Root steps follow roots34.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <ctime>
#include <vector>
#if !defined(__linux__)
#include <chrono>
#endif
static double now(){
#if defined(__linux__)
 timespec ts;
 clock_gettime(CLOCK_MONOTONIC,&ts);
 return ts.tv_sec+1e-9*ts.tv_nsec;
#else
 return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

// C: rows x cols, row-major, rows = output index. lout/lin: potentials (la/lb or lb/la).
// gout/gin: log(cap)+log(out) and log(in). win: in weights. target = out.
extern "C" int qroots(const double* C,int rows,int cols,const double* lout,const double* lin,
 double T,const double* gout,const double* gin,const double* win,double wsum,double cap,
 const double* target,const double* initial,double tol,double deadline,double* answer,int64_t* count){
#if !defined(__linux__)
 deadline += now();
#endif
 std::vector<double> E(cols),z(cols),x(cols),base(cols);*count=0;
 for(int j=0;j<cols;j++)base[j]=lin[j]-gin[j];
 double ratio=1./(cap*wsum),center=std::log(ratio)-std::log1p(-ratio);
 for(int i=0;i<rows;i++){
  if((i&63)==0&&now()>=deadline)return -2;
  const double* c=C+(int64_t)i*cols;double s=lout[i]-gout[i],mx=-1e300,mn=1e300;
  for(int j=0;j<cols;j++){double q=s+base[j]-T*c[j];x[j]=q;mx=std::max(mx,q);mn=std::min(mn,q);}
  double lo=center-mx,hi=center-mn,v=std::max(lo,std::min(hi,initial[i])),v0=v,goal=target[i]/(cap*target[i]);
  for(int j=0;j<cols;j++){z[j]=x[j]+v0;E[j]=z[j]<-746.?0.:std::exp(std::min(z[j],680.));}
  bool done=false;
  for(int it=0;it<180;it++){
   double diff=v-v0,factor=std::exp(std::max(-20.,std::min(20.,diff))),mass=0.,der=0.;
   bool fast=std::abs(diff)<=20.;
   for(int j=0;j<cols;j++){
    double p;
    if(fast&&z[j]>=-726.&&z[j]<=680.){double a=E[j]*factor;p=a/(1.+a);}
    else{double a=x[j]+v;p=1./(1.+std::exp(-a));}
    double w=win[j]*p;mass+=w;der+=w*(1.-p);
   }
   ++*count;double f=mass-goal;   // = (sum_j U_ij p_ij - target_i)/(cap*target_i)
   if(std::abs(f)<=tol*goal){done=true;break;}
   if(f<0)lo=v;if(f>0)hi=v;
   double trial=v-f/std::max(der,1e-300);
   bool safe=trial>lo&&trial<hi&&std::isfinite(trial)&&it%3!=2;
   v=safe?trial:(lo+hi)*.5;
  }
  answer[i]=v;if(!done)return i+1;
 }
 return 0;
}

// Row and column sums of P = U.*sigmoid(theta) for the marginal residual.
extern "C" void qstats(const double* C,int m,int n,const double* la,const double* lb,double T,
 const double* ga,const double* gb,const double* a,const double* b,double cap,double* r,double* cc){
 for(int j=0;j<n;j++)cc[j]=0.;
 for(int i=0;i<m;i++){
  const double* c=C+(int64_t)i*n;double s=la[i]-ga[i],ui=cap*a[i],acc=0.;
  for(int j=0;j<n;j++){double q=s+lb[j]-gb[j]-T*c[j];double e=std::exp(-std::abs(q));
   double p=q>=0?1./(1.+e):e/(1.+e);double P=ui*b[j]*p;acc+=P;cc[j]+=P;}
  r[i]=acc;
 }
}

// Per-row balance/KKT statistics of the bound-only vector route (cheap.observe,
// side=0, finite U), in the same 12-column layout as the device kernel. Only C
// and vectors are read; U_ij = cap*a_i*b_j is formed from the vectors.
extern "C" void qkkt(const double* C,int m,int n,const double* la,const double* lb,double T,
 const double* ga,const double* gb,const double* a,const double* b,double cap,
 const double* aa,const double* bb,double scale,double* st,double* col){
 for(int j=0;j<n;j++)col[j]=0.;
 for(int i=0;i<m;i++){
  const double* c=C+(int64_t)i*n;double s=la[i]-ga[i],ui=cap*a[i],ai=aa[i];
  double v0=0,v1=0,v2=0,v3=0,v4=0,v6=0,v9=0,v11=0;
  for(int j=0;j<n;j++){
   double q=s+lb[j]-gb[j]-T*c[j],e=std::exp(-std::abs(q));
   double U=ui*b[j],P=U*(q>=0?1./(1.+e):e/(1.+e));
   double raw=scale*(c[j]+ai+bb[j]),Z=std::max(-raw,0.),S=raw+Z,ps=P*S,uz=(P-U)*Z;
   v0+=P;v1+=scale*P*c[j];v2+=U*Z;v3+=ps*ps+uz*uz;v4+=P*P;
   double over=std::max(P-U,0.);v6+=over*over;
   v9=std::max(v9,std::max(std::abs(ps),std::abs(uz)));v11=std::max(v11,-raw);col[j]+=P;
  }
  double* o=st+(int64_t)i*12;
  o[0]=v0;o[1]=v1;o[2]=v2;o[3]=v3;o[4]=v4;o[5]=0.;o[6]=v6;o[7]=0.;o[8]=0.;o[9]=v9;o[10]=0.;o[11]=std::max(v11,0.);
 }
}
