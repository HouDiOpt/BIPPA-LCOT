// Single-thread FP64 bounded marginal roots. No fast-math or altered KKT gates.
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <ctime>
#include <vector>
#if !defined(__linux__)
#include <chrono>
#endif
static double now34(){
#if defined(__linux__)
 timespec ts;
 clock_gettime(CLOCK_MONOTONIC,&ts);
 return ts.tv_sec+1e-9*ts.tv_nsec;
#else
 return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}
extern "C" int roots34(const double* Q,const double* U,const double* target,
 const double* initial,const double* lower,const double* upper,int rows,int cols,
 double tol,double deadline,int forced,double* answer,int64_t* count){
#if !defined(__linux__)
 deadline += now34();
#endif
 std::vector<double> E(cols),z(cols);*count=0;
 for(int i=0;i<rows;i++){
  if(now34()>=deadline)return -2;
  const double* q=Q+(int64_t)i*cols;const double* u=U+(int64_t)i*cols;
  double lo=lower[i],hi=upper[i],v=std::max(lo,std::min(hi,initial[i])),v0=v;
  for(int j=0;j<cols;j++){z[j]=q[j]+v0;E[j]=z[j]<-746.?0.:std::exp(std::min(z[j],680.));}
  bool done=false;
  for(int it=0;it<180;it++){
   double diff=v-v0,factor=std::exp(std::max(-20.,std::min(20.,diff))),mass=0.,der=0.;
   for(int j=0;j<cols;j++){
    double p;
    if(z[j]>=-726.&&z[j]<=680.&&std::abs(diff)<=20.){double a=E[j]*factor;p=a/(1.+a);}
    else{double a=q[j]+v;p=1./(1.+std::exp(-a));}
    double weight=u[j]*p;mass+=weight;der+=weight*(1.-p);
   }
   ++*count;double f=mass-target[i];
   if(std::abs(f)<=tol*target[i]){done=true;break;}
   if(f<0)lo=v;if(f>0)hi=v;
   double trial=v-f/std::max(der,1e-300);
   bool safe=trial>lo&&trial<hi&&std::isfinite(trial)&&(!forced||it%3!=2);
   v=safe?trial:(lo+hi)*.5;
  }
  answer[i]=v;if(!done)return i+1;
 }
 return 0;
}
