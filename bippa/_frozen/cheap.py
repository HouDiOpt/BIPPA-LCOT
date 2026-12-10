"""One FP64 device scan for the complete original-model KKT statistics."""
import numpy as np
from metrics import observe as reference_observe

SOURCE=r'''
extern "C" __global__ void kkt(
 const double* q,const double* C,const double* a,const double* b,
 const double* aa,const double* bb,const double* M,const double* w,
 double scale,double cap,int side,int m,int n,double* col,double* out){
 int i=blockIdx.x,t=threadIdx.x;const int B=256;
 double v[12]={0,0,0,0,0,0,0,0,1.e300,0,0,0};
 for(int j=t;j<n;j+=B){
  long k=(long)i*n+j;double z=q[k],U=cap*a[i]*b[j],P;
  if(cap>0){double x=z-log(U);double e=exp(-fabs(x));P=U*(x>=0?1/(1+e):e/(1+e));}
  else P=exp(fmin(z,700.));
  double mm=side==1?M[k]:(side==2?M[j]:0.);
  double raw=scale*(C[k]+aa[i]+bb[j]+(side==1?w[0]*mm:(side==2?w[i]*mm:0.)));
  double Z=cap>0?fmax(-raw,0.):0.,S=raw+Z,ps=P*S,uz=(P-U)*Z;
  v[0]+=P;v[1]+=scale*P*C[k];v[2]+=U*Z;
  v[3]+=ps*ps+(cap>0?uz*uz:0.);v[4]+=P*P;
  v[5]+=fmin(P,0.)*fmin(P,0.);v[6]+=(cap>0?fmax(P-U,0.)*fmax(P-U,0.):0.);
  v[7]+=0.;v[8]=0.;
  v[9]=fmax(v[9],fmax(fabs(ps),cap>0?fabs(uz):0.));v[10]+=P*mm;
  v[11]=fmax(v[11],fmax(-raw,0.));atomicAdd(col+j,P);
 }
 __shared__ double s[12][256];
 for(int h=0;h<12;h++)s[h][t]=v[h];__syncthreads();
 for(int d=128;d;d/=2){if(t<d)for(int h=0;h<12;h++){
  if(h==8)s[h][t]=fmin(s[h][t],s[h][t+d]);
  else if(h==9||h==11)s[h][t]=fmax(s[h][t],s[h][t+d]);
  else s[h][t]+=s[h][t+d];
 }__syncthreads();}
 if(!t)for(int h=0;h<12;h++)out[(long)i*12+h]=s[h][0];
}
'''
_kernel=None

def observe(en,reference=None):
    if getattr(en.k,'dense_u',False):
        # capacity OT with a general dense U (dense_u.py); same dictionary.
        from dense_u import observe as dense_observe
        return dense_observe(en,reference)
    if getattr(en.k,"generic_side34",False):
        from generic_stats import observe as general
        return general(en,reference)
    vector=getattr(en,'vector_state',False)
    if not en.k.gpu and not vector:return reference_observe(en,reference)
    if en.k.gpu:import cupy as cp
    else:cp=np
    global _kernel
    if en.k.gpu and _kernel is None:_kernel=cp.RawKernel(SOURCE,'kkt',options=('--std=c++11',))
    k=en.k;scale=en.objective_scale
    if hasattr(k,'root_failed'):assert int(k.root_failed[0])==0,'Device bounded root failed'
    if not hasattr(en,'_kkt23'):
        en._kkt23=(cp.empty((k.m,12)),cp.zeros(k.n),cp.zeros(1))
        en._cost_norm23=float(cp.linalg.norm(k.C))*scale
    stats,col,zero=en._kkt23;col.fill(0)
    side=0;M=zero;w=zero
    if en.side.rows:
        assert len(en.side.rows)==1
        row=en.side.rows[0];w=en.w[0]
        if row.kind=='rowwise':side=2;M=row.data['V'][:,0].copy()
        else:
            side=1
            if not vector:M=en.side.M[0]
    # Bound-only CPU route: fused Q-form statistics (qform.install_cpu), same layout.
    fused=k.qform_kkt(en.q,en.a,en.b,scale) if vector and not k.gpu and not side and getattr(k,'qform_kkt',None) else None
    if fused is not None:stats[:]=fused[0];col[:]=fused[1]
    elif vector:
        for start in range(0,k.m,k.block):
            end=min(start+k.block,k.m);rs=slice(start,end);cs=slice(None)
            q=k.qblock(en.q,rs,cs)
            MM=k.side_block(0,rs,cs) if side==1 else M
            if k.gpu:
                _kernel((end-start,),(256,),(q,k.C[rs],k.a[rs],k.b,en.a[rs],en.b,MM,w[rs] if side==2 else w,
                    np.float64(scale),np.float64(k.capacity if k.finite else 0.),np.int32(side),
                    np.int32(end-start),np.int32(k.n),col,stats[rs]))
            else:
                P=k.recover(q,rs,cs);C=k.C[rs]
                raw=scale*(C+en.a[rs,None]+en.b[None,:]+(MM*w[0] if side==1 else M[None,:]*w[rs,None] if side==2 else 0.))
                U=k.capacity*k.a[rs,None]*k.b[None,:] if k.finite else np.zeros(())
                Z=np.maximum(-raw,0) if k.finite else np.zeros(());S=raw+Z;ps=P*S;uz=(P-U)*Z
                stats[rs,0]=P.sum(1);col+=P.sum(0);stats[rs,1]=(scale*P*C).sum(1)
                stats[rs,2]=(U*Z).sum(1) if k.finite else 0.
                stats[rs,3]=(ps*ps+uz*uz).sum(1);stats[rs,4]=(P*P).sum(1)
                stats[rs,5]=(np.minimum(P,0)**2).sum(1);stats[rs,6]=(np.maximum(P-U,0)**2).sum(1) if k.finite else 0.
                stats[rs,7]=0.;stats[rs,8]=0.
                stats[rs,9]=np.maximum(np.abs(ps),np.abs(uz)).max(1)
                stats[rs,10]=(P*MM).sum(1) if side==1 else (P*M[None,:]).sum(1) if side==2 else 0.
                stats[rs,11]=np.maximum(-raw,0).max(1)
    else:
        _kernel((k.m,),(256,),(en.q,k.C,k.a,k.b,en.a,en.b,M,w,
                np.float64(scale),np.float64(k.capacity if k.finite else 0.),np.int32(side),
                np.int32(k.m),np.int32(k.n),col,stats))
    rm=cp.concatenate((stats[:,0]-k.a,col-k.b));rhs=cp.concatenate((k.a,k.b))
    em=cp.linalg.norm(rm)/(1+cp.linalg.norm(rhs))
    sums=stats.sum(0);dobj=-scale*(k.a@en.a+k.b@en.b)-sums[2]
    side2=rhs2=sign2=comp2=0.;sideinf=compmax=0.
    if side:
        row=en.side.rows[0];ww=scale*w
        res=(stats[:,10] if side==2 else stats[:,10].sum(keepdims=True))-row.rhs
        violation=cp.maximum(res,0) if row.sense=='le' else res
        side2=cp.sum(violation**2);rhs2=cp.sum(row.rhs**2)
        sideinf=cp.max(cp.abs(violation));dobj-=row.rhs@ww
        if row.sense=='le':
            sign2=cp.sum(cp.minimum(ww,0)**2);comp2=cp.sum((ww*res)**2)
            compmax=cp.max(cp.abs(ww*res))
    es=cp.sqrt(side2)/(1+cp.sqrt(rhs2))
    capnorm=(k.capacity*cp.linalg.norm(k.a)*cp.linalg.norm(k.b)) if k.finite else 0.
    ec=cp.sqrt(sums[6])/(1+capnorm)
    ep=cp.maximum(cp.maximum(em,es),cp.maximum(ec,cp.sqrt(sums[5])/(1+cp.sqrt(sums[4]))))
    ed=cp.maximum(cp.sqrt(sums[7]),cp.sqrt(sign2))/(1+en._cost_norm23)
    po=sums[1];eg=cp.abs(po-dobj)/(1+cp.abs(po)+cp.abs(dobj))
    values=dict(pobj=po,dobj=dobj,eta_p=ep,eta_d=ed,eta_g=eg,
        eta_max=cp.maximum(ep,cp.maximum(ed,eg)),eta_marg=em,eta_cap=ec,eta_side=es,
        min_full_reduced_cost=stats[:,8].min(),dual_sign_violation=cp.sqrt(sign2),
        complementarity_l2=cp.sqrt(sums[3]+comp2),complementarity_max=cp.maximum(stats[:,9].max(),compmax),
        primal_marginal_violation_linf=cp.abs(rm).max(),primal_side_violation_linf=cp.asarray(sideinf))
    numbers=k.host(cp.stack([cp.asarray(v) for v in values.values()]))
    result=dict(zip(values,map(float,numbers)))
    result['relative_objective_error']=None if reference is None else abs(result['pobj']-reference)/max(abs(reference),1e-12)
    # Rowwise dual repair supplies a rigorous dual lower bound for the unbounded
    # model. No unproved cheap test accepts convergence or changes the penalty.
    en._dual_bound23=dobj-k.a@stats[:,11] if not k.finite else dobj
    return result
