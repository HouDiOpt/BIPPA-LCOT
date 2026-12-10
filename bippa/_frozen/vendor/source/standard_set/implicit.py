"""Shared read-only descriptor for optional implicit GPU kernels."""
import numpy as np

PARAMS='''const double* C,const double* a,const double* b,
const double* la,const double* lb,const double* sw,double T,double cap,
const double* X,const double* Y,const double* V,int side,int dim,double side_scale,
const long* ga,const long* gb,const double* F,const double* G,const double* aa,const double* ab,
int anch,int costkind,int adim,double aT,double asw,int n'''
NAMES='C,a,b,la,lb,sw,T,cap,X,Y,V,side,dim,side_scale,ga,gb,F,G,aa,ab,anch,costkind,adim,aT,asw,n'
DEVICE='''
__device__ inline double implicit_q(int i,int j,double* side_value,PARAMS){
 double M=0.;
 if(side==1){for(int d=0;d<dim;d++){double v=X[(long)i*dim+d]-Y[(long)j*dim+d];M+=v*v;}M/=side_scale;}
 else if(side==2)M=V[j];
 double q=la[i]+lb[j]-T*C[(long)i*n+j]+(side==1?sw[0]:side==2?sw[i]:0.)*M;
 if(anch){long ar=ga[i],bc=gb[j];double cost=0.,sq=0.;
  for(int d=0;d<adim;d++){
   double xl=F[ar*5*adim+d],xh=F[ar*5*adim+adim+d],px=F[ar*5*adim+2*adim+d];
   double yl=G[bc*5*adim+d],yh=G[bc*5*adim+adim+d],py=G[bc*5*adim+2*adim+d];
   sq+=F[ar*5*adim+4*adim+d]+G[bc*5*adim+4*adim+d]-2*F[ar*5*adim+3*adim+d]*G[bc*5*adim+3*adim+d];
   cost+=px*py*fabs(xl-yl)+px*(1-py)*fabs(xl-yh)+(1-px)*py*fabs(xh-yl)+(1-px)*(1-py)*fabs(xh-yh);
  }q+=aa[ar]+ab[bc]-aT*(costkind?sq:cost)+asw*sq;
 }*side_value=M;return q;
}
'''.replace('PARAMS',PARAMS)

def arguments(k,state):
    import cupy as cp
    if not hasattr(k,'implicit_zero23'):k.implicit_zero23=cp.zeros(1);k.implicit_izero23=cp.zeros(1,dtype=cp.int64)
    zero=k.implicit_zero23;izero=k.implicit_izero23;side=dim=0;scale=1.;X=Y=V=sw=zero
    if k.rows:
        row=k.rows[0];assert len(k.rows)==1 and row.kind in ('cost','rowwise');sw=state.sw[0]
        if row.kind=='cost':
            if not hasattr(k,'scan_coordinates23'):k.scan_coordinates23=(cp.ascontiguousarray(row.data['x']),cp.ascontiguousarray(row.data['y']))
            side=1;X,Y=k.scan_coordinates23;dim=X.shape[1];scale=row.cost_scale
        else:
            side=2
            if not hasattr(k,'implicit_v23'):k.implicit_v23=cp.ascontiguousarray(row.data['V'][:,0])
            V=k.implicit_v23
    anch=kind=adim=0;aT=asw=0.;ga=gb=izero;F=G=aa=ab=zero
    if state.anchor is not None:
        anchor=state.anchor
        if not hasattr(anchor,'features23'):
            from gpu import anchor_block
            anchor_block(anchor,slice(0,1),slice(0,1))
        F,G,costkind,adim,costscale=anchor.features23;anch=1;kind=int(costkind=='sqeuclidean')
        ga=anchor.ga;gb=anchor.gb;aa=anchor.state.la;ab=anchor.state.lb
        aT=anchor.state.T/(k.scale*anchor.scale*costscale)
        if not hasattr(anchor,'scan_asw23'):anchor.scan_asw23=float(anchor.state.sw[0][0]) if anchor.state.sw else 0.
        asw=anchor.scan_asw23
    return (k.C,k.a,k.b,state.la,state.lb,sw,np.float64(state.T),np.float64(k.capacity if k.finite else 0.),
        X,Y,V,np.int32(side),np.int32(dim),np.float64(scale),ga,gb,F,G,aa,ab,
        np.int32(anch),np.int32(kind),np.int32(adim),np.float64(aT),np.float64(asw),np.int32(k.n))
