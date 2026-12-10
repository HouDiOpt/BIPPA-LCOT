"""Stage-0 rules. No implicit optimization; certified references are explicit inputs."""
from copy import deepcopy
import numpy as np
from .model import Instance, Cost, Rows, dense
from .evaluate import evaluate


def base(a,b,cost,seed=1,geometry='GC',**metadata):
    return Instance(np.asarray(a,dtype=float),np.asarray(b,dtype=float),cost,
                    manifest=dict(seed=seed,rng='numpy.default_rng/PCG64',geometry=geometry,
                                  status='candidate; Phase 2 certification pending',**metadata)).validate()


def _new(pb,rule,**parameters):
    if pb.rows or len(pb.cap_u) or pb.marginal_sense!='eq':raise ValueError('Generator requires unconstrained balanced base')
    out=deepcopy(pb);out.manifest.update(rule=rule,parameters=parameters)
    return out


def _reference(pb,certificate):
    ev=evaluate(pb,certificate['p'],certificate['alpha'],certificate['beta'],certificate['w'],
                certificate.get('z'),certificate.get('lambdas'))
    if ev['eta_max']>1e-9 or ev['min_full_reduced_cost'] < -1e-9:
        raise ValueError('Uncertified P0 is not allowed')
    return certificate['p'],ev


def a1(pb, H, baseline, hmin_certificate, hface_certificate, theta=0.25):
    """H is an explicitly normalized second cost. Face certificate uses cost C equality."""
    if not 0<theta<1:raise ValueError('theta must be strictly between zero and one')
    p0,ev=_reference(pb,baseline);m,n=pb.shape
    hp=deepcopy(pb);hp.cost=H
    _,hm_ev=_reference(hp,hmin_certificate)
    # Validate the face optimum with its own original-model dual certificate.
    facepb=deepcopy(hp)
    facepb.rows=[Rows('cost',{'cost':vars(pb.cost)},np.array([ev['pobj']]),'eq',name='optimal face')]
    hf=evaluate(facepb,hface_certificate['p'],hface_certificate['alpha'],hface_certificate['beta'],hface_certificate['w'],
                hface_certificate.get('z'),hface_certificate.get('lambdas'))
    if hf['eta_max']>1e-9 or hf['min_full_reduced_cost'] < -1e-9:raise ValueError('Uncertified face minimum')
    hmin=hm_ev['pobj'];hface=hf['pobj']
    if hface-hmin<=1e-8: raise ValueError('A1 degenerate/uncertain face gap')
    rhs=hmin+theta*(hface-hmin)
    out=_new(pb,'A1',theta=theta,h_min=hmin,h_face=hface,base_objective=ev['pobj'],H_scale=H.scale)
    out.rows=[Rows('cost',{'cost':vars(H)},np.array([rhs]),'le',name='second-cost budget')]
    out.manifest['witness']='H-minimizing coupling';return out


def a2(pb, baseline, r=5, equality=False, x=None, y=None, seed=1):
    p0,ev=_reference(pb,baseline);m,n=pb.shape;rng=np.random.default_rng(seed)
    q=None
    out=_new(pb,'A2',r=r,equality=equality,seed=seed,base_objective=ev['pobj'])
    scales=[];signs=[];draws=[];factors=[];matrices=[]
    for k in range(r):
        if x is not None:
            if y is None or np.min(x)<0 or np.max(x)>1 or np.min(y)<0 or np.max(y)>1:raise ValueError('Coordinates must be normalized to [0,1]')
            fields=[];rowdraw=[]
            for points in (x,y):
                amp=rng.normal(size=3);freq=rng.uniform(0,1.5,size=(3,points.shape[1]));phase=rng.uniform(0,2*np.pi,size=3)
                field=np.cos(2*np.pi*points@freq.T+phase)@amp
                fields.append(field-field.mean());rowdraw.append(dict(amplitudes=amp,frequencies=freq,phases=phase))
            f,g=fields;scale=np.max(np.abs(f))*np.max(np.abs(g))
            value=float(f@p0@g-(f@pb.a)*(g@pb.b))
        else:
            M=rng.uniform(size=(m,n));M=M-M.mean(0)[None,:]-M.mean(1)[:,None]+M.mean()
            scale=np.max(np.abs(M));value=float(np.sum(M*dense(p0))-pb.a@M@pb.b)
        if scale<=1e-14:raise ValueError('A2 zero centered row')
        sign=1 if value>=0 else -1;scales.append(scale);signs.append(sign)
        if x is not None:factors.append((sign*f/scale,g));draws.append(rowdraw)
        else:matrices.append(sign*M/scale)
    if x is not None:
        row=Rows('factored',{'f':np.array([f for f,g in factors]),'g':np.array([g for f,g in factors])},np.zeros(r))
    else:row=Rows('dense',{'M':np.array(matrices)},np.zeros(r))
    qvalues=np.sum(row.data['f']*pb.a,axis=1)*np.sum(row.data['g']*pb.b,axis=1) if x is not None else np.array([pb.a@M@pb.b for M in row.data['M']])
    row.rhs=(row.apply(p0)+qvalues)/2;row.sense='eq' if equality else 'le';row.name='centered cross moments'
    out.rows=[row];out.manifest.update(normalizations=scales,orientations=signs,draws=draws,witness='(Q+P0)/2',
                                       restriction_status='P0 exclusion only; objective uplift pending')
    return out


def b1(pb, source_groups, target_groups, theta=1., baseline=None):
    if not 0<=theta<=1:raise ValueError('Invalid theta')
    gs=np.asarray(source_groups);gt=np.asarray(target_groups);m,n=pb.shape
    if gs.shape!=(m,) or gt.shape!=(n,):raise ValueError('Group size mismatch')
    us=np.unique(gs);ut=np.unique(gt)
    f=np.array([(gs==s).astype(float) for s in us for t in ut]);g=np.array([(gt==t).astype(float) for s in us for t in ut])
    out=_new(pb,'B1',theta=theta,source_groups=gs,target_groups=gt)
    row=Rows('factored',{'f':f,'g':g},np.zeros(len(f)),name='compatible block totals')
    qvalues=(f@pb.a)*(g@pb.b)
    row.rhs=qvalues if theta==1 else (1-theta)*row.apply(_reference(pb,baseline)[0])+theta*qvalues
    out.rows=[row]
    out.manifest.update(witness='(1-theta)P0+theta Q',known_additional_rank=(len(us)-1)*(len(ut)-1),
                        redundancy_policy='retain all block rows; adapters must tolerate dependent equalities')
    return out


def c1(pb,t=0.7):
    if not 0<t<=1:raise ValueError('Invalid transported mass')
    out=_new(pb,'C1',transported_mass=t);out.marginal_sense='le'
    m,n=pb.shape
    out.rows=[Rows('factored',{'f':np.ones((1,m)),'g':np.ones((1,n))},np.array([t]),name='transported mass')]
    out.manifest['witness']='t*a*b^T';return out


def c2(y,b,clusters,seed=1,relaxation=None):
    y=np.asarray(y,float);b=np.asarray(b,float);clusters=np.asarray(clusters,int)
    if clusters.shape!=b.shape or y.shape[0]!=len(b) or np.any(b<=0) or abs(b.sum()-1)>1e-12:raise ValueError('Invalid target data')
    labels=np.unique(clusters);a=np.array([b[clusters==s].sum() for s in labels])
    x=np.array([b[clusters==s]@y[clusters==s]/a[i] for i,s in enumerate(labels)])
    m=len(a);out=base(a,b,Cost('l1',{'x':x,'y':y}),seed,'GP',rule='C2',
                     parameters=dict(clusters=clusters,labels=labels,source_barycenters=x,target_points=y,relaxation=relaxation),
                     witness='P_ij=b_j on assigned cluster; zero otherwise',cost_policy='L1, never squared distance')
    row=Rows('rowwise',{'V':y,'X':x},np.zeros(m*y.shape[1]),name='martingale')
    if relaxation is not None:
        if relaxation<0:raise ValueError('Negative L1 budget')
        row.sense='l1';row.epsilon=relaxation
        out.manifest['track']='aggregate-L1-relaxed MOT, Tang-style extension'
    else:out.manifest['track']='exact MOT'
    out.rows=[row];out.manifest['objective_nonconstancy']='pending tiny gate or Phase 2 check'
    return out


def c3(pb, SA, SB, relaxation=None):
    SA=np.asarray(SA,int);SB=np.asarray(SB,int);m,n=pb.shape
    if len(SA)==0 or len(SB)==0 or np.any(SA<0) or np.any(SB<0) or np.any(SA>=n) or np.any(SB>=n):raise ValueError('Invalid groups')
    if len(np.unique(SA))!=len(SA) or len(np.unique(SB))!=len(SB) or np.intersect1d(SA,SB).size:raise ValueError('Groups must be disjoint sets')
    v=np.zeros(n);v[SA]=1/pb.b[SA].sum();v[SB]=-1/pb.b[SB].sum()
    out=_new(pb,'C3',SA=SA,SB=SB,relaxation=relaxation)
    out.rows=[Rows('rowwise',{'V':v[:,None],'X':np.zeros((m,1))},np.zeros(m),
                   'eq' if relaxation is None else 'l1',0 if relaxation is None else relaxation,'row balance')]
    out.manifest['witness']='a*b^T';return out


def d1(pb,baseline,q=0.5,rho=0.25,margin=1e-9):
    if q not in (0.1,0.5,1) or rho not in (0.25,0.75):raise ValueError('D1 protocol parameter outside allowed values')
    p0,ev=_reference(pb,baseline);m,n=pb.shape
    # Optimal network LP plans are sparse; sparse input avoids allocating Q.
    from scipy import sparse
    coo=sparse.coo_matrix(p0);coo.sum_duplicates();delta=coo.data-pb.a[coo.row]*pb.b[coo.col]
    eligible=np.flatnonzero(delta>margin);order=np.lexsort((coo.col[eligible],coo.row[eligible],-delta[eligible]))
    chosen=eligible[order[:min(int(np.floor(q*min(m,n))),len(eligible))]]
    if not len(chosen):raise ValueError('D1 empty eligible capacity set')
    out=_new(pb,'D1',q=q,rho=rho,eligibility_margin=margin,base_objective=ev['pobj'])
    out.cap_i=coo.row[chosen];out.cap_j=coo.col[chosen]
    out.cap_u=pb.a[out.cap_i]*pb.b[out.cap_j]+rho*delta[chosen]
    out.manifest.update(witness='a*b^T',restriction_status='P0 excluded; objective uplift pending',eligible_count=len(eligible),
                        tie_break='descending P0-Q then lexicographic i,j',implicit_bounds='none')
    return out


def tiny_nontriviality(pb,baseline_objective=None):
    from .reference import solve
    lo=solve(pb);hi=solve(pb,objective=-pb.cost.matrix(*pb.shape))
    spread=-hi['objective']-lo['objective']
    uplift=None if baseline_objective is None else lo['objective']-baseline_objective
    return dict(objective=lo['objective'],objective_spread=spread,objective_nonconstant=spread>1e-8,
                uplift=uplift,restrictive=None if uplift is None else uplift>1e-8,
                status='tiny numerical LP check, not benchmark certification')
