"""Formula reimplementations, not solver reproductions or published random seeds."""
import numpy as np
from .model import Cost, Rows
from .generators import base, c3

FAIR_COMMIT='540adda7b6f65f6c6cbde0f25e5ebaf2524ca832'


def fair_clouds(kind='gaussian',n_x=250,n_y=25,seed=42,p_x0=.5,p_y0=.5,
                scale=.1,diameter=.3,noise_0=.2,noise_1=.2,outliers_x=0,outliers_y=0):
    """Independent NumPy formulas preserving upstream RandomState draws and float32 output."""
    rng=np.random.RandomState(seed);nx0=int(p_x0*n_x);ny0=int(p_y0*n_y)
    if not 0<nx0<n_x or not 0<ny0<n_y:raise ValueError('Require two nonempty groups')
    gx=(np.arange(n_x)>=nx0).astype(int);gy=(np.arange(n_y)>=ny0).astype(int)
    if kind=='gaussian':
        x=scale*rng.randn(n_x,2);x+=np.where(gx[:,None]==0,[1.8,.8],[-1.8,-.8])
        y=scale*rng.randn(n_y,2);y+=np.where(gy[:,None]==0,[1.4,1.1],[-1.4,-1.1])
        if outliers_x or outliers_y:raise ValueError('Upstream Gaussian generator has no outlier switches')
    elif kind=='circles':
        x=np.zeros((n_x,2));y=np.zeros((n_y,2))
        for points,n0 in ((x,nx0),(y,ny0)):
            theta=np.linspace(0,2*np.pi,n0,endpoint=False)
            points[:n0]=diameter/2*np.c_[np.cos(theta),np.sin(theta)]
            if noise_0>0:points[:n0]+=rng.normal(0,noise_0,size=(n0,2))
        x[nx0:]=rng.normal(0,noise_1,size=x[nx0:].shape);y[ny0:]=rng.normal(0,noise_1,size=y[ny0:].shape)
        for groups,count in ((gx,outliers_x),(gy,outliers_y)):
            if count:
                idx=rng.choice(len(groups),count,replace=False);groups[idx]=1-groups[idx]
    else:raise ValueError('Unknown FairSinkhorn generator')
    meta=dict(geometry='GP',provenance='FairSinkhorn formula reproduction',commit=FAIR_COMMIT,seed=seed,
              rng='numpy.RandomState/MT19937',kind=kind,n_x=n_x,n_y=n_y,p_x0=p_x0,p_y0=p_y0,scale=scale,
              diameter=diameter,noise_0=noise_0,noise_1=noise_1,outliers_x=outliers_x,outliers_y=outliers_y,
              dtype='float32 as upstream',cost_normalization='not applied by cloud generator')
    x=x.astype(np.float32);y=y.astype(np.float32)
    return ((np.full(n_x,1/n_x),x,dict(meta,retained_indices=np.arange(n_x))),
            (np.full(n_y,1/n_y),y,dict(meta,retained_indices=np.arange(n_y))),gx,gy)


def tang2024_random(n=500,seed=1):
    rng=np.random.default_rng(seed);a=np.full(n,1/n)
    pb=base(a,a,Cost('dense',{'C':rng.uniform(size=(n,n))}),seed,'GC',rule='Tang2024 random',
            source='https://arxiv.org/html/2403.05054v1#S5',published_n=500,inverse_entropy=1200,
            reproduction='formula and shape only; original seed unspecified; unregularized LP track')
    pb.rows=[Rows('dense',{'M':rng.uniform(size=(1,n,n))},np.array([.5]),sense,name=name)
             for sense,name in [('le','random inequality'),('eq','random equality')]]
    pb.manifest['feasibility']='not universally guaranteed; must certify each seed';return pb


def tang2024_ranking(n=500,seed=1):
    rng=np.random.default_rng(seed);g=rng.choice([-1.,1.],size=(3,n));v=1/np.log2(np.arange(1,n+1)+1)
    a=np.full(n,1/n);pb=base(a,a,Cost('outer',{'f':-g[0],'g':v}),seed,'GC',rule='Tang2024 DCG',
         source='https://arxiv.org/html/2403.05054v1#S5',published_n=500,
         normalization='P_probability=P_policy/n; RHS_policy/n; epsilon unchanged up to additive entropy constant',
         inverse_entropy=1200,gains=g,discount=v)
    for f,sense in [(-g[1],'le'),(g[2],'eq')]:
        pb.rows.append(Rows('factored',{'f':f[None,:],'g':v[None,:]},np.array([f.mean()*v.mean()]),sense))
    return pb


def tang2025_allocation(n=800,seed=1,relaxation=.1,group_size=100):
    if 2*group_size>n:raise ValueError('Two allocation groups must fit')
    rng=np.random.default_rng(seed);a=np.full(n,1/n)
    pb=base(a,a,Cost('dense',{'C':rng.uniform(size=(n,n))}),seed,'GC')
    pb=c3(pb,np.arange(group_size),np.arange(group_size,2*group_size),relaxation)
    pb.manifest.update(rule='Tang2025 allocation',published_n=800,inverse_entropy=1200,
                       source='https://arxiv.org/html/2508.17641v1#S6',reproduction='aggregate L1 feasible-set version; no entropy solver run')
    return pb


def tang2025_ranking(n=800,seed=1):
    rng=np.random.default_rng(seed);s=rng.uniform(size=n);v=rng.uniform(size=n)
    discount=1/np.log2(np.arange(1,n+1)+1);idcg=float(discount@np.sort(s)[::-1]);alpha=1/idcg
    a=np.full(n,1/n);threshold=np.where(np.arange(1,n+1)<40,.3,0.)
    pb=base(a,a,Cost('outer',{'f':-alpha*discount,'g':s}),seed,'GC',rule='Tang2025 ranking',
            source='https://arxiv.org/html/2508.17641v1#S6',published_n=800,
            gains=s,utility=v,discount=discount,idcg=idcg,alpha=alpha,policy_threshold=threshold,
            normalization='policy P has unit row sums; probability P=P_policy/n; thresholds divided by n',
            ambiguity='Paper Section 6 omits explicit ranking mass conversion; declared policy interpretation',
            inverse_entropy=1200)
    # All n rows retained, including the nonnegative-utility redundant thresholds.
    pb.rows=[Rows('rowwise',{'V':-v[:,None],'X':np.zeros((n,1))},-threshold/n,'le',name='position utility')]
    return pb
