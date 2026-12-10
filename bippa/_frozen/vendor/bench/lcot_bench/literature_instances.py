"""generators: procedural random arrays and compact all-variable bounds."""
from pathlib import Path
import hashlib
import numpy as np
from .model import Cost,Rows
from .generators import base,c3

SOURCES={'P1':'https://arxiv.org/html/2403.05054v1#S5','P2':'https://arxiv.org/html/2403.05054v1#S5',
         'P3':'https://arxiv.org/html/2508.17641v1#S6','P4':'https://arxiv.org/html/2011.14312v3#S4.SS1'}

def uniform_cost(n,seed,offset=0):
    return Cost('uniform_pcg64',dict(m=n,n=n,seed=seed,offset=offset))

def p2(n=500,seed=1):
    a=np.full(n,1/n);pb=base(a,a,uniform_cost(n,seed),seed,'GC',family='P2',source=SOURCES['P2'],
        draw_order='PCG64 row-major C, D_I, D_E in one stream; offsets 0,n^2,2n^2',published_n=500)
    pb.rows=[Rows('cost',{'cost':vars(uniform_cost(n,seed,k*n*n))},np.array([.5]),sense,name=name)
        for k,sense,name in [(1,'le','random inequality'),(2,'eq','random equality')]]
    return pb.validate()

def p3(n=800,seed=1,relaxed=False):
    if n%8:raise ValueError('Subgroup size n/8 must be integral')
    a=np.full(n,1/n);pb=base(a,a,uniform_cost(n,seed),seed,'GC')
    pb=c3(pb,np.arange(n//8),np.arange(n//8,n//4),.1 if relaxed else None)
    pb.manifest.update(family='P3',source=SOURCES['P3'],published_n=800,subgroup_size=n//8,
        relaxation='sum_i abs((Pv)_i)<=0.1' if relaxed else 'Pv=0',
        interpretation='unregularized feasible-set LP; no reproduction of entropy solver timings')
    return pb.validate()

def exact_probability(v):
    """Normalize positive binary64 masses, then remove exact dyadic sum error.

    Adjust the smallest entry, whose binary64 spacing can represent the sum
    correction exactly. No entries are filtered and the RNG stream is unchanged.
    """
    from fractions import Fraction
    import math
    v=np.asarray(v,float).copy();v/=v.sum();k=int(v.argmin())
    correction=Fraction(1)-sum(map(Fraction,v),Fraction(0))
    corrected=Fraction(float(v[k]))+correction
    assert corrected>0 and Fraction(float(corrected))==corrected
    v[k]=float(corrected)
    assert sum(map(Fraction,v),Fraction(0))==1 and math.fsum(v)==1.
    return v,dict(index=k,correction=float(correction),exact_binary_sum='1')

def p4(m=4000,n=2000,seed=1):
    rng=np.random.default_rng(seed);a,an=exact_probability(rng.random(m));b,bn=exact_probability(rng.random(n))
    means=np.array([[-1.,0.,0.],[1.,0.,0.]])
    def cloud(k):
        labels=rng.integers(0,2,size=k);return means[labels]+rng.normal(0,.5,size=(k,3))
    x=cloud(m);y=cloud(n);cost=Cost('sqeuclidean',dict(x=x,y=y))
    cost.scale=max(float(cost.block(i,min(i+128,m)).max()) for i in range(0,m,128))
    pb=base(a,b,cost,seed,'G3',family='P4',source=SOURCES['P4'],
        mixture=dict(weights=[.5,.5],means=means,covariance='.25 I_3',component_assignment='iid per support point'),
        mixture_status='Paper gives no weights, means, covariance, or component-assignment convention; fixed seed and mixture parameters are used',
        draw_order='a,b,source labels,source normals,target labels,target normals',upper_bound='2 a b^T',
        witness='a*b^T',cost_normalization='divide by maximum over all source-target pairs')
    pb.cap_product=2.
    pb.manifest['mass_normalization']=dict(source=an,target=bn,rule='independent normalization followed by exact dyadic sum-to-one correction at the smallest entry')
    assert abs(float(a.sum()-b.sum())) <= 1e-14, 'P4 marginal totals differ'
    assert np.all(a > 0) and np.all(b > 0), 'P4 masses must remain positive'
    for i in range(0,m,128):
        witness=a[i:i+128,None]*b
        assert np.all(witness <= pb.cap_product*witness), 'P4 witness violates capacity'
    pb.manifest['feasibility_assertion']='equal marginal totals within 1e-14; positive masses; blockwise ab^T <= U'
    return pb.validate()

def image_pair(source,target,L,seed=1,source_info=None):
    """Paper coordinates i/L; F order and mass threshold match OT preprocessing."""
    coord=np.indices((L,L)).reshape(2,-1,order='F').T/L
    masses=[];points=[];positions=[];retained=[]
    for im in (source,target):
        a=np.asarray(im,float).ravel(order='F');a/=a.sum();idx=np.flatnonzero(a>1e-14)
        masses.append(a[idx]/a[idx].sum());points.append(coord[idx]);positions.append(np.rint(coord[idx]*L).astype(int));retained.append(idx)
    return base(*masses,Cost('l1',dict(x=points[0],y=points[1])),seed,'G2',family='P1',source=SOURCES['P1'],
        input=source_info,L=L,grid_positions=positions,retained_indices=retained,
        preparation='F order, remove normalized masses <=1e-14, renormalize; i/L coordinates (translation of one-based pixels)',
        coordinate_note='task-specific i/L replaces historical geometry.dotmark i/(L-1); no cost-max normalization')

def dotmark_pair(root,L=64,cls='GRFmoderate',ids=(1001,1002),seed=1):
    paths=[Path(root)/cls/f'data{L}_{i}.csv' for i in ids]
    return image_pair(*(np.loadtxt(p,delimiter=',') for p in paths),L,seed,
        dict(dataset='DOTmark',class_name=cls,ids=list(ids),files=[str(p) for p in paths],
             sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]))

def pareto(pb,hmin,hface,fraction=.5):
    import copy
    if not 0<fraction<1 or hface-hmin<=1e-8:raise ValueError('Degenerate or uncertified Pareto interval')
    out=copy.deepcopy(pb);H=Cost('sqeuclidean',dict(pb.cost.data))
    out.rows=[Rows('cost',{'cost':vars(H)},np.array([hmin+fraction*(hface-hmin)]),'le',name='squared-distance budget')]
    out.manifest.update(fraction=fraction,t_min_squared=hmin,t_max_squared=hface,rhs=float(out.rows[0].rhs[0]),
        interval_rule='minimum C2 over the C1-optimal face, not arbitrary C1 optimizer')
    return out.validate()
