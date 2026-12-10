"""Geometry loaders and recorded synthetic transformations. No network side effects."""
from pathlib import Path
import hashlib
import struct
import numpy as np
from .model import Cost
from .generators import base


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def preprocess(weights,coordinates,**meta):
    w=np.asarray(weights,float).ravel();x=np.asarray(coordinates,float)
    if x.shape[0]!=len(w) or not np.isfinite(w).all() or not np.isfinite(x).all() or np.any(w<0) or w.sum()<=0:
        raise ValueError('Invalid raw masses/coordinates')
    total=float(w.sum());keep=np.flatnonzero(w/total>1e-14);retained=float(w[keep].sum())
    return w[keep]/retained,x[keep],dict(meta,retained_indices=keep,raw_mass_sum=total,
                                      retained_mass_sum=retained,mass_threshold=1e-14)


def dotmark(path):
    im=np.loadtxt(path,delimiter=',');L=im.shape[0]
    if im.shape!=(L,L) or L<2:raise ValueError('Expected square image')
    yy,xx=np.meshgrid(np.arange(L)/(L-1),np.arange(L)/(L-1),indexing='ij')
    return preprocess(im.ravel(order='F'),np.c_[xx.ravel(order='F'),yy.ravel(order='F')],
                      geometry='G2',source=str(path),sha256=digest(path),L=L,image_order='F',image_values=im.ravel(order='F'))


def pair(source,target,metric='sqeuclidean',seed=1,normalize=True):
    a,x,ma=source;b,y,mb=target
    if x.shape[1]!=y.shape[1]:raise ValueError('Dimension mismatch')
    cost=Cost(metric,{'x':x,'y':y})
    if normalize:
        scale=max(float(cost.block(i,min(i+128,len(a))).max()) for i in range(0,len(a),128))
        if scale<=0:raise ValueError('Constant zero cost')
        cost.scale=scale
    return base(a,b,cost,seed,ma.get('geometry','GP'),source=ma,target=mb,
                normalizations=dict(cost_divisor=cost.scale,coordinate_policy='preserve supplied coordinates'))


def f3(source,K=4,reverse=False):
    a,x,meta=source
    if K<2 or x.shape[1]!=2:raise ValueError('F3 needs 2D support and K>=2')
    z=np.arange(K);q=1+z/K;q=q/q.sum()
    if reverse:q=q[::-1]
    return np.repeat(a,K)*np.tile(q,len(a)),np.c_[np.repeat(x,K,axis=0),np.tile(z/(K-1),len(a))],dict(
        geometry='G3',rule='F3 synthetic extrusion',parent=meta,K=K,reverse=reverse,layer_weights=q,
        retained_indices=np.arange(len(a)*K),ordering='source-major then z')


def fp(source,d=5,weights=None):
    a,x,meta=source
    if d<5 or x.shape[1]!=2:raise ValueError('FP requires original 2D pixels and d>=5')
    raw=meta['image_values'][meta['retained_indices']];intensity_scale=float(np.max(raw))
    features=[x[:,0],x[:,1],np.sin(2*np.pi*x[:,0]),np.cos(2*np.pi*x[:,1]),raw/intensity_scale]
    for k in range(5,d):features.append(np.sin(2*np.pi*(k-3)*x[:,(k-5)%2]))
    weights=np.ones(d) if weights is None else np.asarray(weights)
    if weights.shape!=(d,):raise ValueError('Feature weight dimension')
    return a.copy(),np.array(features).T*weights,dict(geometry='GP',rule='FP synthetic feature lift',parent=meta,
           feature_weights=weights,dimension=d,intensity_divisor=intensity_scale,retained_indices=meta['retained_indices'])


def fr(a,b,seed=1,provenance=None):
    rng=np.random.default_rng(seed)
    return base(a,b,Cost('dense',{'C':rng.uniform(size=(len(a),len(b)))}),seed,'GC',rule='FR',
                parameters=dict(distribution='iid Uniform[0,1]',draw_order='row-major',parent=provenance))


def partition(points,g,mode='median'):
    """Nonempty median kd splits; deterministic stable ties. Spatial quadrants reject empty cells."""
    x=np.asarray(points);n=len(x)
    if g<1 or g>n:raise ValueError('Invalid group count')
    if mode=='index':return np.minimum(np.arange(n)*g//n,g-1)
    if mode=='quadrants':
        d=int(np.log2(g))
        if 2**d!=g or d>x.shape[1]:raise ValueError('Need 2^d spatial groups')
        labels=sum((x[:,k]>=0.5).astype(int)*(2**k) for k in range(d))
        if len(np.unique(labels))!=g:raise ValueError('Empty spatial cell')
        return labels
    if mode!='median':raise ValueError('Unknown partition rule')
    groups=[np.arange(n)]
    while len(groups)<g:
        k=max(range(len(groups)),key=lambda i:(len(groups[i]),-i));idx=groups.pop(k)
        axis=int(np.argmax(np.ptp(x[idx],axis=0)));idx=idx[np.argsort(x[idx,axis],kind='stable')];cut=len(idx)//2
        groups[k:k]=[idx[:cut],idx[cut:]]
    labels=np.empty(n,int)
    for k,idx in enumerate(groups):labels[idx]=k
    return labels


def bunny_ply(path,n=None,seed=1):
    """Stanford bun_zipper ASCII PLY vertices; no mesh resampling implicit."""
    with open(path,'rb') as f:
        if f.readline().strip()!=b'ply':raise ValueError('Not PLY')
        lines=[]
        while True:
            line=f.readline()
            if not line:raise ValueError('Truncated PLY')
            lines.append(line.decode('ascii').strip())
            if line.strip()==b'end_header':break
        if 'format ascii 1.0' not in lines:raise ValueError('Only Stanford ASCII PLY supported')
        count=int(next(l.split()[-1] for l in lines if l.startswith('element vertex ')))
        props=[];in_vertex=False
        for l in lines:
            if l.startswith('element '):in_vertex=l.startswith('element vertex ')
            elif in_vertex and l.startswith('property '):props.append(l.split()[-1])
        xyz=[props.index(k) for k in ('x','y','z')]
        points=np.array([[float(v) for v in f.readline().split()] for _ in range(count)])[:,xyz]
    idx=np.arange(count)
    if n is not None:
        if n>count or n<=0:raise ValueError('Requested more original vertices than available')
        idx=np.sort(np.random.default_rng(seed).choice(count,n,replace=False))
    return np.full(len(idx),1/len(idx)),points[idx],dict(geometry='G3',source=str(path),sha256=digest(path),
        seed=seed,rng='PCG64',original_vertex_count=count,retained_indices=idx,sampling='without replacement',
        terms='Stanford research/free redistribution with acknowledgement; commercial permission required')


def emd_map(path,n=None,seed=1,threshold=0.):
    """MRC density masses; physical orthogonal grid, axis mapping, starts and origin preserved."""
    with open(path,'rb') as f:
        header=f.read(1024)
        if len(header)!=1024:raise ValueError('Truncated MRC header')
        endian='<'
        nx,ny,nz,mode=struct.unpack_from('<4i',header)
        if not(0<nx<100000 and 0<ny<100000 and 0<nz<100000 and mode in (0,1,2,6)):
            endian='>';nx,ny,nz,mode=struct.unpack_from('>4i',header)
        if mode not in (0,1,2,6):raise ValueError('Unsupported MRC mode')
        starts=np.array(struct.unpack_from(endian+'3i',header,16));grid=np.array(struct.unpack_from(endian+'3i',header,28))
        lengths=np.array(struct.unpack_from(endian+'3f',header,40));angles=np.array(struct.unpack_from(endian+'3f',header,52))
        axes=np.array(struct.unpack_from(endian+'3i',header,64))-1;nsymbt=struct.unpack_from(endian+'i',header,92)[0]
        origin=np.array(struct.unpack_from(endian+'3f',header,196))
        if sorted(axes)!=[0,1,2] or np.any(grid<=0) or np.any(lengths<=0) or not np.allclose(angles,90):raise ValueError('Unsupported MRC physical axes')
        if nsymbt<0:raise ValueError('Invalid MRC extended header')
        f.seek(1024+nsymbt);dtype=np.dtype(endian+{0:'i1',1:'i2',2:'f4',6:'u2'}[mode])
        raw=np.fromfile(f,dtype=dtype,count=nx*ny*nz).astype(float)
    if len(raw)!=nx*ny*nz or not np.isfinite(raw).all():raise ValueError('Invalid MRC payload')
    if threshold<0:raise ValueError('Density threshold must be nonnegative')
    idx=np.flatnonzero(raw>threshold)
    if n is not None:
        if n>len(idx) or n<=0:raise ValueError('Insufficient positive voxels')
        idx=np.sort(np.random.default_rng(seed).choice(idx,n,replace=False))
    zz,yy,xx=np.unravel_index(idx,(nz,ny,nx));crs=np.c_[xx,yy,zz]+starts
    physical=np.empty_like(crs,dtype=float);physical[:,axes]=crs
    points=physical*(lengths/grid)+origin
    a,x,meta=preprocess(raw[idx],points,geometry='G3',source=str(path),sha256=digest(path),seed=seed,
                       volume_shape=[nz,ny,nx],axis_mapping=axes+1,voxel_spacing=lengths/grid,origin=origin,
                       starts=starts,threshold=threshold,sampling='uniform subset then density weighting',selected_voxel_indices=idx)
    meta['retained_voxel_indices']=idx[meta['retained_indices']]
    return a,x,meta


def star_arrays(path,source_key='X',target_key='Y'):
    """Load an explicitly exported numeric NPZ, never unpickle downloaded Torch files."""
    with np.load(path,allow_pickle=False) as f:x=np.array(f[source_key]);y=np.array(f[target_key])
    if x.ndim!=2 or y.ndim!=2 or x.shape[1]!=3 or y.shape[1]!=3:raise ValueError('STAR export needs n-by-3 arrays')
    provenance=dict(geometry='G3',source=str(path),sha256=digest(path),status='user-supplied STAR export; verify upstream terms')
    return (preprocess(np.ones(len(x)),x,**provenance),preprocess(np.ones(len(y)),y,**provenance))


def star_export(path,eta=.05):
    """Numeric NPZ export preserving Bai notebook keys X0, X0.05, Y0.05, etc."""
    if eta not in (.05,.1):raise ValueError('Published notebook eta is .05 or .1')
    with np.load(path,allow_pickle=False) as f:
        original=np.array(f['X0'])
        if original.ndim!=2 or original.shape[1]!=3:raise ValueError('Invalid X0')
        n0=len(original)
    source,target=star_arrays(path,'X'+str(eta),'Y'+str(eta))
    for item in (source,target):
        item[2].update(original_count=n0,eta=eta,notebook_commit='6d02cb50faf1667a9d23bc2ab7c6911a8895f8c2')
    return source,target
