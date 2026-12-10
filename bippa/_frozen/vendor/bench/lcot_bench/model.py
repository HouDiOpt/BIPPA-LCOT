"""Portable LCOT schema v1. Transport flattening is row-major; no pickles."""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy import sparse


def dense(x):
    return x.toarray() if sparse.issparse(x) else np.asarray(x)


@dataclass
class Cost:
    kind: str
    data: dict
    scale: float = 1.0

    def block(self, start, stop):
        d = self.data
        if self.kind == 'dense':
            c = d['C'][start:stop]
        elif self.kind == 'uniform_pcg64':
            bit=np.random.PCG64(int(d['seed']));bit.advance(int(d.get('offset',0))+int(start)*int(d['n']))
            c=np.random.Generator(bit).random((stop-start,int(d['n'])))
        elif self.kind == 'outer':
            c = d['f'][start:stop, None] * d['g'][None, :]
        elif self.kind in ('sqeuclidean', 'l1'):
            x, y = d['x'][start:stop], d['y']
            if self.kind == 'sqeuclidean':
                c = np.maximum((x*x).sum(1)[:, None] + (y*y).sum(1)[None, :] - 2*x@y.T, 0)
            else:
                c = sum(np.abs(x[:, k, None]-y[None, :, k]) for k in range(x.shape[1]))
        else:
            raise ValueError('Unknown cost kind: '+self.kind)
        return c * float(d.get('multiplier',1.)) / self.scale

    def matrix(self, m, n):
        if m*n > 90000:
            raise ValueError('Dense expansion is restricted to tiny unit tests')
        return self.block(0, m)


@dataclass
class Rows:
    """factored: r outer products; rowwise: P V - diag(P1) X; dense: tiny/global rows."""
    kind: str
    data: dict
    rhs: np.ndarray
    sense: str = 'eq'  # eq, le, l1 (one aggregate budget across this block)
    epsilon: float = 0.0
    name: str = ''

    def apply(self, p):
        d = self.data
        if self.kind == 'factored':
            return np.sum(d['f'] * (p @ d['g'].T).T, axis=1)
        if self.kind == 'rowwise':
            return (p @ d['V'] - np.asarray(p.sum(1)).reshape(-1, 1)*d['X']).ravel()
        if self.kind == 'dense':
            q=p.tocoo() if sparse.issparse(p) else None
            return (d['M'][:,q.row,q.col] @ q.data if q is not None else d['M'].reshape(len(self.rhs), -1) @ p.ravel())
        if self.kind == 'cost':
            c=Cost(**d['cost']);m,n=p.shape
            return np.array([sum(np.sum(c.block(i,min(i+128,m))*dense(p[i:i+128])) for i in range(0,m,128))])
        if self.kind == 'sparse':
            q=p.tocoo() if sparse.issparse(p) else None
            return (d['M'][:,q.row*p.shape[1]+q.col] @ q.data if q is not None else d['M'] @ p.ravel())
        raise ValueError(self.kind)

    def adjoint_block(self, w, start, stop, n):
        d = self.data
        if self.kind == 'cost':
            return w[0]*Cost(**d['cost']).block(start,stop)
        if self.kind == 'factored' and 'block_source' in d:
            g,h=d['block_shape'];table=np.zeros((g,h));table[:g-1,:h-1]=np.asarray(w).reshape(g-1,h-1)
            return table[d['block_source'][start:stop,None],d['block_target'][None,:]]
        if self.kind == 'factored':
            return (d['f'][:, start:stop].T*w) @ d['g']
        if self.kind == 'rowwise':
            z = w.reshape(d['X'].shape)[start:stop]
            return z @ d['V'].T - np.sum(z*d['X'][start:stop], axis=1)[:, None]
        M=d['M'][:,start:stop,:].reshape(len(w),-1) if self.kind=='dense' else d['M'][:,start*n:stop*n]
        return np.asarray(w @ M).reshape(stop-start,n)

    def explicit(self, m, n):
        if m*n*max(1, len(self.rhs)) > 2000000:
            raise ValueError('Explicit rows are restricted to tiny tests')
        return np.array([self.adjoint_block(w, 0, m, n).ravel() for w in np.eye(len(self.rhs))])


@dataclass
class Instance:
    a: np.ndarray
    b: np.ndarray
    cost: Cost
    rows: list = field(default_factory=list)
    marginal_sense: str = 'eq'
    cap_i: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    cap_j: np.ndarray = field(default_factory=lambda: np.array([], dtype=int))
    cap_u: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    manifest: dict = field(default_factory=dict)
    cap_product: float = 0.0  # Optional U = cap_product * a b^T, stored without mn indices.

    @property
    def shape(self):
        return len(self.a), len(self.b)

    def validate(self):
        m, n = self.shape
        if not np.isfinite(self.cap_product) or self.cap_product < 0:
            raise ValueError('Invalid product capacity')
        if self.cap_product and (len(self.cap_u) or self.rows):
            raise ValueError('Product capacities currently require no indexed caps or side rows')
        if not m or not n or not np.isfinite(self.a).all() or not np.isfinite(self.b).all():
            raise ValueError('Empty or nonfinite marginals')
        if np.min(self.a) <= 0 or np.min(self.b) <= 0:
            raise ValueError('Positive-mass preprocessing required')
        if abs(self.a.sum()-1)>1e-12 or abs(self.b.sum()-1)>1e-12:
            raise ValueError('Schema uses unit marginals')
        if self.marginal_sense not in ('eq', 'le'):
            raise ValueError('Unsupported marginal sense')
        if self.cost.scale <= 0 or not np.isfinite(self.cost.scale):
            raise ValueError('Invalid cost scale')
        if not np.issubdtype(self.cap_i.dtype,np.integer) or not np.issubdtype(self.cap_j.dtype,np.integer):
            raise ValueError('Capacity indices must be integers')
        if not (len(self.cap_i)==len(self.cap_j)==len(self.cap_u)):
            raise ValueError('Capacity lengths differ')
        if len(self.cap_u):
            if np.any(self.cap_i<0) or np.any(self.cap_i>=m) or np.any(self.cap_j<0) or np.any(self.cap_j>=n):
                raise ValueError('Capacity index out of range')
            if len(set(zip(self.cap_i,self.cap_j)))!=len(self.cap_u) or np.any(self.cap_u<0) or not np.isfinite(self.cap_u).all():
                raise ValueError('Duplicate or invalid capacities')
        for r in self.rows:
            if r.sense not in ('eq','le','l1') or not np.isfinite(r.epsilon) or r.epsilon<0 or r.rhs.ndim!=1 or not np.isfinite(r.rhs).all():
                raise ValueError('Invalid side row')
            d=r.data;k=len(r.rhs)
            if r.kind=='factored' and (d['f'].shape!=(k,m) or d['g'].shape!=(k,n)):
                raise ValueError('Factored row dimensions')
            if r.kind=='rowwise' and (d['V'].ndim!=2 or d['V'].shape[0]!=n or d['X'].shape!=(m,d['V'].shape[1]) or k!=m*d['V'].shape[1]):
                raise ValueError('Rowwise dimensions')
            if r.kind=='dense' and d['M'].shape!=(k,m,n):raise ValueError('Dense row dimensions')
            if r.kind=='sparse' and d['M'].shape!=(k,m*n):raise ValueError('Sparse row dimensions')
            if r.kind=='cost' and k!=1:raise ValueError('Cost row must be scalar')
            if r.kind not in ('factored','rowwise','dense','sparse','cost'):raise ValueError('Unknown row kind')
            for value in d.values():
                if isinstance(value,np.ndarray) and not np.isfinite(value).all():raise ValueError('Nonfinite operator')
        d=self.cost.data
        if self.cost.kind=='uniform_pcg64' and (d['m']!=m or d['n']!=n or int(d.get('offset',0))<0):raise ValueError('Procedural cost dimensions')
        if self.cost.kind=='dense' and d['C'].shape!=(m,n):raise ValueError('Cost dimensions')
        if self.cost.kind=='outer' and (d['f'].shape!=(m,) or d['g'].shape!=(n,)):raise ValueError('Cost factors')
        if self.cost.kind in ('sqeuclidean','l1') and (d['x'].ndim!=2 or d['y'].ndim!=2 or d['x'].shape[0]!=m or d['y'].shape[0]!=n or d['x'].shape[1]!=d['y'].shape[1]):raise ValueError('Cost coordinates')
        for value in d.values():
            if isinstance(value,np.ndarray) and not np.isfinite(value).all():raise ValueError('Nonfinite cost')
        return self


def save(instance, directory):
    """A manifest plus hashed NPZ arrays; all solvers must use load()."""
    instance.validate()
    path = Path(directory); path.mkdir(parents=True, exist_ok=True)
    arrays = {}
    def pack(x):
        if sparse.issparse(x):
            x=x.tocsr()
            return {'csr': [pack(x.data), pack(x.indices), pack(x.indptr), list(x.shape)]}
        if isinstance(x, np.ndarray):
            key='a'+str(len(arrays)); arrays[key]=x
            return {'array': key}
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, dict): return {k:pack(v) for k,v in x.items()}
        if isinstance(x, (list,tuple)): return [pack(v) for v in x]
        return x
    state = pack(dict(a=instance.a,b=instance.b,cost=vars(instance.cost),rows=[vars(r) for r in instance.rows],
                      marginal_sense=instance.marginal_sense,cap_i=instance.cap_i,cap_j=instance.cap_j,
                      cap_u=instance.cap_u,manifest=instance.manifest,cap_product=instance.cap_product))
    np.savez_compressed(path/'arrays.npz', **arrays)
    info={'schema':'lcot-bench-v1','transport_order':'C','state':state,
          'arrays_sha256':hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest()}
    (path/'manifest.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


def load(directory):
    path=Path(directory); info=json.loads((path/'manifest.json').read_text())
    if info['schema']!='lcot-bench-v1' or info['transport_order']!='C': raise ValueError('Schema mismatch')
    if hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest()!=info['arrays_sha256']:
        raise ValueError('Checksum mismatch')
    with np.load(path/'arrays.npz',allow_pickle=False) as arrays:
        def unpack(x):
            if isinstance(x,dict):
                if set(x)=={'array'}: return arrays[x['array']].copy()
                if set(x)=={'csr'}:
                    d,i,p,s=x['csr']; return sparse.csr_matrix((unpack(d),unpack(i),unpack(p)),shape=s)
                return {k:unpack(v) for k,v in x.items()}
            if isinstance(x,list): return [unpack(v) for v in x]
            return x
        state=unpack(info['state'])
    state['cost']=Cost(**state['cost']);state['rows']=[Rows(**r) for r in state['rows']]
    return Instance(**state).validate()
