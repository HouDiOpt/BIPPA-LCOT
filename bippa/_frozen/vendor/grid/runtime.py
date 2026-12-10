"""Convert grid coordinates to canonical order."""
import os,sys
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=Path(os.environ.get('LCOT_SOURCE_ROOT',str(D.parent)))
sys.path.insert(0,str(ROOT/'standard_set'))
import numpy as np

def canonical(pb,L):
    ids=[]
    for key in ('x','y'):
        xy=pb.cost.data[key];ij=np.rint(xy*L).astype(int)
        assert np.max(np.abs(xy-ij/L))<1e-12
        index=ij[:,0]*L+ij[:,1];assert np.array_equal(np.sort(index),np.arange(L*L))
        ids.append(index)
    a=np.empty(L*L);b=np.empty(L*L);a[ids[0]]=pb.a;b[ids[1]]=pb.b
    return a,b,*ids
