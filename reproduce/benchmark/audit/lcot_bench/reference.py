"""Tiny explicit HiGHS LP oracle. Deliberately refuses benchmark-scale solves."""
import numpy as np
from scipy.optimize import linprog
from .evaluate import evaluate


def solve(pb, objective=None, face=None):
    pb.validate();m,n=pb.shape;N=m*n
    if max(m,n)>300 or N>4096: raise ValueError('Tiny local oracle only (<=300 points and <=4096 arcs)')
    c=pb.cost.matrix(m,n) if objective is None else objective
    aux=sum(len(r.rhs) for r in pb.rows if r.sense=='l1'); size=N+aux
    eq=[];be=[];ineq=[];bi=[];tags_e=[];tags_i=[]
    def add(v,rhs,sense,tag):
        if len(v)==N: v=np.r_[v,np.zeros(aux)]
        if sense=='eq': eq.append(v);be.append(rhs);tags_e.append(tag)
        else: ineq.append(v);bi.append(rhs);tags_i.append(tag)
    for i in range(m):
        v=np.zeros((m,n));v[i,:]=1;add(v.ravel(),pb.a[i],pb.marginal_sense,('a',i))
    for j in range(n):
        v=np.zeros((m,n));v[:,j]=1;add(v.ravel(),pb.b[j],pb.marginal_sense,('b',j))
    offset=N
    for k,r in enumerate(pb.rows):
        matrix=r.explicit(m,n)
        for l,v in enumerate(matrix):
            if r.sense=='l1':
                for sign in (1,-1):
                    row=np.r_[sign*v,np.zeros(aux)];row[offset+l]=-1
                    add(row,sign*r.rhs[l],'le',('rel',k,l,sign))
            else: add(v,r.rhs[l],r.sense,('w',k,l))
        if r.sense=='l1':
            v=np.zeros(size);v[offset:offset+len(r.rhs)]=1;add(v,r.epsilon,'le',('lambda',k));offset+=len(r.rhs)
    if face is not None: add(pb.cost.matrix(m,n).ravel(),face,'eq',('face',))
    bounds=[(0,None)]*size
    for i,j,u in zip(pb.cap_i,pb.cap_j,pb.cap_u): bounds[i*n+j]=(0,u)
    res=linprog(np.r_[c.ravel(),np.zeros(aux)],A_eq=np.array(eq) if eq else None,b_eq=be or None,
                A_ub=np.array(ineq) if ineq else None,b_ub=bi or None,bounds=bounds,method='highs',
                options={'time_limit':5.,'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not res.success: raise ValueError('Tiny LP failed: '+res.message)
    a=np.zeros(m);b=np.zeros(n);w=[np.zeros(len(r.rhs)) for r in pb.rows];lam=np.zeros(len(w))
    for tags,dual in [(tags_e,res.eqlin.marginals),(tags_i,res.ineqlin.marginals)]:
        for tag,d in zip(tags,-dual):
            if tag[0]=='a':a[tag[1]]=d
            elif tag[0]=='b':b[tag[1]]=d
            elif tag[0]=='w':w[tag[1]][tag[2]]=d
            elif tag[0]=='rel':w[tag[1]][tag[2]]+=tag[3]*d
            elif tag[0]=='lambda':lam[tag[1]]=d
    z=-np.asarray(res.upper.marginals)[pb.cap_i*n+pb.cap_j]
    p=res.x[:N].reshape(m,n)
    result=dict(p=p,alpha=a,beta=b,w=w,z=z,lambdas=lam,objective=float(res.fun),status=res.message)
    if objective is None and face is None: result['evaluation']=evaluate(pb,p,a,b,w,z,lam,reference=res.fun)
    return result


def certified_baseline(pb):
    if pb.rows or len(pb.cap_u) or pb.marginal_sense!='eq':raise ValueError('Expected balanced base problem')
    result=solve(pb)
    if result['evaluation']['eta_max']>1e-9 or result['evaluation']['min_full_reduced_cost'] < -1e-9:
        raise ValueError('Reference failed residual gate')
    return result
