from runtime_config import THREADS, MEMORY, SOFT_GB, DOTMARK
"""Sparse shared-format LP assembly and solver-independent dual decoding."""
import time
import numpy as np
from scipy import sparse
from lcot_bench.model import Cost


class NotRun(RuntimeError):
    pass


def estimate(pb):
    m,n=pb.shape; N=m*n; nz=2*N; aux=0
    for r in pb.rows:
        if r.kind=='sparse': count=r.data['M'].nnz
        elif r.kind=='rowwise': count=N*r.data['V'].shape[1]
        elif 'block_source' in r.data: count=N
        else: count=N*len(r.rhs)
        nz+=count*(2 if r.sense=='l1' else 1)
        if r.sense=='l1': aux+=len(r.rhs); nz+=3*len(r.rhs)
    return dict(variables=N+aux,nonzeros=int(nz),estimated_bytes=int(512e6+384*(N+aux)+96*nz),
                kind='conservative assembly plus solver working-set prediction, not measured RSS')


def coefficients(r,I,J,m,n):
    d=r.data; k=len(r.rhs); E=len(I)
    if r.kind=='sparse': return d['M'][:,I*n+J].tocsr()
    if r.kind=='dense': return sparse.csr_matrix(d['M'][:,I,J])
    if r.kind=='factored':
        if 'block_source' in d:
            g,h=d['block_shape']; a=d['block_source'][I]; b=d['block_target'][J]; take=(a<g-1)&(b<h-1)
            return sparse.csr_matrix((np.ones(take.sum()),(a[take]*(h-1)+b[take],np.flatnonzero(take))),shape=(k,E))
        return sparse.csr_matrix(d['f'][:,I]*d['g'][:,J])
    if r.kind=='rowwise':
        dim=d['V'].shape[1]
        return sparse.csr_matrix(((d['V'][J]-d['X'][I]).ravel(),((I[:,None]*dim+np.arange(dim)).ravel(),np.repeat(np.arange(E),dim))),shape=(k,E))
    if r.kind=='cost':
        c=Cost(**d['cost']); values=np.empty(E)
        first=int(I.min(initial=m));last=int(I.max(initial=-1))+1
        for start in range(first,last,32):
            take=(I>=start)&(I<start+32)
            if take.any(): values[take]=c.block(start,min(start+32,last))[I[take]-start,J[take]]
        return sparse.csr_matrix(values[None,:])
    raise ValueError(r.kind)


def assemble(pb,limit=MEMORY,density=True):
    pb.validate(); prediction=estimate(pb)
    if prediction['estimated_bytes']>limit: raise NotRun('memory: '+str(prediction))
    m,n=pb.shape; N=m*n; aux=sum(len(r.rhs) for r in pb.rows if r.sense=='l1'); size=N+aux
    parts=[]; rhs=[]; senses=[]; tags=[]
    def add(A,b,s,tt):
        parts.append(sparse.hstack([A,sparse.csr_matrix((A.shape[0],size-A.shape[1]))],format='csr'))
        rhs.extend(b); senses.extend([s]*len(b)); tags.extend(tt)
    I=np.repeat(np.arange(m),n); J=np.tile(np.arange(n),m); cols=np.arange(N)
    add(sparse.csr_matrix((np.ones(N),(I,cols)),shape=(m,N)),pb.a,pb.marginal_sense,[('a',i) for i in range(m)])
    add(sparse.csr_matrix((np.ones(N),(J,cols)),shape=(n,N)),pb.b,pb.marginal_sense,[('b',j) for j in range(n)])
    offset=0
    for k,r in enumerate(pb.rows):
        # Build in blocks to avoid a dense r-by-mn intermediate.
        M=sparse.hstack([coefficients(r,I[s:s+65536],J[s:s+65536],m,n) for s in range(0,N,65536)],format='csr')
        q=len(r.rhs)
        if r.sense=='l1':
            T=sparse.csr_matrix((-np.ones(q),(np.arange(q),offset+np.arange(q))),shape=(q,aux))
            for sign in (1,-1):add(sparse.hstack([sign*M,T],format='csr'),sign*r.rhs,'le',[('rel',k,l,sign) for l in range(q)])
            V=sparse.csr_matrix((np.ones(q),(np.zeros(q,int),N+offset+np.arange(q))),shape=(1,size))
            add(V,[r.epsilon],'le',[('lambda',k)]); offset+=q
        else: add(M,r.rhs,r.sense,[('w',k,l) for l in range(q)])
    c=np.zeros(size)
    for start in range(0,m,32): c[start*n:min(start+32,m)*n]=pb.cost.block(start,min(start+32,m)).ravel()
    ub=np.full(size,np.inf); ub[pb.cap_i*n+pb.cap_j]=pb.cap_u
    if pb.cap_product:
        ub[:N]=(pb.cap_product*pb.a[:,None]*pb.b).ravel()
    mass_scale=float(N) if pb.cap_product else 1.
    A=sparse.vstack(parts,format='csr')
    if pb.cap_product and density:
        weights=(pb.a[:,None]*pb.b).ravel()
        for i in range(m):A.data[A.indptr[i]:A.indptr[i+1]]=pb.b
        for j in range(n):A.data[A.indptr[m+j]:A.indptr[m+j+1]]=pb.a
        c*=mass_scale*weights;ub[:N]=pb.cap_product
        keep=m+n-1 if pb.marginal_sense=='eq' else m+n
        # Equal total mass makes the final target equality redundant. The
        # original evaluator still checks it, avoiding a singular normal system.
        A=A[:keep].tocsr()
        return dict(density_weights=weights,row_dual_scale=mass_scale*np.r_[pb.a,pb.b][:keep],mass_scale=mass_scale,A=A,rhs=np.ones(keep),eq=np.asarray(senses[:keep])=='eq',tags=tags[:keep],c=c,ub=ub,prediction=prediction)
    ub*=mass_scale
    return dict(mass_scale=mass_scale,A=A,rhs=np.asarray(rhs)*mass_scale,eq=np.asarray(senses)=='eq',tags=tags,c=c,ub=ub,prediction=prediction)


def decode(pb,data,x,pi,rc):
    if 'density_weights' in data:
        x=np.asarray(x)*data['density_weights'];pi=np.asarray(pi)/data['row_dual_scale']
    else:x=np.asarray(x)/data.get('mass_scale',1.)
    m,n=pb.shape; a=np.zeros(m); b=np.zeros(n); w=[np.zeros(len(r.rhs)) for r in pb.rows]; lam=np.zeros(len(w))
    for tag,v in zip(data['tags'],-np.asarray(pi)):
        if tag[0]=='a': a[tag[1]]=v
        elif tag[0]=='b': b[tag[1]]=v
        elif tag[0]=='w': w[tag[1]][tag[2]]=v
        elif tag[0]=='rel': w[tag[1]][tag[2]]+=tag[3]*v
        elif tag[0]=='lambda': lam[tag[1]]=v
    if pb.cap_product:
        # Minimal nonnegative upper multipliers for the decoded marginal duals.
        # This is an explicit valid bound-dual reconstruction, not a log-only objective.
        z=np.empty((m,n))
        for i in range(0,m,32):z[i:i+32]=np.maximum(-pb.cost.block(i,min(i+32,m))-a[i:i+32,None]-b,0)
    else:z=np.maximum(-np.asarray(rc)[pb.cap_i*n+pb.cap_j],0)
    return dict(p=sparse.csr_matrix(np.asarray(x[:m*n]).reshape(m,n)),alpha=a,beta=b,w=w,lambdas=lam,z=z,elastic_max=0.)


def solve_full(pb,method,deadline,threads=THREADS):
    if method=='HiGHS-IPM' and int(__import__('os').environ.get('LCOT_TIER',max(pb.shape)))>4096:raise NotRun('HiGHS-IPM only at smallest main tier')
    start=time.monotonic(); d=assemble(pb); built=time.monotonic()-start
    remaining=deadline-time.monotonic()
    if remaining<=0: raise TimeoutError('deadline during assembly')
    A=d['A']; eq=d['eq']; status='unknown'
    if method=='HiGHS-IPM':
        import highspy
        model=highspy.Highs()
        options=dict(threads=threads,solver='ipm',run_crossover='on',output_flag=False,
                     primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9,
                     ipm_optimality_tolerance=1e-12)
        try:
            for key,value in options.items():
                if model.setOptionValue(key,value)!=highspy.HighsStatus.kOk:
                    raise RuntimeError('HiGHS rejected option '+key)
            lp=highspy.HighsLp();lp.num_col_=len(d['c']);lp.num_row_=A.shape[0]
            lp.col_cost_=d['c'];lp.col_lower_=np.zeros(len(d['c']));lp.col_upper_=d['ub']
            lp.row_lower_=np.where(eq,d['rhs'],-highspy.kHighsInf);lp.row_upper_=d['rhs']
            lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise
            lp.a_matrix_.start_=A.indptr;lp.a_matrix_.index_=A.indices;lp.a_matrix_.value_=A.data
            if model.passModel(lp)!=highspy.HighsStatus.kOk:raise RuntimeError('HiGHS passModel failed')
            model.setOptionValue('time_limit',max(.001,deadline-time.monotonic()))
            result=model.run()
            while model.getModelStatus()==highspy.HighsModelStatus.kTimeLimit and deadline-time.monotonic()>1:
                model.setOptionValue('time_limit',model.getRunTime()+deadline-time.monotonic());result=model.run()
            status=model.modelStatusToString(model.getModelStatus());solution=model.getSolution()
            if result==highspy.HighsStatus.kError or not solution.value_valid or not solution.dual_valid:
                raise RuntimeError('HiGHS '+status+'; valid primal/dual required')
            out=decode(pb,d,solution.col_value,solution.row_dual,solution.col_dual)
            out['backend']=dict(api='highspy',version=model.version(),options=options)
        finally:model.clear()
    elif method.startswith('Gurobi-'):
        import gurobipy as gp
        model=gp.Model('stage2-full')
        try:
            for k,v in dict(Threads=threads,Method=2 if method=='Gurobi-Bar' else 1,Crossover=1,OutputFlag=0,SoftMemLimit=SOFT_GB,TimeLimit=remaining,FeasibilityTol=1e-9,OptimalityTol=1e-9,BarConvTol=1e-12).items(): model.setParam(k,v)
            robust=bool(__import__('os').environ.get('LCOT_GUROBI_ROBUST'))
            if robust:
                model.Params.Presolve=0;model.Params.NumericFocus=3;model.Params.BarHomogeneous=1
                model.Params.OutputFlag=1;model.Params.LogToConsole=0
                model.Params.LogFile=__import__('os').environ['LCOT_GUROBI_LOG']
            x=model.addMVar(len(d['c']),lb=0,ub=d['ub'],obj=d['c']); rows=model.addMConstr(A,x,np.where(eq,'=','<'),d['rhs'])
            model.Params.TimeLimit=max(.001,deadline-time.monotonic()); model.optimize()
            while model.Status==gp.GRB.TIME_LIMIT and deadline-time.monotonic()>1:
                model.Params.TimeLimit=deadline-time.monotonic();model.optimize()
            status=str(model.Status)
            if model.SolCount==0: raise RuntimeError('Gurobi status '+status)
            out=decode(pb,d,x.X,rows.Pi,x.RC)
            out['backend']=dict(api='gurobipy',mass_scale=d.get('mass_scale',1.),robust_presolve_off=robust)
        finally: model.dispose()
    elif method=='CPLEX-Bar':
        import cplex
        model=cplex.Cplex()
        try:
            model.set_log_stream(None);model.set_results_stream(None)
            model.parameters.threads.set(threads); model.parameters.lpmethod.set(4); model.parameters.barrier.crossover.set(1)
            model.parameters.simplex.tolerances.feasibility.set(1e-9);model.parameters.simplex.tolerances.optimality.set(1e-9)
            model.parameters.barrier.convergetol.set(1e-12);model.parameters.workmem.set(14000)
            model.variables.add(obj=d['c'].tolist(),lb=[0.]*len(d['c']),ub=np.minimum(d['ub'],cplex.infinity).tolist())
            # Chunk Python list conversion; never retain the whole matrix as Python objects.
            for s in range(0,A.shape[0],128):
                stop=min(s+128,A.shape[0]); rows=[cplex.SparsePair(ind=A.indices[A.indptr[i]:A.indptr[i+1]].tolist(),val=A.data[A.indptr[i]:A.indptr[i+1]].tolist()) for i in range(s,stop)]
                model.linear_constraints.add(lin_expr=rows,senses=''.join(np.where(eq[s:stop],'E','L')),rhs=d['rhs'][s:stop].tolist())
            model.parameters.timelimit.set(max(.001,deadline-time.monotonic())); model.solve(); status=model.solution.get_status_string()
            while 'time limit' in status.lower() and deadline-time.monotonic()>1:
                model.parameters.timelimit.set(deadline-time.monotonic());model.solve();status=model.solution.get_status_string()
            if not model.solution.is_primal_feasible(): raise RuntimeError('CPLEX '+status)
            out=decode(pb,d,model.solution.get_values(),model.solution.get_dual_values(),model.solution.get_reduced_costs())
        finally: model.end()
    else: raise ValueError(method)
    out['statistics']=dict(build_seconds=built,solve_and_extract_seconds=time.monotonic()-start-built,solver_status=status,threads=threads,prediction=d['prediction'],intermediate_iterates='not exposed with complete primal and dual by these adapters')
    return out
