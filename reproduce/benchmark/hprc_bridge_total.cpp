// Thin array bridge to the unmodified HPR-LP-C v0.1.3 API.
// stats[6] records timing.total_time
// (presolve + setup + scaling + solve); stats[0] = result.time is the solve phase only.
#include "HPRLP.h"
#include <cstring>
#include <cstdlib>
extern "C" int lcot_hpr_solve(int m, int n, int nnz, const int* rowptr,
 const int* colind, const double* av, const double* al, const double* au,
 const double* lb, const double* ub, const double* cost, double offset,
 double tolerance, double limit, int presolve, double* x, double* y,
 double* z, double* stats, char* status) {
 auto model=create_model_from_arrays_with_obj_constant(m,n,nnz,rowptr,colind,av,
  al,au,lb,ub,cost,offset,false);
 if(!model) return -1;
 HPRLP_parameters p; p.stop_tol=tolerance; p.time_limit=limit; p.device_number=0;
 p.use_presolve=presolve!=0; if(!presolve)p.presolver=HPRLP_PRESOLVER_NONE;
 auto r=solve(model,&p);
 std::strncpy(status,r.status,63); status[63]=0;
 stats[0]=r.time; stats[1]=r.primal_obj; stats[2]=r.residuals;
 stats[3]=r.gap; stats[4]=r.iter; stats[5]=r.presolve_time; stats[6]=r.timing.total_time;
 int ok=r.x && r.y && r.z;
 if(ok){std::memcpy(x,r.x,n*sizeof(double));std::memcpy(y,r.y,m*sizeof(double));std::memcpy(z,r.z,n*sizeof(double));}
 std::free(r.x);std::free(r.y);std::free(r.z);free_model(model);
 return ok?0:-2;
}
