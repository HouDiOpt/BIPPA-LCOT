// Fused one-thread CPU kernels for finite bounds with multiple centred scalar side rows.
// D'_k(i,j) = D_k(i,j) - rp_k(i) - cc_k(j)   (centring.py shifts; rp = r - mu)
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void vsoft(int n, const double* z, double* ez, double* lp);
extern "C" {

// G = -T C + sum_k sw_k D'_k   (row-major m x n)
void gfill(int m, int n, int R, double T, const double* C, const double* sw, const int64_t* Dp, const double* rp,
           const double* cc, double* G) {
  const double** D = (const double**)Dp;
  for (int i = 0; i < m; i++) {
    const double* c = C + (int64_t)i * n; double* g = G + (int64_t)i * n;
    for (int j = 0; j < n; j++) g[j] = -T * c[j];
    for (int k = 0; k < R; k++) {
      const double* d = D[k] + (int64_t)i * n; const double* ck = cc + (int64_t)k * n; double s = sw[k], r = rp[(int64_t)k * m + i];
      for (int j = 0; j < n; j++) g[j] += s * (d[j] - r - ck[j]);
    }
  }
}

// out = la_i + lb_j + G_ij on rows s:e (all columns)
void qrows(int s, int e, int n, const double* la, const double* lb, const double* G, double* out) {
  for (int i = s; i < e; i++) {
    const double* g = G + (int64_t)i * n; double* o = out + (int64_t)(i - s) * n; double l = la[i];
    for (int j = 0; j < n; j++) o[j] = l + lb[j] + g[j];
  }
}

// generic_side.solve evaluate(x): q = la + lb + G - sum_k x_k D'_k, z = q - log U, p = expit(z), P = U p,
// f_k = <D'_k, P>, H_kl = sum D'_k D'_l P (1 - p), value = sum U logaddexp(0, z), rr = P 1, cc = P^T 1.
void geval(int m, int n, int R, const double* la, const double* lb, const double* G, const int64_t* Dp, const double* rp,
           const double* cc, const double* x, const double* lua, const double* lub, const double* ca, const double* b, int hess,
           double* f, double* H, double* value, double* rr, double* ccol) {
  const double** D = (const double**)Dp;
  // per-row partial sums, combined across rows with Neumaier compensation (numpy-level accuracy for the line search)
  double v = 0., vc = 0., fl[16] = {0}, fc[16] = {0}, Hl[256] = {0}, Hc[256] = {0};
  auto nadd = [](double& s, double& c, double x) { double t = s + x; c += std::fabs(s) >= std::fabs(x) ? (s - t) + x : (x - t) + s; s = t; };
  for (int j = 0; j < n; j++) ccol[j] = 0.;
  // row buffers: centred coefficients (R x n), z, exp(-|z|), log1p(exp(-|z|))
  std::vector<double> dbuf((size_t)R * n), zb(n), eb(n), lb1(n);
  for (int i = 0; i < m; i++) {
    const double* g = G + (int64_t)i * n; double li = la[i], lu = lua[i], ci = ca[i], rs = 0., vr = 0., fr[16] = {0}, Hr[256] = {0};
    for (int k = 0; k < R; k++) {
      const double* d = D[k] + (int64_t)i * n; const double* ck = cc + (int64_t)k * n; double r = rp[(int64_t)k * m + i];
      double* dd = dbuf.data() + (size_t)k * n;
      for (int j = 0; j < n; j++) { double t = d[j] - r - ck[j]; dd[j] = t; }
    }
    // z = q - sum_k x_k D'_k - log U (same association as before: q - s - log U)
    for (int j = 0; j < n; j++) { double s = 0.; for (int k = 0; k < R; k++) s += x[k] * dbuf[(size_t)k * n + j];
      zb[j] = (li + lb[j] + g[j]) - s - (lu + lub[j]); }
    vsoft(n, zb.data(), eb.data(), lb1.data());
    for (int j = 0; j < n; j++) {
      double z = zb[j], ez = eb[j], U = ci * b[j];
      double p = z >= 0 ? 1. / (1. + ez) : ez / (1. + ez), P = U * p;
      vr += U * ((z > 0 ? z : 0.) + lb1[j]);
      for (int k = 0; k < R; k++) fr[k] += dbuf[(size_t)k * n + j] * P;
      if (hess) { double w = P * (1. - p); for (int k = 0; k < R; k++) { double t = dbuf[(size_t)k * n + j] * w; for (int l = 0; l <= k; l++) Hr[k * 16 + l] += t * dbuf[(size_t)l * n + j]; } }
      rs += P; ccol[j] += P;
    }
    rr[i] = rs; nadd(v, vc, vr);
    for (int k = 0; k < R; k++) { nadd(fl[k], fc[k], fr[k]); if (hess) for (int l = 0; l <= k; l++) nadd(Hl[k * 16 + l], Hc[k * 16 + l], Hr[k * 16 + l]); }
  }
  v += vc;
  for (int k = 0; k < R; k++) { fl[k] += fc[k]; for (int l = 0; l <= k; l++) Hl[k * 16 + l] += Hc[k * 16 + l]; }
  for (int k = 0; k < R; k++) { f[k] = fl[k]; for (int l = 0; l < R; l++) H[k * R + l] = hess ? (l <= k ? Hl[k * 16 + l] : Hl[l * 16 + k]) : 0.; }
  *value = v;
}
}
