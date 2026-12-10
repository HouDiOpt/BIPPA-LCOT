// Elementwise transcendental part of gside_cpu.geval, compiled with -ffast-math so that GCC calls glibc's SIMD
// (libmvec) exp / log1p. No reductions here: every sum stays in gside_cpu.cpp (precise, compensated).
#include <cmath>
extern "C" void vsoft(int n, const double* z, double* ez, double* lp) {
#pragma omp simd
  for (int j = 0; j < n; j++) { double e = std::exp(-std::fabs(z[j])); ez[j] = e; lp[j] = std::log1p(e); }
}
