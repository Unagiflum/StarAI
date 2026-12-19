#pragma once
#include "sample.hpp"

// NumPy's Windows wheel exposes the ILP64 CBLAS interface. All pointers
// resolve to native functions. Each job owns independent PCG64 state.
using Dim = int64_t;
using Gemm = void (*)(int, int, int, Dim, Dim, Dim, float, const float *, Dim, const float *, Dim, float,
                      float *, Dim);
using Gemv = void (*)(int, int, Dim, Dim, float, const float *, Dim, const float *, Dim, float, float *,
                      Dim);
extern "C" double random_gumbel(void *, double, double);
static Gemm gemm;
static Gemv gemv;
API void bind(Gemm matrix, Gemv vector) {
    gemm = matrix;
    gemv = vector;
}

inline int neural(Pilot &p, float *row, float *trace) {
    alignas(64) float a[1364], b[1024];
    int count = p.symmetry ? 2 : 1;
    std::copy_n(row, 682, a);
    if (p.symmetry)
        for (int k = 0; k < 682; k++)
            a[682 + k] = row[flip[k]] * signs[k];
    const float *w = p.weights + 1364;
    float *x = a, *y = b;
    int n = 682;
    for (int m : {512, 512, 24}) {
        if (count == 2)
            gemm(101, 111, 112, 2, m, n, 1, x, n, w, n, 0, y, m);
        else
            gemv(101, 111, m, n, 1, w, n, x, 1, 0, y, 1);
        w += m * n;
        for (int i = 0; i < count; i++)
            for (int k = 0; k < m; k++) {
                auto &z = y[i * m + k];
                z += w[k];
                if (m != 24) z = max(0.f, z);
            }
        w += m;
        n = m;
        std::swap(x, y);
    }
    double best = -INFINITY;
    int choice = 0;
    for (int k = 0; k < 24; k++) {
        float v = p.symmetry ? (x[k] + x[24 + opposite[k]]) * .5f : x[k];
        if (trace) trace[k] = v;
        double score = p.greedy ? v : v + random_gumbel(p.rng, 0., 1.);
        if (score > best) {
            best = score;
            choice = k;
        }
    }
    return choice;
}
