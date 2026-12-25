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

inline void reflect(float *input, const float *row) {
    std::copy_n(row, 682, input);
    for (int k = 0; k < 682; k++)
        input[682 + k] = row[flip[k]] * signs[k];
}
inline void layer(int count, const float *x, const float *w, float *y, int n, int m) {
    if (count == 2)
        gemm(101, 111, 112, 2, m, n, 1, x, n, w, n, 0, y, m);
    else
        gemv(101, 111, m, n, 1, w, n, x, 1, 0, y, 1);
    for (int i = 0; i < count; i++)
        for (int k = 0; k < m; k++) {
            auto &z = y[i * m + k];
            z += w[m * n + k];
            if (m != 24) z = max(0.f, z);
        }
}
inline int choose(Pilot &p, const float *x, float *trace) {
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
inline int neural(Pilot &p, float *row, float *trace) {
    alignas(64) float a[1364], b[1024];
    int count = p.symmetry ? 2 : 1;
    if (p.symmetry)
        reflect(a, row);
    else
        std::copy_n(row, 682, a);
    const float *w = p.weights + 1364;
    layer(count, a, w, b, 682, 512);
    w += 683 * 512;
    layer(count, b, w, a, 512, 512);
    w += 513 * 512;
    layer(count, a, w, b, 512, 24);
    return choose(p, b, trace);
}

// The SIMD entry point is in a separate translation unit so builds remain
// usable without AVX2. Verify both panel sizes against the loaded BLAS once.
void sharedHidden(int rows, const float *x, const float *w, const float *bias, float *y, int n);
API int compatible_hidden(const float *weights, const float *packed, const float *x) {
    alignas(64) float reference[6 * 512], actual[6 * 512];
    if (!weights || !packed || !x || !gemm) return 0;
    for (int n : {682, 512}) {
        for (int i = 0; i < 6; i += 2)
            layer(2, x + i * n, weights, reference + i * 512, n, 512);
        for (int rows : {2, 4, 6}) {
            sharedHidden(rows, x, packed, weights + n * 512, actual, n);
            if (memcmp(reference, actual, rows * 512 * sizeof(float))) return 0;
        }
        weights += (n + 1) * 512;
        packed += n * 512;
    }
    return 1;
}

// Unreflected opponent groups share the original row-major weights.
// Check this reduction independently of the reflected SGEMM kernel.
void sharedVector(int rows, const float *x, const float *w, float *y, int n);
API int compatible_vector(const float *weights, const float *x) {
    alignas(64) float reference[3 * 512], actual[3 * 512];
    if (!weights || !x || !gemv) return 0;
    for (int n : {682, 512}) {
        for (int i = 0; i < 3; ++i)
            layer(1, x + i * n, weights, reference + i * 512, n, 512);
        for (int rows : {2, 3}) {
            sharedVector(rows, x, weights, actual, n);
            if (memcmp(reference, actual, rows * 512 * sizeof(float))) return 0;
        }
        weights += (n + 1) * 512;
    }
    return 1;
}
