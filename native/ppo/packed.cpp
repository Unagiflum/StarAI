// Compile only this translation unit for AVX2. Called after CPU and
// arithmetic compatibility checks in native.py. One output tile has two
// independent AVX registers per row, with up to six rows sharing weights.
#include <immintrin.h>

namespace {
template <int Rows> void hidden(const float *x, const float *weights, const float *bias, float *y, int n) {
    for (int out = 0; out < 512; out += 16) {
        auto w = weights + out * n;
        // OpenBLAS Haswell SGEMM on the two-row reflected inputs accumulates
        // these inner panels separately. Adding the bias early changes logits.
        for (int start = 0, end = 0; start < n; start = end) {
            end = n == 512 ? start + 256 : start == 0 ? 320 : start == 320 ? 504 : 682;
            __m256 lo[Rows], hi[Rows];
            for (int row = 0; row < Rows; ++row)
                lo[row] = hi[row] = _mm256_setzero_ps();
            for (int i = start; i < end; ++i, w += 16) {
                auto left = _mm256_loadu_ps(w), right = _mm256_loadu_ps(w + 8);
                for (int row = 0; row < Rows; ++row) {
                    auto value = _mm256_broadcast_ss(x + row * n + i);
                    lo[row] = _mm256_fmadd_ps(value, left, lo[row]);
                    hi[row] = _mm256_fmadd_ps(value, right, hi[row]);
                }
            }
            for (int row = 0; row < Rows; ++row) {
                float *z = y + row * 512 + out;
                if (start) {
                    lo[row] = _mm256_add_ps(_mm256_loadu_ps(z), lo[row]);
                    hi[row] = _mm256_add_ps(_mm256_loadu_ps(z + 8), hi[row]);
                }
                if (end == n) {
                    lo[row] = _mm256_max_ps(_mm256_add_ps(lo[row], _mm256_loadu_ps(bias + out)),
                                            _mm256_setzero_ps());
                    hi[row] = _mm256_max_ps(_mm256_add_ps(hi[row], _mm256_loadu_ps(bias + out + 8)),
                                            _mm256_setzero_ps());
                }
                _mm256_storeu_ps(z, lo[row]);
                _mm256_storeu_ps(z + 8, hi[row]);
            }
        }
    }
}
} // namespace

void sharedHidden(int rows, const float *x, const float *w, const float *bias, float *y, int n) {
    if (rows == 6)
        hidden<6>(x, w, bias, y, n);
    else if (rows == 4)
        hidden<4>(x, w, bias, y, n);
    else
        hidden<2>(x, w, bias, y, n);
}
