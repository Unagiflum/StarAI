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
// Unreflected pilots use NumPy's matrix-vector kernel. The ordinary row
// layout is already contiguous. Reuse each load for up to three fights,
// retaining eight independent partial sums per output and input row.
inline __m128 fold(__m256 v) {
    return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
}
template <int Rows> void vectors(const float *x, const float *w, float *y, int n) {
    const float *bias = w + n * 512;
    for (int col = 0; col < 512; col += 4) {
        __m256 partial[Rows][4];
        for (auto &sums : partial)
            for (auto &s : sums)
                s = _mm256_setzero_ps();
        for (int i = 0; i + 8 <= n; i += 8) {
            __m256 inputs[Rows];
            for (int r = 0; r < Rows; ++r)
                inputs[r] = _mm256_loadu_ps(x + r * n + i);
            for (int j = 0; j < 4; ++j) {
                auto weight = _mm256_loadu_ps(w + (col + j) * n + i);
                for (int r = 0; r < Rows; ++r)
                    partial[r][j] = _mm256_fmadd_ps(weight, inputs[r], partial[r][j]);
            }
        }
        for (int r = 0; r < Rows; ++r) {
            auto &s = partial[r];
            auto a = _mm_hadd_ps(fold(s[0]), fold(s[1]));
            auto b = _mm_hadd_ps(fold(s[2]), fold(s[3]));
            auto sum = _mm_hadd_ps(a, b);
            // Haswell SGEMV adds the two trailing products separately
            // from the inner loop. Fusing either product changes rounding.
            if (n == 682) {
                auto tail = [&](int i) {
                    auto p = w + col * n + i;
                    return _mm_mul_ps(_mm_set1_ps(x[r * n + i]),
                                      _mm_setr_ps(p[0], p[n], p[2 * n], p[3 * n]));
                };
                sum = _mm_add_ps(sum, _mm_add_ps(tail(680), tail(681)));
            }
            auto value = _mm_add_ps(sum, _mm_loadu_ps(bias + col));
            _mm_storeu_ps(y + r * 512 + col, _mm_max_ps(value, _mm_setzero_ps()));
        }
    }
}
} // namespace

void sharedVector(int rows, const float *x, const float *w, float *y, int n) {
    if (rows == 3)
        vectors<3>(x, w, y, n);
    else
        vectors<2>(x, w, y, n);
}

void sharedHidden(int rows, const float *x, const float *w, const float *bias, float *y, int n) {
    if (rows == 6)
        hidden<6>(x, w, bias, y, n);
    else if (rows == 4)
        hidden<4>(x, w, bias, y, n);
    else
        hidden<2>(x, w, bias, y, n);
}
