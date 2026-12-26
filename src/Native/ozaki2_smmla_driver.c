// SPDX-License-Identifier: Apache-2.0
// OpenMP C driver for the aarch64 i8mm SMMLA 8x8 micro-kernel (Kouya 2026, Sec. 8).
// Implements packing into SMMLA panel layout and parallel int8 GEMM C = A * B.

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

extern void ozaki2_smmla_8x8_kernel(
    int32_t *C, int64_t ldc, const int8_t *PA, const int8_t *PB, int64_t KB8);

// Pack A (M x K, row-major) into PA (M_pad/8 * KB8 * 64 bytes)
void ozaki2_pack_A_smmla(const int8_t *A, int64_t M, int64_t K, int8_t *PA) {
    int64_t M8 = (M + 7) / 8;
    int64_t KB8 = (K + 7) / 8;
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t mi = 0; mi < M8; ++mi) {
        for (int64_t kb = 0; kb < KB8; ++kb) {
            int8_t *dst = PA + (mi * KB8 + kb) * 64;
            for (int64_t r = 0; r < 4; ++r) {
                for (int64_t p = 0; p < 2; ++p) {
                    int64_t row = 8 * mi + 2 * r + p;
                    int8_t *d = dst + r * 16 + p * 8;
                    if (row < M) {
                        const int8_t *src = A + row * K + 8 * kb;
                        int64_t rem = K - 8 * kb;
                        if (rem >= 8) {
                            memcpy(d, src, 8);
                        } else {
                            for (int64_t kk = 0; kk < 8; ++kk)
                                d[kk] = (kk < rem) ? src[kk] : 0;
                        }
                    } else {
                        memset(d, 0, 8);
                    }
                }
            }
        }
    }
}

// Pack B (K x N, row-major) into PB (N_pad/8 * KB8 * 64 bytes)
void ozaki2_pack_B_smmla(const int8_t *B, int64_t K, int64_t N, int8_t *PB) {
    int64_t N8 = (N + 7) / 8;
    int64_t KB8 = (K + 7) / 8;
#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t nj = 0; nj < N8; ++nj) {
        for (int64_t kb = 0; kb < KB8; ++kb) {
            int8_t *dst = PB + (nj * KB8 + kb) * 64;
            for (int64_t c = 0; c < 4; ++c) {
                for (int64_t p = 0; p < 2; ++p) {
                    int64_t col = 8 * nj + 2 * c + p;
                    int8_t *d = dst + c * 16 + p * 8;
                    if (col < N) {
                        int64_t rem = K - 8 * kb;
                        int64_t klim = rem >= 8 ? 8 : rem;
                        for (int64_t kk = 0; kk < klim; ++kk)
                            d[kk] = B[(8 * kb + kk) * N + col];
                        for (int64_t kk = klim; kk < 8; ++kk)
                            d[kk] = 0;
                    } else {
                        memset(d, 0, 8);
                    }
                }
            }
        }
    }
}

// Exact INT8 x INT8 -> INT32 GEMM (row-major M x K * K x N -> M x N)
// Uses schedule(dynamic, 1) for big.LITTLE Cortex-X925/A725 load balancing.
void ozaki2_smmla_int8_gemm(
    const int8_t *A, const int8_t *B, int32_t *C,
    int64_t M, int64_t N, int64_t K)
{
    int64_t M8 = (M + 7) / 8;
    int64_t N8 = (N + 7) / 8;
    int64_t KB8 = (K + 7) / 8;
    int64_t Mpad = M8 * 8;
    int64_t Npad = N8 * 8;

    int8_t *PA = (int8_t *)aligned_alloc(64, (size_t)(M8 * KB8 * 64));
    int8_t *PB = (int8_t *)aligned_alloc(64, (size_t)(N8 * KB8 * 64));
    int32_t *Cpad = (Mpad == M && Npad == N) ? C :
        (int32_t *)aligned_alloc(64, (size_t)(Mpad * Npad * sizeof(int32_t)));

    ozaki2_pack_A_smmla(A, M, K, PA);
    ozaki2_pack_B_smmla(B, K, N, PB);

#pragma omp parallel for schedule(dynamic, 1)
    for (int64_t mi = 0; mi < M8; ++mi) {
        const int8_t *pa = PA + mi * KB8 * 64;
        for (int64_t nj = 0; nj < N8; ++nj) {
            const int8_t *pb = PB + nj * KB8 * 64;
            int32_t *ctile = Cpad + (8 * mi) * Npad + 8 * nj;
            ozaki2_smmla_8x8_kernel(ctile, Npad, pa, pb, KB8);
        }
    }

    if (Cpad != C) {
        for (int64_t i = 0; i < M; ++i)
            memcpy(C + i * N, Cpad + i * Npad, (size_t)N * sizeof(int32_t));
        free(Cpad);
    }
    free(PA);
    free(PB);
}
