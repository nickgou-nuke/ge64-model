/*
 * Clean-Room Apache-2.0 Cortex-X925 (ARMv9.2 NEON + i8mm SMMLA) DGEMM & Ozaki-II CRT
 * ===================================================================================
 * Target: 10x ARM Cortex-X925 (3.90 GHz, L1d=64KB, i8mm/svei8mm) on NVIDIA GB10 Spark.
 *
 * Exports (column-major, A is MxK, B is KxN, C is MxN):
 *   1. x925_dgemm_fp64(M, N, K, A, B, C)
 *      GotoBLAS/BLIS panel-packed 8x6 NEON float64x2_t microkernel (24 accumulators).
 *   2. x925_dgemm_i8mm_ozaki2(M, N, K, A, B, C)
 *      16-modulus Ozaki-II CRT via ARMv9.2 int8 SMMLA (vmmlaq_s32) 8x8 microkernel
 *      with 128-bit exact unsigned __int128 CRT reconstruction.
 */

#include <arm_neon.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FP64_MC 96
#define FP64_NC 96
#define FP64_KC 256

/* ---------------------------------------------------------------------------
 * 1. Clean-Room Cortex-X925 FP64 8x6 NEON Panel-Packed DGEMM
 * --------------------------------------------------------------------------- */

static void pack_A_8(int mc, int kc, const double *A, int lda, double *Ap) {
    for (int i = 0; i < mc; i += 8) {
        int ib = (mc - i < 8) ? (mc - i) : 8;
        if (ib == 8) {
            for (int k = 0; k < kc; ++k) {
                const double *src = A + i + (size_t)k * lda;
                if (k + 4 < kc) __builtin_prefetch(src + 4 * lda, 0, 1);
                float64x2_t v0 = vld1q_f64(src + 0);
                float64x2_t v1 = vld1q_f64(src + 2);
                float64x2_t v2 = vld1q_f64(src + 4);
                float64x2_t v3 = vld1q_f64(src + 6);
                vst1q_f64(Ap + 0, v0);
                vst1q_f64(Ap + 2, v1);
                vst1q_f64(Ap + 4, v2);
                vst1q_f64(Ap + 6, v3);
                Ap += 8;
            }
        } else {
            for (int k = 0; k < kc; ++k) {
                const double *src = A + i + (size_t)k * lda;
                int r = 0;
                for (; r < ib; ++r) Ap[r] = src[r];
                for (; r < 8; ++r) Ap[r] = 0.0;
                Ap += 8;
            }
        }
    }
}

static void pack_B_6(int kc, int nc, const double *B, int ldb, double *Bp) {
    for (int j = 0; j < nc; j += 6) {
        int jb = (nc - j < 6) ? (nc - j) : 6;
        if (jb == 6) {
            const double *b0 = B + (size_t)(j + 0) * ldb;
            const double *b1 = B + (size_t)(j + 1) * ldb;
            const double *b2 = B + (size_t)(j + 2) * ldb;
            const double *b3 = B + (size_t)(j + 3) * ldb;
            const double *b4 = B + (size_t)(j + 4) * ldb;
            const double *b5 = B + (size_t)(j + 5) * ldb;
            for (int k = 0; k < kc; ++k) {
                Bp[0] = b0[k];
                Bp[1] = b1[k];
                Bp[2] = b2[k];
                Bp[3] = b3[k];
                Bp[4] = b4[k];
                Bp[5] = b5[k];
                Bp += 6;
            }
        } else {
            for (int k = 0; k < kc; ++k) {
                int c = 0;
                for (; c < jb; ++c) Bp[c] = B[k + (size_t)(j + c) * ldb];
                for (; c < 6; ++c) Bp[c] = 0.0;
                Bp += 6;
            }
        }
    }
}

static inline void micro_8x6_fp64(int kc, const double * restrict Ap, const double * restrict Bp,
                                  double * restrict C, int ldc, int mr, int nr, int first_k) {
    float64x2_t c00 = vdupq_n_f64(0.0), c10 = vdupq_n_f64(0.0), c20 = vdupq_n_f64(0.0), c30 = vdupq_n_f64(0.0);
    float64x2_t c01 = vdupq_n_f64(0.0), c11 = vdupq_n_f64(0.0), c21 = vdupq_n_f64(0.0), c31 = vdupq_n_f64(0.0);
    float64x2_t c02 = vdupq_n_f64(0.0), c12 = vdupq_n_f64(0.0), c22 = vdupq_n_f64(0.0), c32 = vdupq_n_f64(0.0);
    float64x2_t c03 = vdupq_n_f64(0.0), c13 = vdupq_n_f64(0.0), c23 = vdupq_n_f64(0.0), c33 = vdupq_n_f64(0.0);
    float64x2_t c04 = vdupq_n_f64(0.0), c14 = vdupq_n_f64(0.0), c24 = vdupq_n_f64(0.0), c34 = vdupq_n_f64(0.0);
    float64x2_t c05 = vdupq_n_f64(0.0), c15 = vdupq_n_f64(0.0), c25 = vdupq_n_f64(0.0), c35 = vdupq_n_f64(0.0);

    for (int k = 0; k < kc; ++k) {
        if ((k & 3) == 0 && k + 8 < kc) {
            __builtin_prefetch(Ap + 64, 0, 1);
            __builtin_prefetch(Bp + 48, 0, 1);
        }
        float64x2_t a0 = vld1q_f64(Ap + 0);
        float64x2_t a1 = vld1q_f64(Ap + 2);
        float64x2_t a2 = vld1q_f64(Ap + 4);
        float64x2_t a3 = vld1q_f64(Ap + 6);

        float64x2_t b01 = vld1q_f64(Bp + 0);
        float64x2_t b23 = vld1q_f64(Bp + 2);
        float64x2_t b45 = vld1q_f64(Bp + 4);

        c00 = vfmaq_laneq_f64(c00, a0, b01, 0); c10 = vfmaq_laneq_f64(c10, a1, b01, 0);
        c20 = vfmaq_laneq_f64(c20, a2, b01, 0); c30 = vfmaq_laneq_f64(c30, a3, b01, 0);
        c01 = vfmaq_laneq_f64(c01, a0, b01, 1); c11 = vfmaq_laneq_f64(c11, a1, b01, 1);
        c21 = vfmaq_laneq_f64(c21, a2, b01, 1); c31 = vfmaq_laneq_f64(c31, a3, b01, 1);
        c02 = vfmaq_laneq_f64(c02, a0, b23, 0); c12 = vfmaq_laneq_f64(c12, a1, b23, 0);
        c22 = vfmaq_laneq_f64(c22, a2, b23, 0); c32 = vfmaq_laneq_f64(c32, a3, b23, 0);
        c03 = vfmaq_laneq_f64(c03, a0, b23, 1); c13 = vfmaq_laneq_f64(c13, a1, b23, 1);
        c23 = vfmaq_laneq_f64(c23, a2, b23, 1); c33 = vfmaq_laneq_f64(c33, a3, b23, 1);
        c04 = vfmaq_laneq_f64(c04, a0, b45, 0); c14 = vfmaq_laneq_f64(c14, a1, b45, 0);
        c24 = vfmaq_laneq_f64(c24, a2, b45, 0); c34 = vfmaq_laneq_f64(c34, a3, b45, 0);
        c05 = vfmaq_laneq_f64(c05, a0, b45, 1); c15 = vfmaq_laneq_f64(c15, a1, b45, 1);
        c25 = vfmaq_laneq_f64(c25, a2, b45, 1); c35 = vfmaq_laneq_f64(c35, a3, b45, 1);

        Ap += 8;
        Bp += 6;
    }

    if (mr == 8 && nr == 6) {
        float64x2_t *cols[6] = {&c00, &c01, &c02, &c03, &c04, &c05};
        float64x2_t acc[6][4] = {
            {c00, c10, c20, c30}, {c01, c11, c21, c31}, {c02, c12, c22, c32},
            {c03, c13, c23, c33}, {c04, c14, c24, c34}, {c05, c15, c25, c35}
        };
        (void)cols;
        for (int col = 0; col < 6; ++col) {
            double *dst = C + (size_t)col * ldc;
            if (first_k) {
                vst1q_f64(dst + 0, acc[col][0]);
                vst1q_f64(dst + 2, acc[col][1]);
                vst1q_f64(dst + 4, acc[col][2]);
                vst1q_f64(dst + 6, acc[col][3]);
            } else {
                vst1q_f64(dst + 0, vaddq_f64(vld1q_f64(dst + 0), acc[col][0]));
                vst1q_f64(dst + 2, vaddq_f64(vld1q_f64(dst + 2), acc[col][1]));
                vst1q_f64(dst + 4, vaddq_f64(vld1q_f64(dst + 4), acc[col][2]));
                vst1q_f64(dst + 6, vaddq_f64(vld1q_f64(dst + 6), acc[col][3]));
            }
        }
    } else {
        double buf[6][8];
        float64x2_t acc[6][4] = {
            {c00, c10, c20, c30}, {c01, c11, c21, c31}, {c02, c12, c22, c32},
            {c03, c13, c23, c33}, {c04, c14, c24, c34}, {c05, c15, c25, c35}
        };
        for (int col = 0; col < nr; ++col) {
            vst1q_f64(&buf[col][0], acc[col][0]);
            vst1q_f64(&buf[col][2], acc[col][1]);
            vst1q_f64(&buf[col][4], acc[col][2]);
            vst1q_f64(&buf[col][6], acc[col][3]);
            double *dst = C + (size_t)col * ldc;
            if (first_k) {
                for (int r = 0; r < mr; ++r) dst[r] = buf[col][r];
            } else {
                for (int r = 0; r < mr; ++r) dst[r] += buf[col][r];
            }
        }
    }
}

void x925_dgemm_fp64(int M, int N, int K, const double *A, const double *B, double *C) {
    double flops = 2.0 * (double)M * (double)N * (double)K;
    int use_omp = (flops >= 1.2e7);

    #pragma omp parallel if(use_omp)
    {
        double *Ap_buf = (double *)aligned_alloc(64, (size_t)(FP64_MC + 8) * FP64_KC * sizeof(double));
        double *Bp_buf = (double *)aligned_alloc(64, (size_t)FP64_KC * (FP64_NC + 8) * sizeof(double));

        #pragma omp for collapse(2) schedule(dynamic)
        for (int jc = 0; jc < N; jc += FP64_NC) {
            for (int ic = 0; ic < M; ic += FP64_MC) {
                int nc = (N - jc < FP64_NC) ? (N - jc) : FP64_NC;
                int mc = (M - ic < FP64_MC) ? (M - ic) : FP64_MC;
                for (int pc = 0; pc < K; pc += FP64_KC) {
                    int kc = (K - pc < FP64_KC) ? (K - pc) : FP64_KC;
                    int first_k = (pc == 0);
                    pack_B_6(kc, nc, B + pc + (size_t)jc * K, K, Bp_buf);
                    pack_A_8(mc, kc, A + ic + (size_t)pc * M, M, Ap_buf);

                    for (int j = 0; j < nc; j += 6) {
                        int nr = (nc - j < 6) ? (nc - j) : 6;
                        const double *Bp_tile = Bp_buf + (size_t)(j / 6) * 6 * kc;
                        for (int i = 0; i < mc; i += 8) {
                            int mr = (mc - i < 8) ? (mc - i) : 8;
                            const double *Ap_tile = Ap_buf + (size_t)(i / 8) * 8 * kc;
                            micro_8x6_fp64(kc, Ap_tile, Bp_tile, C + ic + i + (size_t)(jc + j) * M, M, mr, nr, first_k);
                        }
                    }
                }
            }
        }
        free(Ap_buf);
        free(Bp_buf);
    }
}

/* ---------------------------------------------------------------------------
 * 2. Clean-Room Cortex-X925 ARMv9.2 i8mm (SMMLA) 16-Modulus Ozaki-II CRT DGEMM
 * --------------------------------------------------------------------------- */

#define N_MOD16 16
static const int MODULI_16[N_MOD16] = {
    256, 255, 253, 251, 247, 241, 239, 233,
    229, 227, 223, 211, 199, 197, 193, 191
};

typedef struct {
    int inited;
    unsigned __int128 P;
    unsigned __int128 half_P;
    unsigned __int128 M_k[N_MOD16];
    uint32_t inv_k[N_MOD16];
    uint64_t magic64[N_MOD16];
    uint32_t magic32[N_MOD16];
} crt16_table_t;

static crt16_table_t g_crt16 = {0};

static int32_t mod_inv_u32(int64_t a, int64_t m) {
    int64_t t = 0, newt = 1;
    int64_t r = m, newr = ((a % m) + m) % m;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += m;
    return (int32_t)t;
}

static void init_crt16(void) {
    if (g_crt16.inited) return;
    unsigned __int128 P = 1;
    for (int k = 0; k < N_MOD16; ++k) {
        P *= (unsigned __int128)MODULI_16[k];
    }
    g_crt16.P = P;
    g_crt16.half_P = P >> 1;
    for (int k = 0; k < N_MOD16; ++k) {
        uint64_t mk = (uint64_t)MODULI_16[k];
        unsigned __int128 Mk = P / (unsigned __int128)mk;
        g_crt16.M_k[k] = Mk;
        int64_t rem = (int64_t)(Mk % (unsigned __int128)mk);
        g_crt16.inv_k[k] = (uint32_t)mod_inv_u32(rem, (int64_t)mk);
        g_crt16.magic64[k] = (uint64_t)((((unsigned __int128)1 << 64) + mk - 1) / mk);
        g_crt16.magic32[k] = (uint32_t)(((1ULL << 32) + mk - 1) / mk);
    }
    g_crt16.inited = 1;
}

/* Exact division-free AArch64 UMULH Barrett centered reduction for |q| <= 2^52 */
static inline int8_t centered_mod_i64_barrett(int64_t q, int m, uint64_t magic64) {
    if (m == 256) {
        return (int8_t)((uint8_t)(q & 255));
    }
    uint64_t u = (q < 0) ? (uint64_t)(-q) : (uint64_t)q;
    uint64_t quo = (uint64_t)(((unsigned __int128)u * magic64) >> 64);
    int64_t r = (int64_t)(u - quo * (uint64_t)m);
    if (q < 0) r = -r;
    int64_t half = (int64_t)(m >> 1);
    if (r > half) r -= (int64_t)m;
    else if (r < -half) r += (int64_t)m;
    return (int8_t)r;
}

/* Exact division-free non-negative mod m for signed 32-bit int32_t via UMULH */
static inline uint64_t fast_mod_pos_i32(int32_t raw, int m, uint64_t magic64) {
    if (m == 256) {
        return (uint64_t)((uint32_t)raw & 255U);
    }
    uint64_t u = (raw < 0) ? (uint64_t)(-(int64_t)raw) : (uint64_t)raw;
    uint64_t quo = (uint64_t)(((unsigned __int128)u * magic64) >> 64);
    uint64_t r = u - quo * (uint64_t)m;
    if (raw < 0 && r != 0) r = (uint64_t)m - r;
    return r;
}

static inline double __int128_to_double(__int128 x) {
    if (x == 0) return 0.0;
    int neg = (x < 0);
    unsigned __int128 ax = neg ? (unsigned __int128)(-x) : (unsigned __int128)x;
    uint64_t hi = (uint64_t)(ax >> 64);
    uint64_t lo = (uint64_t)ax;
    double val = ldexp((double)hi, 64) + (double)lo;
    return neg ? -val : val;
}

void x925_dgemm_i8mm_ozaki2(int M, int N, int K, const double *A, const double *B, double *C) {
    init_crt16();

    int Mp = (M + 7) & ~7;
    int Np = (N + 7) & ~7;
    int Kp = (K + 7) & ~7;

    int *shiftA = (int *)calloc((size_t)Mp, sizeof(int));
    int *shiftB = (int *)calloc((size_t)Np, sizeof(int));

    /* Compute row-wise power-of-2 integer shifts (52 - e_max) so |q| <= 2^52 */
    #pragma omp parallel for schedule(static) if(M >= 64)
    for (int i = 0; i < M; ++i) {
        double rmax = 0.0;
        for (int k = 0; k < K; ++k) {
            double v = fabs(A[i + (size_t)k * M]);
            if (v > rmax) rmax = v;
        }
        if (rmax == 0.0) {
            shiftA[i] = 0;
        } else {
            int emax = 0;
            frexp(rmax, &emax);
            shiftA[i] = 52 - emax;
        }
    }

    #pragma omp parallel for schedule(static) if(N >= 64)
    for (int j = 0; j < N; ++j) {
        double cmax = 0.0;
        const double *col = B + (size_t)j * K;
        for (int k = 0; k < K; ++k) {
            double v = fabs(col[k]);
            if (v > cmax) cmax = v;
        }
        if (cmax == 0.0) {
            shiftB[j] = 0;
        } else {
            int emax = 0;
            frexp(cmax, &emax);
            shiftB[j] = 52 - emax;
        }
    }

    /* Scaled int64 matrices Q_A (Mp x Kp row-panel friendly) and Q_B (Kp x Np col-major) */
    int64_t *QA = (int64_t *)aligned_alloc(64, (size_t)Mp * Kp * sizeof(int64_t));
    int64_t *QB = (int64_t *)aligned_alloc(64, (size_t)Kp * Np * sizeof(int64_t));
    memset(QA, 0, (size_t)Mp * Kp * sizeof(int64_t));
    memset(QB, 0, (size_t)Kp * Np * sizeof(int64_t));

    /* Store QA in (Mp x Kp) column-major for clean vectorization, or row-major (i * Kp + k) */
    #pragma omp parallel for schedule(static) if(M * K >= 16384)
    for (int i = 0; i < M; ++i) {
        int s = shiftA[i];
        int64_t *dst = QA + (size_t)i * Kp;
        for (int k = 0; k < K; ++k) {
            dst[k] = llround(ldexp(A[i + (size_t)k * M], s));
        }
    }

    #pragma omp parallel for schedule(static) if(N * K >= 16384)
    for (int j = 0; j < N; ++j) {
        int s = shiftB[j];
        int64_t *dst = QB + (size_t)j * Kp;
        const double *src = B + (size_t)j * K;
        for (int k = 0; k < K; ++k) {
            dst[k] = llround(ldexp(src[k], s));
        }
    }

    /* Packed SMMLA residue buffers across all 16 moduli:
     * Ap_m: for each modulus, (Mp/8) blocks of (Kp/8) steps of 4 int8x16_t strips = Mp * Kp bytes
     * Bp_m: for each modulus, (Np/8) blocks of (Kp/8) steps of 4 int8x16_t strips = Kp * Np bytes
     * C_crt: N_MOD16 slices of Mp * Np int32_t results
     */
    size_t szA = (size_t)Mp * Kp;
    size_t szB = (size_t)Kp * Np;
    size_t szC = (size_t)Mp * Np;
    int8_t *Ap_all = (int8_t *)aligned_alloc(64, (size_t)N_MOD16 * szA);
    int8_t *Bp_all = (int8_t *)aligned_alloc(64, (size_t)N_MOD16 * szB);
    int32_t *C_crt = (int32_t *)aligned_alloc(64, (size_t)N_MOD16 * szC * sizeof(int32_t));

    /* Parallel across the 16 independent CRT channels */
    #pragma omp parallel for schedule(dynamic, 1)
    for (int mod_idx = 0; mod_idx < N_MOD16; ++mod_idx) {
        int m = MODULI_16[mod_idx];
        uint64_t mag64 = g_crt16.magic64[mod_idx];
        int8_t *Ap = Ap_all + (size_t)mod_idx * szA;
        int8_t *Bp = Bp_all + (size_t)mod_idx * szB;
        int32_t *Cm = C_crt + (size_t)mod_idx * szC;

        /* Pack Ap into 2x8 SMMLA tiles grouped by 8-row strips (4 vectors per k-block of 8) */
        for (int ib = 0; ib < Mp; ib += 8) {
            int8_t *dst = Ap + (size_t)ib * Kp;
            const int64_t *r0 = QA + (size_t)(ib + 0) * Kp;
            const int64_t *r1 = QA + (size_t)(ib + 1) * Kp;
            const int64_t *r2 = QA + (size_t)(ib + 2) * Kp;
            const int64_t *r3 = QA + (size_t)(ib + 3) * Kp;
            const int64_t *r4 = QA + (size_t)(ib + 4) * Kp;
            const int64_t *r5 = QA + (size_t)(ib + 5) * Kp;
            const int64_t *r6 = QA + (size_t)(ib + 6) * Kp;
            const int64_t *r7 = QA + (size_t)(ib + 7) * Kp;
            for (int k = 0; k < Kp; k += 8) {
                for (int kk = 0; kk < 8; ++kk) {
                    dst[0  + kk] = centered_mod_i64_barrett(r0[k + kk], m, mag64);
                    dst[8  + kk] = centered_mod_i64_barrett(r1[k + kk], m, mag64);
                    dst[16 + kk] = centered_mod_i64_barrett(r2[k + kk], m, mag64);
                    dst[24 + kk] = centered_mod_i64_barrett(r3[k + kk], m, mag64);
                    dst[32 + kk] = centered_mod_i64_barrett(r4[k + kk], m, mag64);
                    dst[40 + kk] = centered_mod_i64_barrett(r5[k + kk], m, mag64);
                    dst[48 + kk] = centered_mod_i64_barrett(r6[k + kk], m, mag64);
                    dst[56 + kk] = centered_mod_i64_barrett(r7[k + kk], m, mag64);
                }
                dst += 64;
            }
        }

        /* Pack Bp into 8x2 SMMLA tiles grouped by 8-col strips */
        for (int jb = 0; jb < Np; jb += 8) {
            int8_t *dst = Bp + (size_t)jb * Kp;
            const int64_t *c0 = QB + (size_t)(jb + 0) * Kp;
            const int64_t *c1 = QB + (size_t)(jb + 1) * Kp;
            const int64_t *c2 = QB + (size_t)(jb + 2) * Kp;
            const int64_t *c3 = QB + (size_t)(jb + 3) * Kp;
            const int64_t *c4 = QB + (size_t)(jb + 4) * Kp;
            const int64_t *c5 = QB + (size_t)(jb + 5) * Kp;
            const int64_t *c6 = QB + (size_t)(jb + 6) * Kp;
            const int64_t *c7 = QB + (size_t)(jb + 7) * Kp;
            for (int k = 0; k < Kp; k += 8) {
                for (int kk = 0; kk < 8; ++kk) {
                    dst[0  + kk] = centered_mod_i64_barrett(c0[k + kk], m, mag64);
                    dst[8  + kk] = centered_mod_i64_barrett(c1[k + kk], m, mag64);
                    dst[16 + kk] = centered_mod_i64_barrett(c2[k + kk], m, mag64);
                    dst[24 + kk] = centered_mod_i64_barrett(c3[k + kk], m, mag64);
                    dst[32 + kk] = centered_mod_i64_barrett(c4[k + kk], m, mag64);
                    dst[40 + kk] = centered_mod_i64_barrett(c5[k + kk], m, mag64);
                    dst[48 + kk] = centered_mod_i64_barrett(c6[k + kk], m, mag64);
                    dst[56 + kk] = centered_mod_i64_barrett(c7[k + kk], m, mag64);
                }
                dst += 64;
            }
        }

        /* 8x8 SMMLA (vmmlaq_s32) microkernel: 16 int32x4_t accumulators (1024 MACs / k+=8 step) */
        for (int jb = 0; jb < Np; jb += 8) {
            const int8_t *bp_base = Bp + (size_t)jb * Kp;
            for (int ib = 0; ib < Mp; ib += 8) {
                const int8_t *ap = Ap + (size_t)ib * Kp;
                const int8_t *bp = bp_base;

                int32x4_t c00 = vdupq_n_s32(0), c01 = vdupq_n_s32(0), c02 = vdupq_n_s32(0), c03 = vdupq_n_s32(0);
                int32x4_t c10 = vdupq_n_s32(0), c11 = vdupq_n_s32(0), c12 = vdupq_n_s32(0), c13 = vdupq_n_s32(0);
                int32x4_t c20 = vdupq_n_s32(0), c21 = vdupq_n_s32(0), c22 = vdupq_n_s32(0), c23 = vdupq_n_s32(0);
                int32x4_t c30 = vdupq_n_s32(0), c31 = vdupq_n_s32(0), c32 = vdupq_n_s32(0), c33 = vdupq_n_s32(0);

                for (int k = 0; k < Kp; k += 8) {
                    if ((k & 31) == 0 && k + 32 < Kp) {
                        __builtin_prefetch(ap + 256, 0, 1);
                        __builtin_prefetch(bp + 256, 0, 1);
                    }
                    int8x16_t a0 = vld1q_s8(ap + 0);
                    int8x16_t a1 = vld1q_s8(ap + 16);
                    int8x16_t a2 = vld1q_s8(ap + 32);
                    int8x16_t a3 = vld1q_s8(ap + 48);

                    int8x16_t b0 = vld1q_s8(bp + 0);
                    int8x16_t b1 = vld1q_s8(bp + 16);
                    int8x16_t b2 = vld1q_s8(bp + 32);
                    int8x16_t b3 = vld1q_s8(bp + 48);

                    c00 = vmmlaq_s32(c00, a0, b0); c01 = vmmlaq_s32(c01, a0, b1);
                    c02 = vmmlaq_s32(c02, a0, b2); c03 = vmmlaq_s32(c03, a0, b3);

                    c10 = vmmlaq_s32(c10, a1, b0); c11 = vmmlaq_s32(c11, a1, b1);
                    c12 = vmmlaq_s32(c12, a1, b2); c13 = vmmlaq_s32(c13, a1, b3);

                    c20 = vmmlaq_s32(c20, a2, b0); c21 = vmmlaq_s32(c21, a2, b1);
                    c22 = vmmlaq_s32(c22, a2, b2); c23 = vmmlaq_s32(c23, a2, b3);

                    c30 = vmmlaq_s32(c30, a3, b0); c31 = vmmlaq_s32(c31, a3, b1);
                    c32 = vmmlaq_s32(c32, a3, b2); c33 = vmmlaq_s32(c33, a3, b3);

                    ap += 64;
                    bp += 64;
                }

                /* Store 8x8 tile in row-major inside Mp*Np slice: row i_sub, col j_sub */
                int32x4_t grid[4][4] = {
                    {c00, c01, c02, c03},
                    {c10, c11, c12, c13},
                    {c20, c21, c22, c23},
                    {c30, c31, c32, c33}
                };
                for (int r2 = 0; r2 < 4; ++r2) {
                    int32_t *out0 = Cm + (size_t)(jb + 0) * Mp + (ib + 2 * r2);
                    for (int c2 = 0; c2 < 4; ++c2) {
                        int32_t tmp[4];
                        vst1q_s32(tmp, grid[r2][c2]);
                        int32_t *col0 = out0 + (size_t)(2 * c2) * Mp;
                        int32_t *col1 = col0 + Mp;
                        col0[0] = tmp[0]; col1[0] = tmp[1];
                        col0[1] = tmp[2]; col1[1] = tmp[3];
                    }
                }
            }
        }
    }

    /* Exact unsigned __int128 CRT reconstruction back to IEEE-754 FP64 */
    unsigned __int128 P = g_crt16.P;
    unsigned __int128 half_P = g_crt16.half_P;
    #pragma omp parallel for schedule(static) if(M * N >= 4096)
    for (int j = 0; j < N; ++j) {
        int sb = shiftB[j];
        for (int i = 0; i < M; ++i) {
            size_t idx = (size_t)j * Mp + i;
            unsigned __int128 acc = 0;
            for (int mod_idx = 0; mod_idx < N_MOD16; ++mod_idx) {
                int m = MODULI_16[mod_idx];
                int32_t raw = C_crt[(size_t)mod_idx * szC + idx];
                uint64_t t = fast_mod_pos_i32(raw, m, g_crt16.magic64[mod_idx]);
                uint64_t prod = t * (uint64_t)g_crt16.inv_k[mod_idx];
                uint64_t u;
                if (m == 256) {
                    u = prod & 255ULL;
                } else {
                    uint64_t q32 = (prod * (uint64_t)g_crt16.magic32[mod_idx]) >> 32;
                    u = prod - q32 * (uint64_t)m;
                }
                acc += (unsigned __int128)u * g_crt16.M_k[mod_idx];
                if (acc >= P) acc -= P;
            }
            __int128 centered = (acc > half_P) ? -(__int128)(P - acc) : (__int128)acc;
            C[i + (size_t)j * M] = ldexp(__int128_to_double(centered), -(shiftA[i] + sb));
        }
    }

    free(C_crt);
    free(Bp_all);
    free(Ap_all);
    free(QB);
    free(QA);
    free(shiftB);
    free(shiftA);
}
