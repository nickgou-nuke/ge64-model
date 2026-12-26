// Benchmark native cuBLAS FP64, cuBLAS FP64 emulation (Ozaki in CUDA 13.0),
// and cublasLt low-precision GEMMs (FP8 E4M3, INT8, and FP4 E2M1 if supported)
// on NVIDIA GB10 (Blackwell sm_121) for direct comparison with Mazumder et al. (arXiv:2609.37693).
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_fp8.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <vector>
#include <algorithm>

#define CHECK_CUDA(x) do { cudaError_t err = (x); if (err != cudaSuccess) { \
    fprintf(stderr, "CUDA err %d (%s) at line %d\n", err, cudaGetErrorString(err), __LINE__); exit(1); } } while(0)

static double time_dgemm(cublasHandle_t h, int n, const double* dA, const double* dB, double* dC, int iters) {
    double alpha = 1.0, beta = 0.0;
    // warmup
    cublasStatus_t st = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
    if (st != CUBLAS_STATUS_SUCCESS) return -1.0;
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(t0));
        st = cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, dA, n, dB, n, &beta, dC, n);
        CHECK_CUDA(cudaEventRecord(t1));
        CHECK_CUDA(cudaEventSynchronize(t1));
        if (st != CUBLAS_STATUS_SUCCESS) return -1.0;
        CHECK_CUDA(cudaEventElapsedTime(&times[i], t0, t1));
    }
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    std::sort(times.begin(), times.end());
    return times[iters / 2] * 1e-3;
}

static double time_lt_gemm(cublasLtHandle_t lt, int n, cudaDataType_t abType, cudaDataType_t cType,
                           cublasComputeType_t compType, cudaDataType_t scaleType,
                           const void* dA, const void* dB, void* dC, void* ws, size_t wsSize, int iters) {
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, compType, scaleType) != CUBLAS_STATUS_SUCCESS) return -1.0;
    cublasOperation_t opN = CUBLAS_OP_N, opT = CUBLAS_OP_T;
    // Tensor cores often require TN layout for INT8/FP8
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

    cublasLtMatrixLayoutCreate(&aDesc, abType, n, n, n);
    cublasLtMatrixLayoutCreate(&bDesc, abType, n, n, n);
    cublasLtMatrixLayoutCreate(&cDesc, cType, n, n, n);
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize));

    cublasLtMatmulHeuristicResult_t heur;
    int retAlgo = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &retAlgo);
    if (st != CUBLAS_STATUS_SUCCESS || retAlgo == 0) {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(aDesc); cublasLtMatrixLayoutDestroy(bDesc); cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatmulDescDestroy(opDesc);
        return -1.0;
    }

    float alpha_f = 1.0f, beta_f = 0.0f;
    int32_t alpha_i = 1, beta_i = 0;
    const void* pa = (scaleType == CUDA_R_32I) ? (const void*)&alpha_i : (const void*)&alpha_f;
    const void* pb = (scaleType == CUDA_R_32I) ? (const void*)&beta_i  : (const void*)&beta_f;

    st = cublasLtMatmul(lt, opDesc, pa, dA, aDesc, dB, bDesc, pb, dC, cDesc, dC, cDesc, &heur.algo, ws, wsSize, 0);
    if (st != CUBLAS_STATUS_SUCCESS) return -1.0;
    CHECK_CUDA(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CHECK_CUDA(cudaEventCreate(&t0));
    CHECK_CUDA(cudaEventCreate(&t1));
    std::vector<float> times(iters);
    for (int i = 0; i < iters; ++i) {
        CHECK_CUDA(cudaEventRecord(t0));
        st = cublasLtMatmul(lt, opDesc, pa, dA, aDesc, dB, bDesc, pb, dC, cDesc, dC, cDesc, &heur.algo, ws, wsSize, 0);
        CHECK_CUDA(cudaEventRecord(t1));
        CHECK_CUDA(cudaEventSynchronize(t1));
        times[i] = 0;
        CHECK_CUDA(cudaEventElapsedTime(&times[i], t0, t1));
    }
    CHECK_CUDA(cudaEventDestroy(t0));
    CHECK_CUDA(cudaEventDestroy(t1));
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(aDesc); cublasLtMatrixLayoutDestroy(bDesc); cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatmulDescDestroy(opDesc);
    std::sort(times.begin(), times.end());
    return times[iters / 2] * 1e-3;
}

int main() {
    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    cublasHandle_t h;
    cublasLtHandle_t lt;
    cublasCreate(&h);
    cublasLtCreate(&lt);

    size_t wsSize = 32 * 1024 * 1024;
    void* ws = nullptr;
    CHECK_CUDA(cudaMalloc(&ws, wsSize));

    int sizes[] = {1024, 2048, 4096};
    for (int n : sizes) {
        size_t bytes64 = (size_t)n * n * sizeof(double);
        size_t bytes32 = (size_t)n * n * sizeof(float);
        size_t bytes8  = (size_t)n * n;
        double *dA64, *dB64, *dC64;
        void *dA8, *dB8, *dC32;
        CHECK_CUDA(cudaMalloc(&dA64, bytes64));
        CHECK_CUDA(cudaMalloc(&dB64, bytes64));
        CHECK_CUDA(cudaMalloc(&dC64, bytes64));
        CHECK_CUDA(cudaMemset(dA64, 0, bytes64));
        CHECK_CUDA(cudaMemset(dB64, 0, bytes64));
        CHECK_CUDA(cudaMalloc(&dA8, bytes8));
        CHECK_CUDA(cudaMalloc(&dB8, bytes8));
        CHECK_CUDA(cudaMalloc(&dC32, bytes32));
        CHECK_CUDA(cudaMemset(dA8, 0, bytes8));
        CHECK_CUDA(cudaMemset(dB8, 0, bytes8));

        double flops = 2.0 * n * n * n;
        int iters = (n >= 4096) ? 5 : 9;

        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_DEFAULT);
        double t_fp64 = time_dgemm(h, n, dA64, dB64, dC64, iters);

        cublasSetEmulationStrategy(h, CUBLAS_EMULATION_STRATEGY_EAGER);
        double t_emu = time_dgemm(h, n, dA64, dB64, dC64, iters);

        double t_int8 = time_lt_gemm(lt, n, CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I, dA8, dB8, dC32, ws, wsSize, iters);
        double t_fp8  = time_lt_gemm(lt, n, CUDA_R_8F_E4M3, CUDA_R_32F, CUBLAS_COMPUTE_32F, CUDA_R_32F, dA8, dB8, dC32, ws, wsSize, iters);

        printf("n=%4d | FP64: %7.3f ms (%6.2f TFLOPS) | cuBLAS-Emu: %7.3f ms (%6.2f TFLOPS) | 1xINT8: %7.4f ms (%6.2f TOPS, 16x=%6.2f ms) | 1xFP8: %7.4f ms (%6.2f TFLOPS, 30x=%6.2f ms)\n",
               n,
               t_fp64 * 1e3, flops / t_fp64 * 1e-12,
               t_emu  * 1e3, flops / t_emu  * 1e-12,
               t_int8 * 1e3, flops / t_int8 * 1e-12, t_int8 * 16 * 1e3,
               t_fp8  * 1e3, flops / t_fp8  * 1e-12, t_fp8  * 30 * 1e3);

        cudaFree(dA64); cudaFree(dB64); cudaFree(dC64);
        cudaFree(dA8); cudaFree(dB8); cudaFree(dC32);
    }

    cudaFree(ws);
    cublasLtDestroy(lt);
    cublasDestroy(h);
    return 0;
}
