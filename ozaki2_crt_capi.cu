#include "ozaki2_crt_engine.cuh"
#include <pthread.h>

static pthread_mutex_t g_handle_mu = PTHREAD_MUTEX_INITIALIZER;
static cublasHandle_t g_ozaki2_handle = nullptr;

extern "C" __attribute__((visibility("default"))) int ozaki2_crt_dgemm_device(
    cudaStream_t stream,
    int num_moduli,
    int M, int N, int K,
    double alpha,
    const double *A, int lda,
    const double *B, int ldb,
    double beta,
    double *C, int ldc)
{
    pthread_mutex_lock(&g_handle_mu);
    if (!g_ozaki2_handle) {
        cublasStatus_t cst = cublasCreate(&g_ozaki2_handle);
        if (cst != CUBLAS_STATUS_SUCCESS) {
            pthread_mutex_unlock(&g_handle_mu);
            return static_cast<int>(cst);
        }
    }
    cublasStatus_t sst = cublasSetStream(g_ozaki2_handle, stream);
    if (sst != CUBLAS_STATUS_SUCCESS) {
        pthread_mutex_unlock(&g_handle_mu);
        return static_cast<int>(sst);
    }
    cublasStatus_t status = ozaki2::run_dgemm_strided_batched(
        g_ozaki2_handle, cublasGemmStridedBatchedEx,
        num_moduli, CUBLAS_OP_N, CUBLAS_OP_N,
        M, N, K,
        alpha,
        A, lda, 0,
        B, ldb, 0,
        beta,
        C, ldc, 0,
        1);
    pthread_mutex_unlock(&g_handle_mu);
    return static_cast<int>(status);
}
