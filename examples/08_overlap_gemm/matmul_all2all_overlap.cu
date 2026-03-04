/*************************************************************************
 * Test: cuBLAS GEMM + NCCL AlltoAll running concurrently on two streams.
 *
 * What this case does:
 * - Sweep several GEMM shapes (from 4k/8k/16k cubes to tall/skinny Mx256x256)
 * - For each (M,N,K), size an AlltoAll so that, on a model GPU of 800 TFLOPS
 *   and 400 GB/s link bandwidth, the estimated GEMM time ~= AlltoAll time
 *   (i.e. communication volume is explicitly matched to the compute workload)
 * - Launch GEMM on one stream and AlltoAll on another with symmetric buffers,
 *   then measure how much their runtimes overlap
 *
 * What is computed and reported:
 * - Per-shape GEMM FLOPs and achieved TFLOPS
 * - Per-shape AlltoAll bytes per rank and achieved GB/s (send-only, nccl-tests style)
 * - Combined time when compute and communication run in parallel
 *
 * Meaning:
 * - Provides a microbenchmark for compute/comm overlap under realistic GEMM
 *   and AlltoAll volumes
 * - Lets us see, for both memory-bound and compute-bound GEMM shapes, how
 *   much of the AlltoAll latency can be hidden behind GEMM.
 *
 * NCCL AlltoAll uses symmetric memory (ncclMemAlloc + ncclCommWindowRegister),
 * allocated and registered once before the test loop.
 ************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <sys/time.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include "nccl.h"

__global__ void fill_bf16_kernel(__nv_bfloat16* p, __nv_bfloat16 v, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x)
    p[i] = v;
}

#define CUDACHECK(cmd) do { \
  cudaError_t e = (cmd); \
  if (e != cudaSuccess) { \
    printf("CUDA error %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
    exit(EXIT_FAILURE); \
  } \
} while (0)

#define CUBLASLTCHECK(cmd) do { \
  cublasStatus_t _st = (cmd); \
  if (_st != CUBLAS_STATUS_SUCCESS) { \
    printf("cuBLASLt error %s:%d\n", __FILE__, __LINE__); \
    exit(EXIT_FAILURE); \
  } \
} while (0)

#define NCCLCHECK(cmd) do { \
  ncclResult_t r = (cmd); \
  if (r != ncclSuccess) { \
    printf("NCCL error %s:%d %s\n", __FILE__, __LINE__, ncclGetErrorString(r)); \
    exit(EXIT_FAILURE); \
  } \
} while (0)

static double gettime_ms(void) {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return tv.tv_sec * 1000.0 + tv.tv_usec / 1000.0;
}

typedef struct {
  int rank;
  int nRanks;
  int gpu;
  ncclComm_t comm;
  pthread_barrier_t* barrier_start;
  pthread_barrier_t* barrier_end;
  int M, N, K;
  size_t alltoall_count;
  int iter_num;
} thread_args_t;

#define WARMUP_ITERS   2
#define GEMM_MAX_ALGO  32
#define GEMM_TFLOPS_TARGET 800.0
#define COMM_GBPS_TARGET  400.0

/* Size AlltoAll so comm_time = gemm_time at target TFLOPS/GB/s.
 * gemm_flops = 2*M*N*K; gemm_time_s = gemm_flops/(TFLOPS*1e12).
 * Per-rank total bytes (send+recv) = 2*bytes_per_rank, so bytes_per_rank = (gemm_time_s * bandwidth) / 2. */
static size_t alltoall_count_for_shape(int M, int N, int K, int nRanks) {
  double gemm_flops = 2.0 * (double)M * (double)N * (double)K;
  double gemm_time_s = gemm_flops / (GEMM_TFLOPS_TARGET * 1e12);
  double bytes_per_rank = gemm_time_s * (COMM_GBPS_TARGET * 1e9) * 0.5;
  size_t count = (size_t)(bytes_per_rank / ((size_t)nRanks * sizeof(__nv_bfloat16)));
  return count > 0 ? count : 1;
}

static void* run_thread(void* arg) {
  thread_args_t* t = (thread_args_t*)arg;
  int rank = t->rank;
  int nRanks = t->nRanks;
  int gpu = t->gpu;
  ncclComm_t comm = t->comm;
  int iter_num = t->iter_num;

  CUDACHECK(cudaSetDevice(gpu));

  cudaStream_t stream_gemm, stream_nccl;
  CUDACHECK(cudaStreamCreate(&stream_gemm));
  CUDACHECK(cudaStreamCreate(&stream_nccl));

  cublasLtHandle_t lt_handle;
  CUBLASLTCHECK(cublasLtCreate(&lt_handle));

  const int max_M = 16384, max_K = 16384, max_N = 16384;
  /* Sweep a set of GEMM shapes:
   * - First three are 4k/8k/16k cubes (increasing arithmetic intensity; larger ones are compute-bound)
   * - Last three are tall/skinny shapes with large M and N=K=256 (low arithmetic intensity, memory/bandwidth-bound)
   *
   * For each (M,N,K):
   *   1) Use alltoall_count_for_shape() to pick AlltoAll count so comm_time ~= gemm_time
   *      under the target 800 TFLOPS / 400 GB/s model
   *   2) Launch GEMM and AlltoAll concurrently on two streams and measure their individual
   *      and combined times
   *
   * This lets us observe, within a single program, how different GEMM regimes
   * (from memory-bound to compute-bound) overlap with a matching-volume AlltoAll. */
  static const int test_M[] = { 4096,  8192, 16384, 16384, 32768, 65536 };
  static const int test_N[] = { 4096,  8192, 16384,   256,   256,   256 };
  static const int test_K[] = { 4096,  8192, 16384,   256,   256,   256 };
  static const int n_tests = (int)(sizeof(test_M) / sizeof(test_M[0]));

  cublasLtMatmulDesc_t matmul_desc = NULL;
  cublasOperation_t op_n = CUBLAS_OP_N;
  /* F32 compute/scale, BF16 matrix layout */
  CUBLASLTCHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  CUBLASLTCHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
  CUBLASLTCHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
  cublasLtMatmulPreference_t preference = NULL;
  CUBLASLTCHECK(cublasLtMatmulPreferenceCreate(&preference));
  size_t workspace_size = 0;
  CUBLASLTCHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));

  __nv_bfloat16 *d_A, *d_B, *d_C;
  CUDACHECK(cudaMalloc(&d_A, (size_t)max_M * max_K * sizeof(__nv_bfloat16)));
  CUDACHECK(cudaMalloc(&d_B, (size_t)max_K * max_N * sizeof(__nv_bfloat16)));
  CUDACHECK(cudaMalloc(&d_C, (size_t)max_M * max_N * sizeof(__nv_bfloat16)));
  fill_bf16_kernel<<<256, 256>>>(d_A, __float2bfloat16(1.0f), (size_t)max_M * max_K);
  fill_bf16_kernel<<<256, 256>>>(d_B, __float2bfloat16(1.0f), (size_t)max_K * max_N);
  fill_bf16_kernel<<<256, 256>>>(d_C, __float2bfloat16(0.0f), (size_t)max_M * max_N);

  float alpha = 1.0f, beta = 0.0f;

  size_t max_count = alltoall_count_for_shape(16384, 16384, 16384, nRanks);
  size_t max_total_elts = max_count * (size_t)nRanks;
  size_t sym_buf_bytes = max_total_elts * sizeof(__nv_bfloat16);
  __nv_bfloat16 *d_sendbuf, *d_recvbuf;
  NCCLCHECK(ncclMemAlloc((void**)&d_sendbuf, sym_buf_bytes));
  NCCLCHECK(ncclMemAlloc((void**)&d_recvbuf, sym_buf_bytes));
  ncclWindow_t sendWin, recvWin;
  NCCLCHECK(ncclCommWindowRegister(comm, d_sendbuf, sym_buf_bytes, &sendWin, NCCL_WIN_COLL_SYMMETRIC));
  NCCLCHECK(ncclCommWindowRegister(comm, d_recvbuf, sym_buf_bytes, &recvWin, NCCL_WIN_COLL_SYMMETRIC));

  cudaEvent_t e_gemm_start, e_gemm_end, e_nccl_start, e_nccl_end;
  CUDACHECK(cudaEventCreate(&e_gemm_start));
  CUDACHECK(cudaEventCreate(&e_gemm_end));
  CUDACHECK(cudaEventCreate(&e_nccl_start));
  CUDACHECK(cudaEventCreate(&e_nccl_end));

  for (int ti = 0; ti < n_tests; ti++) {
    int M = test_M[ti], N = test_N[ti], K = test_K[ti];
    size_t count = alltoall_count_for_shape(M, N, K, nRanks);
    size_t total_elts = count * (size_t)nRanks;
    fill_bf16_kernel<<<256, 256>>>(d_sendbuf, __float2bfloat16((float)(rank & 0xff)), total_elts);
    fill_bf16_kernel<<<256, 256>>>(d_recvbuf, __float2bfloat16(0.0f), total_elts);

    cublasLtMatrixLayout_t layout_a = NULL, layout_b = NULL, layout_c = NULL;
    CUBLASLTCHECK(cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_16BF, M, K, M));
    CUBLASLTCHECK(cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_16BF, K, N, K));
    CUBLASLTCHECK(cublasLtMatrixLayoutCreate(&layout_c, CUDA_R_16BF, M, N, M));
    cublasLtMatmulHeuristicResult_t heuristicResults[GEMM_MAX_ALGO];
    int returned_results = 0;
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt_handle, matmul_desc, layout_a, layout_b, layout_c, layout_c, preference, GEMM_MAX_ALGO, heuristicResults, &returned_results);
    if (st != CUBLAS_STATUS_SUCCESS || returned_results == 0) {
      CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_c));
      CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_b));
      CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_a));
      continue;
    }
    cublasLtMatmulHeuristicResult_t heuristic_result = heuristicResults[0];

    double gemm_flops = 2.0 * (double)M * (double)N * (double)K;
    size_t alltoall_bytes = 2ULL * (count * (size_t)nRanks * sizeof(__nv_bfloat16));
    double alltoall_gb = (double)alltoall_bytes / (1024.0 * 1024.0 * 1024.0);

    if (rank == 0) {
      printf("GEMM selected: M=%d N=%d K=%d (test %d/%d), AlltoAll %.2f GB/rank (comm_time=gemm_time @ %.0f TFLOPS, %.0f GB/s) [symmetric]\n",
             M, N, K, ti + 1, n_tests, alltoall_gb, GEMM_TFLOPS_TARGET, COMM_GBPS_TARGET);
      printf("\n");
    }

    for (int iter = 0; iter < WARMUP_ITERS; iter++) {
      pthread_barrier_wait(t->barrier_start);
      CUBLASLTCHECK(cublasLtMatmul(lt_handle, matmul_desc, &alpha, d_A, layout_a, d_B, layout_b, &beta, d_C, layout_c, d_C, layout_c, &heuristic_result.algo, NULL, 0, stream_gemm));
      NCCLCHECK(ncclAlltoAll(d_sendbuf, d_recvbuf, count, ncclBfloat16, comm, stream_nccl));
      CUDACHECK(cudaStreamSynchronize(stream_gemm));
      CUDACHECK(cudaStreamSynchronize(stream_nccl));
      pthread_barrier_wait(t->barrier_end);
    }

    /* NCCL only: single AlltoAll, timed */
    pthread_barrier_wait(t->barrier_start);
    CUDACHECK(cudaEventRecord(e_nccl_start, stream_nccl));
    NCCLCHECK(ncclAlltoAll(d_sendbuf, d_recvbuf, count, ncclBfloat16, comm, stream_nccl));
    CUDACHECK(cudaEventRecord(e_nccl_end, stream_nccl));
    CUDACHECK(cudaEventSynchronize(e_nccl_end));
    float nccl_only_ms = 0.0f;
    CUDACHECK(cudaEventElapsedTime(&nccl_only_ms, e_nccl_start, e_nccl_end));
    pthread_barrier_wait(t->barrier_end);
    double gbs_nccl_only = (nccl_only_ms > 0) ? (alltoall_gb / (nccl_only_ms * 1e-3)) / 2.0 : 0.0;
    if (rank == 0) {
      printf("NCCL only (1 iter): %.3f ms, %.2f GB/s (send only)\n\n", (double)nccl_only_ms, gbs_nccl_only);
    }

    /* Phase 2: single run for separate compute/comm timing (CUDA event) */
    pthread_barrier_wait(t->barrier_start);
    CUDACHECK(cudaEventRecord(e_gemm_start, stream_gemm));
    CUBLASLTCHECK(cublasLtMatmul(lt_handle, matmul_desc, &alpha, d_A, layout_a, d_B, layout_b, &beta, d_C, layout_c, d_C, layout_c, &heuristic_result.algo, NULL, 0, stream_gemm));
    CUDACHECK(cudaEventRecord(e_gemm_end, stream_gemm));
    CUDACHECK(cudaEventRecord(e_nccl_start, stream_nccl));
    NCCLCHECK(ncclAlltoAll(d_sendbuf, d_recvbuf, count, ncclBfloat16, comm, stream_nccl));
    CUDACHECK(cudaEventRecord(e_nccl_end, stream_nccl));
    CUDACHECK(cudaEventSynchronize(e_gemm_end));
    CUDACHECK(cudaEventSynchronize(e_nccl_end));
    float gemm_ms = 0.0f, nccl_ms = 0.0f;
    CUDACHECK(cudaEventElapsedTime(&gemm_ms, e_gemm_start, e_gemm_end));
    CUDACHECK(cudaEventElapsedTime(&nccl_ms, e_nccl_start, e_nccl_end));
    pthread_barrier_wait(t->barrier_end);
    double avg_gemm_sep = (double)gemm_ms;
    double avg_nccl_sep = (double)nccl_ms;
    double tflops_sep = (avg_gemm_sep > 0) ? (gemm_flops / (avg_gemm_sep * 1e9)) : 0.0;
    double gbs_sep = (avg_nccl_sep > 0) ? (alltoall_gb / (avg_nccl_sep * 1e-3)) / 2.0 : 0.0;
    double total_sep = (avg_gemm_sep > avg_nccl_sep) ? avg_gemm_sep : avg_nccl_sep;
    if (rank == 0) {
      printf("Phase 2 M=%d N=%d K=%d (1 iter, concurrent, CUDA event): compute %.3f ms (%.2f TFLOPS), comm %.3f ms (%.2f GB/s), total %.3f ms\n",
             M, N, K, avg_gemm_sep, tflops_sep, avg_nccl_sep, gbs_sep, total_sep);
      printf("\n");
    }

    double t0 = gettime_ms();
    CUDACHECK(cudaEventRecord(e_gemm_start, stream_gemm));
    CUDACHECK(cudaEventRecord(e_nccl_start, stream_nccl));
    for (int iter = 0; iter < iter_num; iter++) {
      CUBLASLTCHECK(cublasLtMatmul(lt_handle, matmul_desc, &alpha, d_A, layout_a, d_B, layout_b, &beta, d_C, layout_c, d_C, layout_c, &heuristic_result.algo, NULL, 0, stream_gemm));
      NCCLCHECK(ncclAlltoAll(d_sendbuf, d_recvbuf, count, ncclBfloat16, comm, stream_nccl));
      if (iter == iter_num - 1) {
        CUDACHECK(cudaEventRecord(e_gemm_end, stream_gemm));
        CUDACHECK(cudaEventRecord(e_nccl_end, stream_nccl));
      }
    }
    CUDACHECK(cudaEventSynchronize(e_gemm_end));
    CUDACHECK(cudaEventSynchronize(e_nccl_end));
    double t1 = gettime_ms();

    float total_gemm_ms = 0.0f, total_nccl_ms = 0.0f;
    CUDACHECK(cudaEventElapsedTime(&total_gemm_ms, e_gemm_start, e_gemm_end));
    CUDACHECK(cudaEventElapsedTime(&total_nccl_ms, e_nccl_start, e_nccl_end));
    double avg_combined = (t1 - t0) / (double)iter_num;
    double avg_gemm = (double)total_gemm_ms / (double)iter_num;
    double avg_nccl = (double)total_nccl_ms / (double)iter_num;
    double gemm_tflops = (avg_gemm > 0) ? (gemm_flops / (avg_gemm * 1e9)) : 0.0;
    double nccl_gbs = (avg_nccl > 0) ? (alltoall_gb / (avg_nccl * 1e-3)) / 2.0 : 0.0;

    if (rank == 0) {
      printf("M=%d N=%d K=%d Combined (%d iters, concurrent): combined avg %.3f ms/iter (both complete), compute avg %.3f ms/iter (%.2f TFLOPS), comm avg %.3f ms/iter (%.2f GB/s)\n",
             M, N, K, iter_num, avg_combined, avg_gemm, gemm_tflops, avg_nccl, nccl_gbs);
      printf("\n----------------------------------------\n\n");
    }

    CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_c));
    CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_b));
    CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_a));
  }

  CUBLASLTCHECK(cublasLtMatmulPreferenceDestroy(preference));
  CUDACHECK(cudaEventDestroy(e_gemm_start));
  CUDACHECK(cudaEventDestroy(e_gemm_end));
  CUDACHECK(cudaEventDestroy(e_nccl_start));
  CUDACHECK(cudaEventDestroy(e_nccl_end));
  CUDACHECK(cudaFree(d_A));
  CUDACHECK(cudaFree(d_B));
  CUDACHECK(cudaFree(d_C));
  NCCLCHECK(ncclCommWindowDeregister(comm, sendWin));
  NCCLCHECK(ncclCommWindowDeregister(comm, recvWin));
  NCCLCHECK(ncclMemFree(d_sendbuf));
  NCCLCHECK(ncclMemFree(d_recvbuf));
  CUBLASLTCHECK(cublasLtMatmulDescDestroy(matmul_desc));
  CUBLASLTCHECK(cublasLtDestroy(lt_handle));
  CUDACHECK(cudaStreamDestroy(stream_gemm));
  CUDACHECK(cudaStreamDestroy(stream_nccl));

  return NULL;
}

int main(int argc, char* argv[]) {
  int nRanks = 0;
  int iter_num = 10;
  int* devList = NULL;

  if (argc >= 2) {
    nRanks = atoi(argv[1]);
    if (nRanks <= 0) nRanks = 0;
  }
  if (argc >= 3) {
    iter_num = atoi(argv[2]);
    if (iter_num <= 0) iter_num = 10;
  }
  if (nRanks == 0) {
    CUDACHECK(cudaGetDeviceCount(&nRanks));
  }
  if (nRanks < 2) {
    printf("Usage: %s [nRanks] [iter_num]\n  iter_num = combined phase repeat count (default 10)\n", argv[0]);
    return 1;
  }

  devList = (int*)malloc((size_t)nRanks * sizeof(int));
  for (int i = 0; i < nRanks; i++)
    devList[i] = i;

  ncclComm_t* comms = (ncclComm_t*)malloc((size_t)nRanks * sizeof(ncclComm_t));
  NCCLCHECK(ncclCommInitAll(comms, nRanks, devList));

  pthread_barrier_t barrier_start, barrier_end;
  pthread_barrier_init(&barrier_start, NULL, (unsigned)nRanks);
  pthread_barrier_init(&barrier_end, NULL, (unsigned)nRanks);

  pthread_t* threads = (pthread_t*)malloc((size_t)nRanks * sizeof(pthread_t));
  thread_args_t* args = (thread_args_t*)malloc((size_t)nRanks * sizeof(thread_args_t));

  for (int i = 0; i < nRanks; i++) {
    args[i].rank = i;
    args[i].nRanks = nRanks;
    args[i].gpu = devList[i];
    args[i].comm = comms[i];
    args[i].barrier_start = &barrier_start;
    args[i].barrier_end = &barrier_end;
    args[i].M = 0;
    args[i].N = 0;
    args[i].K = 0;
    args[i].alltoall_count = 0;
    args[i].iter_num = iter_num;
    pthread_create(&threads[i], NULL, run_thread, &args[i]);
  }

  for (int i = 0; i < nRanks; i++)
    pthread_join(threads[i], NULL);

  pthread_barrier_destroy(&barrier_start);
  pthread_barrier_destroy(&barrier_end);

  fflush(stdout);
  for (int i = 0; i < nRanks; i++) {
    CUDACHECK(cudaSetDevice(devList[i]));
    CUDACHECK(cudaDeviceSynchronize());
    ncclCommDestroy(comms[i]);
  }
  free(args);
  free(threads);
  free(comms);
  free(devList);

  printf("Done.\n");
  return 0;
}

