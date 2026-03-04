/*************************************************************************
 * Test: memory-bound batched GEMM + NCCL AlltoAllv running concurrently,
 *       with self send/recv traffic removed from the collective.
 *
 * Motivation / relation to the AlltoAll case:
 * - Similar to matmul_membound_all2all_overlap.cu, we want a clean measurement
 *   of overlap between a long-running memory-bound GEMM and a matching-volume
 *   collective, without kernel-launch overhead dominating.
 * - In experiments, including local (self->self) traffic in AlltoAll introduced
 *   heavy contention on the local memory subsystem and distorted the overlap
 *   behavior. This variant switches to AlltoAllv and explicitly removes self
 *   send/recv to study the impact of that local-traffic removal.
 *
 * What this case does:
 * - Use the same memory-bound GEMM shape M=65536, N=K=128 as the AlltoAll test
 * - Run it as a 1000-batch GEMM so the total wall time is long enough that
 *   launch/driver overhead is negligible, while each individual matmul stays
 *   in the memory-bandwidth-limited regime
 * - Compute the total GEMM work (FLOPs) for the 1000-batch, map it to a target
 *   GEMM time using an 800 TFLOPS model GPU, then derive a matching collective
 *   communication time from a 400 GB/s bandwidth model, and finally back-solve
 *   how many bf16 elements each rank should send/recv
 * - As in the AlltoAll version, multiply the resulting per-GEMM volume by the
 *   batch size and an extra 10x empirical factor: in the memory-bound regime
 *   the achieved TFLOPS can be far below the 800 TFLOPS model, so the real GEMM
 *   time stretches; the 10x factor keeps the collective time in a similar range
 * - For AlltoAllv, construct sendcounts/recvcounts so that each rank sends
 *   count_total elements to every *other* rank, but zero to itself (no self
 *   send/recv), and compute effective bytes/rank only from this peer traffic
 *
 * Cases measured:
 *   (1) 1000-batch matmul only (batched memory-bound GEMM)
 *   (2) NCCL AlltoAllv only with matched (and 10x amplified) data volume,
 *       excluding self traffic
 *   (3) Both running concurrently on two streams (GEMM vs AlltoAllv)
 *
 * What is reported:
 * - GEMM: total FLOPs and achieved TFLOPS for the 1000-batch
 * - AlltoAllv: effective per-rank bytes (excluding self) and achieved GB/s
 *   (send-only, nccl-tests style)
 * - Combined: average wall time when both are run together, to show how much
 *   of the non-local communication can be hidden behind a realistic, long-
 *   running, memory-bound batched GEMM and to isolate the effect of removing
 *   self traffic from the collective.
 ************************************************************************/

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <sys/time.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include "nccl.h"

#define BATCH_SIZE 1000

__global__ void fill_bf16_kernel(__nv_bfloat16* p, __nv_bfloat16 v, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x)
    p[i] = v;
}

__global__ void fill_bf16_varied_kernel(__nv_bfloat16* p, size_t n) {
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)blockDim.x * gridDim.x) {
    unsigned u = (unsigned)(i * 31u + 7u);
    float v = (float)(u % 256u) / 255.0f;
    p[i] = __float2bfloat16(v);
  }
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
  int iter_num;
} thread_args_t;

#define GEMM_MAX_ALGO  32
#define GEMM_TFLOPS_TARGET 800.0
#define COMM_GBPS_TARGET  400.0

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

  const int M = 65536, N = 128, K = 128;

  CUDACHECK(cudaSetDevice(gpu));

  int least_prio = 0, greatest_prio = 0;
  CUDACHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
  cudaStream_t stream_gemm, stream_nccl;
  CUDACHECK(cudaStreamCreateWithPriority(&stream_gemm, cudaStreamNonBlocking, least_prio));
  CUDACHECK(cudaStreamCreateWithPriority(&stream_nccl, cudaStreamNonBlocking, greatest_prio));

  cublasLtHandle_t lt_handle;
  CUBLASLTCHECK(cublasLtCreate(&lt_handle));

  cublasLtMatmulDesc_t matmul_desc = NULL;
  cublasOperation_t op_n = CUBLAS_OP_N;
  CUBLASLTCHECK(cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  CUBLASLTCHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
  CUBLASLTCHECK(cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
  cublasLtMatmulPreference_t preference = NULL;
  CUBLASLTCHECK(cublasLtMatmulPreferenceCreate(&preference));
  size_t workspace_size = 0;
  CUBLASLTCHECK(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size)));

  cublasLtMatrixLayout_t layout_a = NULL, layout_b = NULL, layout_c = NULL;
  CUBLASLTCHECK(cublasLtMatrixLayoutCreate(&layout_a, CUDA_R_16BF, M, K, M));
  CUBLASLTCHECK(cublasLtMatrixLayoutCreate(&layout_b, CUDA_R_16BF, K, N, K));
  CUBLASLTCHECK(cublasLtMatrixLayoutCreate(&layout_c, CUDA_R_16BF, M, N, M));
  int32_t batch_count = BATCH_SIZE;
  int64_t stride_a = (int64_t)M * K, stride_b = (int64_t)K * N, stride_c = (int64_t)M * N;
  CUBLASLTCHECK(cublasLtMatrixLayoutSetAttribute(layout_a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
  CUBLASLTCHECK(cublasLtMatrixLayoutSetAttribute(layout_a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)));
  CUBLASLTCHECK(cublasLtMatrixLayoutSetAttribute(layout_b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
  CUBLASLTCHECK(cublasLtMatrixLayoutSetAttribute(layout_b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)));
  CUBLASLTCHECK(cublasLtMatrixLayoutSetAttribute(layout_c, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
  CUBLASLTCHECK(cublasLtMatrixLayoutSetAttribute(layout_c, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)));
  cublasLtMatmulHeuristicResult_t heuristicResults[GEMM_MAX_ALGO];
  int returned_results = 0;
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt_handle, matmul_desc, layout_a, layout_b, layout_c, layout_c, preference, GEMM_MAX_ALGO, heuristicResults, &returned_results);
  if (st != CUBLAS_STATUS_SUCCESS || returned_results == 0) {
    CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_c));
    CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_b));
    CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_a));
    CUBLASLTCHECK(cublasLtMatmulPreferenceDestroy(preference));
    CUBLASLTCHECK(cublasLtMatmulDescDestroy(matmul_desc));
    CUBLASLTCHECK(cublasLtDestroy(lt_handle));
    CUDACHECK(cudaStreamDestroy(stream_gemm));
    CUDACHECK(cudaStreamDestroy(stream_nccl));
    return NULL;
  }
  cublasLtMatmulHeuristicResult_t heuristic_result = heuristicResults[0];

  size_t count_per_mat = alltoall_count_for_shape(M, N, K, nRanks);
  /* Same scaling as the AlltoAll memory-bound case: first scale the per-GEMM
   * count to the 1000-batch workload, then apply a 10x empirical factor so
   * that, even if achieved TFLOPS in this memory-bound regime is far below
   * the 800 TFLOPS model, AlltoAllv time remains comparable to the stretched
   * GEMM time. */
  size_t count_total = count_per_mat * (size_t)BATCH_SIZE * 10;
  size_t total_elts = count_total * (size_t)nRanks;

  /* AlltoAllv: sendcounts[r], senddispls[r], recvcounts[r], recvdispls[r]; no self send/recv */
  size_t* sendcounts = (size_t*)malloc((size_t)nRanks * sizeof(size_t));
  size_t* senddispls = (size_t*)malloc((size_t)nRanks * sizeof(size_t));
  size_t* recvcounts = (size_t*)malloc((size_t)nRanks * sizeof(size_t));
  size_t* recvdispls = (size_t*)malloc((size_t)nRanks * sizeof(size_t));
  if (!sendcounts || !senddispls || !recvcounts || !recvdispls) {
    if (sendcounts) free(sendcounts);
    if (senddispls) free(senddispls);
    if (recvcounts) free(recvcounts);
    if (recvdispls) free(recvdispls);
    return NULL;
  }
  for (int r = 0; r < nRanks; r++) {
    sendcounts[r] = (r == rank) ? 0 : count_total;
    senddispls[r] = (size_t)r * count_total;
    recvcounts[r] = (r == rank) ? 0 : count_total;
    recvdispls[r] = (size_t)r * count_total;
  }

  __nv_bfloat16 *d_A, *d_B, *d_C;
  CUDACHECK(cudaMalloc(&d_A, (size_t)BATCH_SIZE * M * K * sizeof(__nv_bfloat16)));
  CUDACHECK(cudaMalloc(&d_B, (size_t)BATCH_SIZE * K * N * sizeof(__nv_bfloat16)));
  CUDACHECK(cudaMalloc(&d_C, (size_t)BATCH_SIZE * M * N * sizeof(__nv_bfloat16)));
  fill_bf16_varied_kernel<<<256, 256>>>(d_A, (size_t)BATCH_SIZE * M * K);
  fill_bf16_varied_kernel<<<256, 256>>>(d_B, (size_t)BATCH_SIZE * K * N);
  fill_bf16_kernel<<<256, 256>>>(d_C, __float2bfloat16(0.0f), (size_t)BATCH_SIZE * M * N);

  float alpha = 1.0f, beta = 0.0f;

  size_t sym_buf_bytes = total_elts * sizeof(__nv_bfloat16);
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

  float total_gemm_ms = 0.0f, total_nccl_ms = 0.0f;
  double gemm_flops_one = 2.0 * (double)M * (double)N * (double)K;
  double gemm_flops_total = gemm_flops_one * (double)BATCH_SIZE;
  /* Effective bytes per rank: send/recv count_total*(nRanks-1) each (no self); report GB/s from this */
  size_t alltoall_bytes_effective = 2ULL * count_total * (size_t)(nRanks - 1) * sizeof(__nv_bfloat16);
  double alltoall_gb = (double)alltoall_bytes_effective / (1024.0 * 1024.0 * 1024.0);

  size_t gemm_bytes_per_mat = (size_t)(M * K + K * N + M * N) * sizeof(__nv_bfloat16);
  double arithmetic_intensity = (double)gemm_flops_one / (double)gemm_bytes_per_mat;
  size_t gemm_bytes_reuse = ((size_t)(M * K + K * N) + (size_t)BATCH_SIZE * (size_t)M * (size_t)N) * sizeof(__nv_bfloat16);
  double arithmetic_intensity_reuse = (double)gemm_flops_total / (double)gemm_bytes_reuse;

  if (rank == 0) {
    printf("Config: M=%d N=%d K=%d, batch=%d, AlltoAllv count=%zu/rank (no self), %.2f GB/rank effective [symmetric]\n",
           M, N, K, BATCH_SIZE, (size_t)count_total, alltoall_gb);
    printf("  GEMM arithmetic intensity: %.1f FLOPs/byte (current); if A,B reused: %.1f FLOPs/byte\n",
           arithmetic_intensity, arithmetic_intensity_reuse);
    printf("\n");
  }

  pthread_barrier_wait(t->barrier_start);

  fill_bf16_kernel<<<256, 256>>>(d_sendbuf, __float2bfloat16((float)(rank & 0xff)), total_elts);
  CUDACHECK(cudaDeviceSynchronize());

  /* Case 1: matmul only */
  if (rank == 0) {
    printf("=== Case 1: matmul only ===\n");
    printf("  Data: M=%d N=%d K=%d, batch=%d, total_flops=%.2e\n",
           M, N, K, BATCH_SIZE, gemm_flops_total);
  }
  pthread_barrier_wait(t->barrier_start);
  CUBLASLTCHECK(cublasLtMatmul(lt_handle, matmul_desc, &alpha, d_A, layout_a, d_B, layout_b, &beta, d_C, layout_c, d_C, layout_c, &heuristic_result.algo, NULL, 0, stream_gemm));
  CUDACHECK(cudaStreamSynchronize(stream_gemm));
  pthread_barrier_wait(t->barrier_start);
  CUDACHECK(cudaEventRecord(e_gemm_start, stream_gemm));
  CUBLASLTCHECK(cublasLtMatmul(lt_handle, matmul_desc, &alpha, d_A, layout_a, d_B, layout_b, &beta, d_C, layout_c, d_C, layout_c, &heuristic_result.algo, NULL, 0, stream_gemm));
  CUDACHECK(cudaEventRecord(e_gemm_end, stream_gemm));
  CUDACHECK(cudaEventSynchronize(e_gemm_end));
  CUDACHECK(cudaEventElapsedTime(&total_gemm_ms, e_gemm_start, e_gemm_end));
  if (rank == 0) {
    double gemm_tflops = (total_gemm_ms > 0) ? (gemm_flops_total / (total_gemm_ms * 1e9)) : 0.0;
    printf("  Time: %.3f ms (GPU event, after warmup), %.2f TFLOPS\n\n", total_gemm_ms, gemm_tflops);
  }

  pthread_barrier_wait(t->barrier_start);

  /* Case 2: AlltoAllv only (no self send/recv) */
  if (rank == 0) {
    printf("=== Case 2: AlltoAllv only (no self) ===\n");
    printf("  Data: count=%zu per peer, %.2f GB/rank effective, %d ranks\n",
           (size_t)count_total, alltoall_gb, nRanks);
  }
  pthread_barrier_wait(t->barrier_start);
  NCCLCHECK(ncclAlltoAllv(d_sendbuf, sendcounts, senddispls, d_recvbuf, recvcounts, recvdispls, NULL, ncclBfloat16, comm, stream_nccl));
  CUDACHECK(cudaStreamSynchronize(stream_nccl));
  pthread_barrier_wait(t->barrier_start);
  CUDACHECK(cudaEventRecord(e_nccl_start, stream_nccl));
  NCCLCHECK(ncclAlltoAllv(d_sendbuf, sendcounts, senddispls, d_recvbuf, recvcounts, recvdispls, NULL, ncclBfloat16, comm, stream_nccl));
  CUDACHECK(cudaEventRecord(e_nccl_end, stream_nccl));
  CUDACHECK(cudaEventSynchronize(e_nccl_end));
  CUDACHECK(cudaEventElapsedTime(&total_nccl_ms, e_nccl_start, e_nccl_end));
  if (rank == 0) {
    double nccl_gbs = (total_nccl_ms > 0) ? (alltoall_gb / (total_nccl_ms * 1e-3)) / 2.0 : 0.0;
    printf("  Time: %.3f ms (GPU event, after warmup), %.2f GB/s (send only)\n\n", total_nccl_ms, nccl_gbs);
  }

  pthread_barrier_wait(t->barrier_start);

  /* Case 3: both concurrent */
  if (rank == 0) {
    printf("=== Case 3: matmul + AlltoAllv concurrent (two streams) ===\n");
    printf("  Data: matmul same as Case 1, AlltoAllv same as Case 2 (count=%zu, %.2f GB/rank)\n",
           (size_t)count_total, alltoall_gb);
  }
  pthread_barrier_wait(t->barrier_start);
  double t0 = gettime_ms();
  CUDACHECK(cudaEventRecord(e_gemm_start, stream_gemm));
  CUDACHECK(cudaEventRecord(e_nccl_start, stream_nccl));
  for (int i = 0; i < iter_num; i++) {
    NCCLCHECK(ncclAlltoAllv(d_sendbuf, sendcounts, senddispls, d_recvbuf, recvcounts, recvdispls, NULL, ncclBfloat16, comm, stream_nccl));
    CUBLASLTCHECK(cublasLtMatmul(lt_handle, matmul_desc, &alpha, d_A, layout_a, d_B, layout_b, &beta, d_C, layout_c, d_C, layout_c, &heuristic_result.algo, NULL, 0, stream_gemm));
  }
  CUDACHECK(cudaEventRecord(e_gemm_end, stream_gemm));
  CUDACHECK(cudaEventRecord(e_nccl_end, stream_nccl));
  CUDACHECK(cudaEventSynchronize(e_gemm_end));
  CUDACHECK(cudaEventSynchronize(e_nccl_end));
  double t1 = gettime_ms();
  float case3_gemm_ms = 0.0f, case3_nccl_ms = 0.0f;
  CUDACHECK(cudaEventElapsedTime(&case3_gemm_ms, e_gemm_start, e_gemm_end));
  CUDACHECK(cudaEventElapsedTime(&case3_nccl_ms, e_nccl_start, e_nccl_end));
  double combined_total_ms = t1 - t0;
  double avg_combined_ms = combined_total_ms / (double)iter_num;
  double avg_gemm_ms = (double)case3_gemm_ms / (double)iter_num;
  double avg_nccl_ms = (double)case3_nccl_ms / (double)iter_num;
  double gemm_tflops = (avg_gemm_ms > 0) ? (gemm_flops_total / (avg_gemm_ms * 1e9)) : 0.0;
  double nccl_gbs = (avg_nccl_ms > 0) ? (alltoall_gb / (avg_nccl_ms * 1e-3)) / 2.0 : 0.0;
  if (rank == 0) {
    printf("  Total: combined %.3f ms (%d iters), avg combined %.3f ms/iter\n",
           combined_total_ms, iter_num, avg_combined_ms);
    printf("  Avg gemm %.3f ms/iter (%.2f TFLOPS), avg alltoallv %.3f ms/iter (%.2f GB/s)\n\n",
           avg_gemm_ms, gemm_tflops, avg_nccl_ms, nccl_gbs);
  }

  free(sendcounts);
  free(senddispls);
  free(recvcounts);
  free(recvdispls);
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
  CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_c));
  CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_b));
  CUBLASLTCHECK(cublasLtMatrixLayoutDestroy(layout_a));
  CUBLASLTCHECK(cublasLtMatmulDescDestroy(matmul_desc));
  CUBLASLTCHECK(cublasLtDestroy(lt_handle));
  CUDACHECK(cudaStreamDestroy(stream_gemm));
  CUDACHECK(cudaStreamDestroy(stream_nccl));

  return NULL;
}

int main(int argc, char* argv[]) {
  int nRanks = 0;
  int iter_num = 20;
  int* devList = NULL;

  if (argc >= 2) {
    nRanks = atoi(argv[1]);
    if (nRanks <= 0) nRanks = 0;
  }
  if (argc >= 3) {
    iter_num = atoi(argv[2]);
    if (iter_num <= 0) iter_num = 20;
  }
  if (nRanks == 0) {
    CUDACHECK(cudaGetDeviceCount(&nRanks));
  }
  if (nRanks < 2) {
    printf("Usage: %s [nRanks] [iter_num]\n  AlltoAllv (no self send/recv). Three cases: (1) matmul only (2) AlltoAllv only (3) concurrent\n", argv[0]);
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
