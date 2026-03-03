/*************************************************************************
 * ncclAlltoAllv test using pthread (like nccl-tests)
 * 
 * This version uses pthread instead of OpenMP for better control
 * and compatibility with nccl-tests style.
 ************************************************************************/

 #include <stdio.h>
 #include <pthread.h>
 #include <cuda_runtime.h>
 #include <nccl.h>
 
 #define CUDACHECK(cmd) do {                         \
   cudaError_t err = cmd;                            \
   if (err != cudaSuccess) {                         \
     printf("Failed: Cuda error %s:%d '%s'\n",       \
         __FILE__,__LINE__,cudaGetErrorString(err)); \
     exit(EXIT_FAILURE);                             \
   }                                                 \
 } while(0)
 
 #define NCCLCHECK(cmd) do {                         \
   ncclResult_t res = cmd;                           \
   if (res != ncclSuccess) {                         \
     printf("Failed, NCCL error %s:%d '%s'\n",       \
         __FILE__,__LINE__,ncclGetErrorString(res)); \
     exit(EXIT_FAILURE);                             \
   }                                                 \
 } while(0)
 
 // Thread arguments structure
 typedef struct {
   int rank;
   int nRanks;
   int gpu;
   ncclComm_t comm;
   size_t elemsPerBlock;  // elements per (rank+1) unit, default 1000 for more data
 } thread_args_t;
 
 // Test function that runs in each thread
 void* run_test_thread(void* args) {
   thread_args_t* targs = (thread_args_t*)args;
   int rank = targs->rank;
   int nRanks = targs->nRanks;
   int gpu = targs->gpu;
   ncclComm_t comm = targs->comm;
   size_t elemsPerBlock = targs->elemsPerBlock;
 
   // Set device for this thread
   CUDACHECK(cudaSetDevice(gpu));
 
   cudaStream_t stream;
   CUDACHECK(cudaStreamCreate(&stream));
 
   printf("[Thread %d, GPU %d] Starting AlltoAllv test (elemsPerBlock=%zu)\n", rank, gpu, elemsPerBlock);
 
   /*
    * Layout table (E = elemsPerBlock). Non-symmetric so total_send(rank) != total_recv(rank).
    *
    * sendcounts[me][d] = (me+1)*(d+2)*E   = elements this rank sends to rank d
    * recvcounts[me][d] = (d+1)*(me+2)*E   = elements this rank receives from rank d (= sendcounts[d][me])
    *
    * total_send(me) = (me+1)*E * nRanks*(nRanks+3)/2
    * total_recv(me) = (me+2)*E * nRanks*(nRanks+1)/2
    *
    * recvdispls at rank d: recvdispls_d[src] = (d+2)*E * src*(src+1)/2
    * recvdispls_at_peers[d] = rank d's recvdispls[this_rank] = (d+2)*E * rank*(rank+1)/2
    */
   size_t* sendcounts = (size_t*)malloc(nRanks * sizeof(size_t));
   size_t* recvcounts = (size_t*)malloc(nRanks * sizeof(size_t));
 
   size_t total_send = 0, total_recv = 0;
   for (int i = 0; i < nRanks; i++) {
     sendcounts[i] = (size_t)(rank + 1) * (i + 2) * elemsPerBlock;
     recvcounts[i] = (size_t)(i + 1) * (rank + 2) * elemsPerBlock;
     total_send += sendcounts[i];
     total_recv += recvcounts[i];
   }
 
   // Allocate buffers using ncclMemAlloc for symmetric memory support
   // CRITICAL: ncclCommWindowRegister requires buffers allocated with
   // VMM-based allocators (ncclMemAlloc) for symmetric window registration
   float *sendbuf, *recvbuf;
   size_t send_bytes = total_send * sizeof(float);
   size_t recv_bytes = total_recv * sizeof(float);
 
   printf("[Thread %d, GPU %d] Data: send %zu elements (%zu bytes), recv %zu elements (%zu bytes)\n",
          rank, gpu, total_send, send_bytes, total_recv, recv_bytes);
 
   CUDACHECK(cudaSetDevice(gpu));
 
   // Use ncclMemAlloc instead of cudaMalloc for symmetric memory
   NCCLCHECK(ncclMemAlloc((void**)&sendbuf, send_bytes));
   NCCLCHECK(ncclMemAlloc((void**)&recvbuf, recv_bytes));
 
   // Register buffers as SYMMETRIC WINDOWS for CE (Copy Engine) transfers
   // Registration size = full buffer size (send_bytes / recv_bytes)
   ncclWindow_t sendWin, recvWin;
   NCCLCHECK(ncclCommWindowRegister(comm, sendbuf, send_bytes, &sendWin, 1 /*NCCL_WIN_COLL_SYMMETRIC*/));
   NCCLCHECK(ncclCommWindowRegister(comm, recvbuf, recv_bytes, &recvWin, 1 /*NCCL_WIN_COLL_SYMMETRIC*/));
   printf("[Thread %d, GPU %d] Symmetric window registered: send %zu bytes, recv %zu bytes\n",
          rank, gpu, send_bytes, recv_bytes);
   
   // Initialize send buffer with encoded values
   // Value format: (myRank * 1000000) + (destRank * 1000) + elementIndex
   // This allows us to verify: who sent it, who it was meant for, and which element
   float* h_sendbuf = (float*)malloc(total_send * sizeof(float));
   size_t offset = 0;
   for (int dest = 0; dest < nRanks; dest++) {
     for (size_t i = 0; i < sendcounts[dest]; i++) {
       h_sendbuf[offset + i] = (float)(rank * 1000000 + dest * 1000 + i);
     }
     offset += sendcounts[dest];
   }
   CUDACHECK(cudaMemcpy(sendbuf, h_sendbuf, send_bytes, cudaMemcpyHostToDevice));
   
   // Initialize recv buffer with sentinel values
   float* h_recvbuf = (float*)malloc(total_recv * sizeof(float));
   for (size_t i = 0; i < total_recv; i++) {
     h_recvbuf[i] = -999.0f;  // Sentinel value
   }
   CUDACHECK(cudaMemcpy(recvbuf, h_recvbuf, recv_bytes, cudaMemcpyHostToDevice));
 
   // recvdispls_at_peers[d] = offset (elements) in rank d's recvbuff where rank d stores data from this rank.
   // With recvcounts_d[src] = (src+1)*(d+2)*E: recvdispls_d[src] = (d+2)*E * src*(src+1)/2.
   // So recvdispls_at_peers[d] = rank d's recvdispls[rank] = (d+2)*E * rank*(rank+1)/2.
   size_t* recvdispls_at_peers = (size_t*)malloc(nRanks * sizeof(size_t));
   for (int d = 0; d < nRanks; d++) {
     recvdispls_at_peers[d] = (size_t)(d + 2) * elemsPerBlock * (size_t)rank * (rank + 1) / 2;
   }
 
   // Run AlltoAllv (pass recvdispls_at_peers so CE skips allgather)
   NCCLCHECK(ncclAlltoAllv(
     sendbuf, sendcounts, NULL,
     recvbuf, recvcounts, NULL,
     recvdispls_at_peers,
     ncclFloat, comm, stream
   ));
 
   free(recvdispls_at_peers);
   
   CUDACHECK(cudaStreamSynchronize(stream));
   
   // Copy back and validate (recvbuf layout: contiguous by src, recvdispls[src] = sum(recvcounts[0..src-1]))
   CUDACHECK(cudaMemcpy(h_recvbuf, recvbuf, total_recv * sizeof(float), cudaMemcpyDeviceToHost));
   
   // Validate received data: from each src we have recvcounts[src] elements, expected (src*1e6 + rank*1e3 + i)
   bool validation_passed = true;
   int errors = 0;
   const int max_errors_to_print = 5;
   
   offset = 0;
   for (int src = 0; src < nRanks; src++) {
     for (size_t i = 0; i < recvcounts[src]; i++) {
       // Expected: sent by src, for this rank, element index i
       float expected = (float)(src * 1000000 + rank * 1000 + i);
       float received = h_recvbuf[offset + i];
       
       if (received != expected) {
         validation_passed = false;
         if (errors < max_errors_to_print) {
           printf("[Thread %d, GPU %d] ERROR: Data mismatch!\n", rank, gpu);
           printf("  Position: received from rank %d, element %zu\n", src, i);
           printf("  Expected: %.0f (src=%d, dest=%d, idx=%zu)\n", 
                  expected, (int)(expected/1000000), (int)((int)expected%1000000)/1000, i);
           printf("  Received: %.0f\n", received);
         }
         errors++;
       }
     }
     offset += recvcounts[src];
   }
   
   if (validation_passed) {
     printf("[Thread %d, GPU %d] ✓ VALIDATION PASSED - All %zu elements correct\n", 
            rank, gpu, total_recv);
   } else {
     printf("[Thread %d, GPU %d] ✗ VALIDATION FAILED - %d errors found!\n", 
            rank, gpu, errors);
   }
   
   printf("[Thread %d, GPU %d] Test completed - sent %zu, received %zu elements\n", 
          rank, gpu, total_send, total_recv);
   
   free(sendcounts);
   free(recvcounts);
   free(h_sendbuf);
   free(h_recvbuf);
   
   // Note: Window deregistration happens automatically when communicator is destroyed
 
   // Free buffers allocated with ncclMemAlloc
   NCCLCHECK(ncclMemFree(sendbuf));
   NCCLCHECK(ncclMemFree(recvbuf));
   CUDACHECK(cudaStreamDestroy(stream));
 
   return validation_passed ? NULL : (void*)1;
 }
 
 void print_usage(const char* prog) {
   printf("Usage: %s [options]\n", prog);
   printf("Options:\n");
   printf("  -n <num>    Number of GPUs to use (default: auto-detect all)\n");
   printf("  -g <list>   Comma-separated list of GPU IDs (e.g., 0,2,4)\n");
   printf("  -s <num>    Elements per block for variable counts (default: 1000, was 10)\n");
   printf("  -h          Print this help message\n");
   printf("\nExamples:\n");
   printf("  %s              # Use all GPUs, 1000 elems/block\n", prog);
   printf("  %s -n 4 -s 5000 # 4 GPUs, 5000 elems/block (more data)\n", prog);
   printf("  %s -g 0,2,4,6   # Use specific GPUs\n", prog);
 }
 
 int main(int argc, char* argv[]) {
   int nRanks;
   int requested_gpus = -1;
   int* devList = NULL;
   size_t elemsPerBlock = 1000;
 
   // Parse command-line arguments
   for (int i = 1; i < argc; i++) {
     if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
       print_usage(argv[0]);
       return 0;
     } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
       requested_gpus = atoi(argv[++i]);
       if (requested_gpus <= 0) {
         printf("Error: Invalid number of GPUs: %d\n", requested_gpus);
         return 1;
       }
     } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
       elemsPerBlock = (size_t)atoi(argv[++i]);
       if (elemsPerBlock == 0) {
         printf("Error: elemsPerBlock must be > 0\n");
         return 1;
       }
     } else if (strcmp(argv[i], "-g") == 0 && i + 1 < argc) {
       char* gpu_list = argv[++i];
       int temp_list[32];
       int count = 0;
       char* token = strtok(gpu_list, ",");
       while (token != NULL && count < 32) {
         temp_list[count++] = atoi(token);
         token = strtok(NULL, ",");
       }
       requested_gpus = count;
       devList = (int*)malloc(count * sizeof(int));
       memcpy(devList, temp_list, count * sizeof(int));
     }
   }
   
   // Auto-detect or validate GPU count
   int total_gpus;
   CUDACHECK(cudaGetDeviceCount(&total_gpus));
   printf("Total GPUs available: %d\n", total_gpus);
   
   if (requested_gpus == -1) {
     nRanks = total_gpus;
   } else {
     nRanks = requested_gpus;
   }
   
   if (nRanks < 2) {
     printf("Error: This test requires at least 2 GPUs\n");
     if (devList) free(devList);
     return 1;
   }
   
   if (nRanks > total_gpus) {
     printf("Error: Requested %d GPUs but only %d available\n", nRanks, total_gpus);
     if (devList) free(devList);
     return 1;
   }
   
   // Create device list if not specified
   if (devList == NULL) {
     devList = (int*)malloc(nRanks * sizeof(int));
     for (int i = 0; i < nRanks; i++) {
       devList[i] = i;
     }
   }
   
   printf("Using %d GPUs: ", nRanks);
   for (int i = 0; i < nRanks; i++) {
     printf("%d%s", devList[i], i < nRanks - 1 ? "," : "\n");
   }
   printf("Elements per block (scale): %zu\n", elemsPerBlock);
 
   // Initialize NCCL communicators
   ncclComm_t* comms = (ncclComm_t*)malloc(nRanks * sizeof(ncclComm_t));
   printf("\n=== Initializing NCCL ===\n");
   NCCLCHECK(ncclCommInitAll(comms, nRanks, devList));
   
   pthread_t* threads = (pthread_t*)malloc(nRanks * sizeof(pthread_t));
   thread_args_t* thread_args = (thread_args_t*)malloc(nRanks * sizeof(thread_args_t));
 
   printf("\n=== Launching %d threads (one per GPU) ===\n", nRanks);
 
   for (int i = 0; i < nRanks; i++) {
     thread_args[i].rank = i;
     thread_args[i].nRanks = nRanks;
     thread_args[i].gpu = devList[i];
     thread_args[i].comm = comms[i];
     thread_args[i].elemsPerBlock = elemsPerBlock;
 
     int ret = pthread_create(&threads[i], NULL, run_test_thread, &thread_args[i]);
     if (ret != 0) {
       printf("Error creating thread %d\n", i);
       return 1;
     }
   }
   
   // Wait for all threads to complete and collect results
   int failed_threads = 0;
   for (int i = 0; i < nRanks; i++) {
     void* ret_val;
     pthread_join(threads[i], &ret_val);
     if (ret_val != NULL) {
       failed_threads++;
     }
   }
   
   printf("\n=== All threads completed ===\n");
   
   if (failed_threads == 0) {
     printf("✓ ALL VALIDATIONS PASSED - Data correctness verified!\n");
   } else {
     printf("✗ %d thread(s) failed validation!\n", failed_threads);
   }
 
   // Destroy comms in reverse order (high rank first) so lower ranks' sockets
   // stay up when higher ranks deregister; reduces "deregister failed" warnings
   for (int i = nRanks - 1; i >= 0; i--) {
     ncclCommDestroy(comms[i]);
   }
   free(comms);
   free(threads);
   free(thread_args);
   free(devList);
   
   if (failed_threads == 0) {
     printf("\n=== Test PASSED ===\n");
     return 0;
   } else {
     printf("\n=== Test FAILED ===\n");
     return 1;
   }
 }
 