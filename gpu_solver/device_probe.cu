#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void fp32_fma_bench(float *out, int n, int iters) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float a = 1.0001f + 1e-5f * (float)(idx & 255);
  float b = 0.9999f;
  float c = 0.1234f;
  float d = 0.5678f;
  for (int i = 0; i < iters; ++i) {
    a = fmaf(a, b, c);
    b = fmaf(b, a, d);
    c = fmaf(c, b, a);
    d = fmaf(d, c, b);
  }
  out[idx] = a + b + c + d;
}

__global__ void fp64_fma_bench(double *out, int n, int iters) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  double a = 1.0001 + 1e-5 * (double)(idx & 255);
  double b = 0.9999;
  double c = 0.1234;
  double d = 0.5678;
  for (int i = 0; i < iters; ++i) {
    a = fma(a, b, c);
    b = fma(b, a, d);
    c = fma(c, b, a);
    d = fma(d, c, b);
  }
  out[idx] = a + b + c + d;
}

int main() {
  int count = 0;
  cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess || count < 1) {
    fprintf(stderr, "cudaGetDeviceCount failed: %s\n", cudaGetErrorString(err));
    return 1;
  }
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  int memClockKHz = 0, smClockKHz = 0;
  cudaDeviceGetAttribute(&memClockKHz, cudaDevAttrMemoryClockRate, 0);
  cudaDeviceGetAttribute(&smClockKHz, cudaDevAttrClockRate, 0);

  printf("Device 0: %s\n", prop.name);
  printf("Compute capability: %d.%d\n", prop.major, prop.minor);
  printf("SM count: %d\n", prop.multiProcessorCount);
  printf("Warp size: %d\n", prop.warpSize);
  printf("Max threads per block: %d\n", prop.maxThreadsPerBlock);
  printf("Max threads per SM: %d\n", prop.maxThreadsPerMultiProcessor);
  printf("Regs per block: %d, per SM: %d\n", prop.regsPerBlock, prop.regsPerMultiprocessor);
  printf("Shared mem per block: %zu B (%.1f KiB)\n", prop.sharedMemPerBlock, prop.sharedMemPerBlock / 1024.0);
  printf("Shared mem per SM: %zu B (%.1f KiB)\n", prop.sharedMemPerMultiprocessor, prop.sharedMemPerMultiprocessor / 1024.0);
  printf("L2 cache size: %d B (%.2f MiB)\n", prop.l2CacheSize, prop.l2CacheSize / (1024.0 * 1024.0));
  printf("Global memory: %.2f MiB\n", prop.totalGlobalMem / (1024.0 * 1024.0));
  printf("Memory bus width: %d bits, mem clock: %.1f MHz, SM clock: %.1f MHz\n",
         prop.memoryBusWidth, memClockKHz / 1000.0, smClockKHz / 1000.0);

  // Measure device-to-device bandwidth (128 MiB buffer)
  const size_t bytes = 128ULL * 1024ULL * 1024ULL;
  void *d_src = nullptr, *d_dst = nullptr;
  cudaMalloc(&d_src, bytes);
  cudaMalloc(&d_dst, bytes);
  cudaMemset(d_src, 1, bytes);
  cudaMemset(d_dst, 0, bytes);
  cudaDeviceSynchronize();

  cudaEvent_t ev0, ev1;
  cudaEventCreate(&ev0);
  cudaEventCreate(&ev1);
  // Warmup
  for (int i = 0; i < 3; ++i) cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice);
  cudaDeviceSynchronize();

  const int reps = 20;
  cudaEventRecord(ev0);
  for (int i = 0; i < reps; ++i) cudaMemcpy(d_dst, d_src, bytes, cudaMemcpyDeviceToDevice);
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, ev0, ev1);
  double bw_gbs = (2.0 * (double)bytes * reps) / ((double)ms * 1e-3) / 1e9;
  printf("Measured D2D bandwidth (read+write 128 MiB): %.2f GB/s\n", bw_gbs);
  cudaFree(d_src);
  cudaFree(d_dst);

  // Measure FP32 vs FP64 FMA GFLOPS
  const int nthreads = 65536;
  const int block = 256;
  const int grid = nthreads / block;
  const int iters = 4096;
  float *d_f32 = nullptr;
  double *d_f64 = nullptr;
  cudaMalloc(&d_f32, nthreads * sizeof(float));
  cudaMalloc(&d_f64, nthreads * sizeof(double));

  fp32_fma_bench<<<grid, block>>>(d_f32, nthreads, 16);
  cudaDeviceSynchronize();
  cudaEventRecord(ev0);
  fp32_fma_bench<<<grid, block>>>(d_f32, nthreads, iters);
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  cudaEventElapsedTime(&ms, ev0, ev1);
  double fp32_gflops = ((double)nthreads * iters * 8.0) / ((double)ms * 1e-3) / 1e9;

  fp64_fma_bench<<<grid, block>>>(d_f64, nthreads, 16);
  cudaDeviceSynchronize();
  cudaEventRecord(ev0);
  fp64_fma_bench<<<grid, block>>>(d_f64, nthreads, iters);
  cudaEventRecord(ev1);
  cudaEventSynchronize(ev1);
  cudaEventElapsedTime(&ms, ev0, ev1);
  double fp64_gflops = ((double)nthreads * iters * 8.0) / ((double)ms * 1e-3) / 1e9;

  printf("Measured FP32 FMA throughput: %.1f GFLOPS\n", fp32_gflops);
  printf("Measured FP64 FMA throughput: %.1f GFLOPS (FP32/FP64 ratio: %.1fx)\n",
         fp64_gflops, fp32_gflops / fp64_gflops);

  cudaFree(d_f32);
  cudaFree(d_f64);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return 0;
}
