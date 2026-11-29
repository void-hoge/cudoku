#include <cuda_runtime.h>

#include <cstdio>

__global__ void write_value(int* value) { *value = 42; }

int main() {
  int* device_value = nullptr;
  cudaError_t status = cudaMalloc(&device_value, sizeof(*device_value));
  if (status != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc: %s\n", cudaGetErrorString(status));
    return 1;
  }

  write_value<<<1, 1>>>(device_value);
  status = cudaGetLastError();
  int value = 0;
  if (status == cudaSuccess) {
    status = cudaMemcpy(&value, device_value, sizeof(value), cudaMemcpyDeviceToHost);
  }
  cudaError_t free_status = cudaFree(device_value);
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA execution: %s\n", cudaGetErrorString(status));
    return 1;
  }
  if (free_status != cudaSuccess) {
    std::fprintf(stderr, "cudaFree: %s\n", cudaGetErrorString(free_status));
    return 1;
  }
  if (value != 42) {
    std::fprintf(stderr, "Unexpected result: %d\n", value);
    return 1;
  }
  return 0;
}
