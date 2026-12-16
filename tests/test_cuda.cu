
#include <stdio.h>
#include <cuda_runtime.h>

__global__ void testKernel() {
    printf("CUDA funciona correctamente!\n");
}

int main() {
    cudaDeviceProp device;

    cudaError_t error = cudaGetDeviceProperties(&device, 0);

    if (error != cudaSuccess) {
        printf("Error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    printf("GPU: %s\n", device.name);
    printf("Compute Capability: %d.%d\n",
           device.major, device.minor);

    testKernel<<<1, 1>>>();

    error = cudaDeviceSynchronize();

    if (error != cudaSuccess) {
        printf("Error CUDA: %s\n", cudaGetErrorString(error));
        return 1;
    }

    printf("Test: PASS\n");

    return 0;
}
