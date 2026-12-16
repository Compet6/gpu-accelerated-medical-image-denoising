
#include <iostream>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <vector>
#include <utility>
#include <stdexcept>
#include <cuda_runtime.h>

#include "../common/pgm.hpp"

using Clock = std::chrono::steady_clock;

void checkCUDA(cudaError_t error) {
    if (error != cudaSuccess) {
        throw std::runtime_error(
            cudaGetErrorString(error)
        );
    }
}

// Automatic GPU memory management
struct DeviceBuffer {
    float* ptr = nullptr;

    explicit DeviceBuffer(size_t bytes) {
        checkCUDA(cudaMalloc(
            reinterpret_cast<void**>(&ptr), bytes
        ));
    }

    ~DeviceBuffer() {
        cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start
    ).count();
}

// Conduction function
__device__ float conduction(
    float gradient,
    float kappa
) {
    float ratio = gradient / kappa;
    return expf(-(ratio * ratio));
}

// CUDA kernel
__global__ void anisotropicKernel(
    const float* current,
    float* next,
    int width,
    int height,
    float kappa,
    float lambda
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    int index = y * width + x;

    float center = current[index];

    int northY = max(y - 1, 0);
    int southY = min(y + 1, height - 1);
    int westX = max(x - 1, 0);
    int eastX = min(x + 1, width - 1);

    float north =
        current[northY * width + x] - center;

    float south =
        current[southY * width + x] - center;

    float west =
        current[y * width + westX] - center;

    float east =
        current[y * width + eastX] - center;

    float diffusion =
        conduction(north, kappa) * north +
        conduction(south, kappa) * south +
        conduction(west, kappa) * west +
        conduction(east, kappa) * east;

    next[index] = center + lambda * diffusion;
}

int main(int argc, char* argv[]) {

    if (argc < 3 || argc > 4) {
        std::cerr
            << "Usage: anisotropic_cuda input.pgm "
            << "output.pgm [block_size]\n";
        return 1;
    }

    try {
        Image input = readPGM(argv[1]);
        Image output = input;

        int iterations = 15;
        float kappa = 30.0f;
        float lambda = 0.20f;

        int blockSize = 16;

        if (argc == 4) {
            blockSize = std::stoi(argv[3]);
        }

        if (blockSize != 8 &&
            blockSize != 16 &&
            blockSize != 32) {

            throw std::runtime_error(
                "Block size must be 8, 16 or 32"
            );
        }

        // Initialize CUDA
        checkCUDA(cudaSetDevice(0));
        checkCUDA(cudaFree(0));

        size_t count = input.pixels.size();
        size_t bytes = count * sizeof(float);

        DeviceBuffer bufferA(bytes);
        DeviceBuffer bufferB(bytes);

        float* current = bufferA.ptr;
        float* next = bufferB.ptr;

        dim3 block(blockSize, blockSize);

        dim3 grid(
            (input.width + block.x - 1) / block.x,
            (input.height + block.y - 1) / block.y
        );

        auto totalStart = Clock::now();

        // Convert pixels to floating point
        std::vector<float> hostInput(
            input.pixels.begin(),
            input.pixels.end()
        );

        std::vector<float> hostOutput(count);

        // Host to Device
        auto h2dStart = Clock::now();

        checkCUDA(cudaMemcpy(
            current,
            hostInput.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        double h2dTime = elapsedMs(h2dStart);

        // GPU computation
        auto kernelStart = Clock::now();

        for (int iter = 0; iter < iterations; iter++) {

            anisotropicKernel<<<grid, block>>>(
                current,
                next,
                input.width,
                input.height,
                kappa,
                lambda
            );

            checkCUDA(cudaGetLastError());

            // Exchange buffers
            std::swap(current, next);
        }

        checkCUDA(cudaDeviceSynchronize());

        double kernelTime = elapsedMs(kernelStart);

        // Device to Host
        auto d2hStart = Clock::now();

        checkCUDA(cudaMemcpy(
            hostOutput.data(),
            current,
            bytes,
            cudaMemcpyDeviceToHost
        ));

        double d2hTime = elapsedMs(d2hStart);

        // Convert results back to 8-bit pixels
        for (size_t i = 0; i < count; i++) {

            output.pixels[i] =
                static_cast<uint8_t>(
                    std::clamp(
                        std::lround(hostOutput[i]),
                        0L, 255L
                    )
                );
        }

        double totalTime = elapsedMs(totalStart);

        writePGM(argv[2], output);

        std::cout << "Algorithm: Anisotropic Diffusion\n";
        std::cout << "Version: CUDA\n";

        std::cout << "Image: " << input.width
                  << " x " << input.height << "\n";

        std::cout << "Iterations: "
                  << iterations << "\n";

        std::cout << "Kappa: " << kappa << "\n";
        std::cout << "Lambda: " << lambda << "\n";

        std::cout << "Block: " << block.x
                  << " x " << block.y << "\n";

        std::cout << "Grid: " << grid.x
                  << " x " << grid.y << "\n";

        std::cout << "Host to Device: "
                  << h2dTime << " ms\n";

        std::cout << "Kernel: "
                  << kernelTime << " ms\n";

        std::cout << "Device to Host: "
                  << d2hTime << " ms\n";

        std::cout << "Runtime: "
                  << totalTime << " ms\n";

        std::cout << "Output: " << argv[2] << "\n";
        std::cout << "Processing: PASS\n";

    } catch (const std::exception& error) {

        std::cerr << "Error: "
                  << error.what() << "\n";

        return 1;
    }

    return 0;
}
