
#include <iostream>
#include <cmath>
#include <chrono>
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
    uint8_t* ptr = nullptr;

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

// CUDA kernel
__global__ void bilateralKernel(
    const uint8_t* input,
    uint8_t* output,
    int width,
    int height,
    int radius,
    float sigmaSpatial,
    float sigmaRange
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    float spatialFactor =
        2.0f * sigmaSpatial * sigmaSpatial;

    float rangeFactor =
        2.0f * sigmaRange * sigmaRange;

    float weightedSum = 0.0f;
    float weightSum = 0.0f;

    float center = input[y * width + x];

    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {

            int nx = max(0, min(x + dx, width - 1));
            int ny = max(0, min(y + dy, height - 1));

            float neighbor = input[ny * width + nx];

            float difference = neighbor - center;

            float spatialWeight = expf(
                -(dx * dx + dy * dy) /
                spatialFactor
            );

            float rangeWeight = expf(
                -(difference * difference) /
                rangeFactor
            );

            float weight = spatialWeight * rangeWeight;

            weightedSum += weight * neighbor;
            weightSum += weight;
        }
    }

    float value = roundf(weightedSum / weightSum);

    output[y * width + x] =
        static_cast<uint8_t>(
            fminf(255.0f, fmaxf(0.0f, value))
        );
}

int main(int argc, char* argv[]) {

    if (argc < 3 || argc > 4) {
        std::cerr
            << "Usage: bilateral_cuda input.pgm "
            << "output.pgm [block_size]\n";
        return 1;
    }

    try {
        Image input = readPGM(argv[1]);
        Image output = input;

        int radius = 3;
        float sigmaSpatial = 2.0f;
        float sigmaRange = 25.0f;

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

        // Initialize CUDA before timing
        checkCUDA(cudaSetDevice(0));
        checkCUDA(cudaFree(0));

        size_t bytes =
            input.pixels.size() * sizeof(uint8_t);

        DeviceBuffer d_input(bytes);
        DeviceBuffer d_output(bytes);

        dim3 block(blockSize, blockSize);

        dim3 grid(
            (input.width + block.x - 1) / block.x,
            (input.height + block.y - 1) / block.y
        );

        auto totalStart = Clock::now();

        // Host to Device
        auto h2dStart = Clock::now();

        checkCUDA(cudaMemcpy(
            d_input.ptr,
            input.pixels.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        double h2dTime = elapsedMs(h2dStart);

        // GPU computation
        auto kernelStart = Clock::now();

        bilateralKernel<<<grid, block>>>(
            d_input.ptr,
            d_output.ptr,
            input.width,
            input.height,
            radius,
            sigmaSpatial,
            sigmaRange
        );

        checkCUDA(cudaGetLastError());
        checkCUDA(cudaDeviceSynchronize());

        double kernelTime = elapsedMs(kernelStart);

        // Device to Host
        auto d2hStart = Clock::now();

        checkCUDA(cudaMemcpy(
            output.pixels.data(),
            d_output.ptr,
            bytes,
            cudaMemcpyDeviceToHost
        ));

        double d2hTime = elapsedMs(d2hStart);
        double totalTime = elapsedMs(totalStart);

        writePGM(argv[2], output);

        std::cout << "Algorithm: Bilateral Filter\n";
        std::cout << "Version: CUDA\n";

        std::cout << "Image: " << input.width
                  << " x " << input.height << "\n";

        std::cout << "Radius: " << radius << "\n";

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
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }

    return 0;
}
