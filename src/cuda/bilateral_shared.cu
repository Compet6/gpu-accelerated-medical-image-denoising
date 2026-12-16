
#include <iostream>
#include <cmath>
#include <chrono>
#include <stdexcept>
#include <cuda_runtime.h>

#include "../common/pgm.hpp"

using Clock = std::chrono::steady_clock;

// Check CUDA errors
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

// Calculate elapsed time in milliseconds
double elapsedMs(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        Clock::now() - start
    ).count();
}

// Bilateral filter kernel using shared memory
__global__ void bilateralKernel(
    const uint8_t* input,
    uint8_t* output,
    int width,
    int height,
    int radius,
    float sigmaSpatial,
    float sigmaRange
) {
    extern __shared__ uint8_t tile[];

    int tileWidth = blockDim.x + 2 * radius;
    int tileHeight = blockDim.y + 2 * radius;

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int threadId = ty * blockDim.x + tx;

    int totalThreads = blockDim.x * blockDim.y;

    int blockStartX = blockIdx.x * blockDim.x;
    int blockStartY = blockIdx.y * blockDim.y;

    // Cooperatively load the tile and halo
    for (
        int i = threadId;
        i < tileWidth * tileHeight;
        i += totalThreads
    ) {
        int localX = i % tileWidth;
        int localY = i / tileWidth;

        int globalX = blockStartX + localX - radius;
        int globalY = blockStartY + localY - radius;

        globalX = max(0, min(globalX, width - 1));
        globalY = max(0, min(globalY, height - 1));

        tile[i] = input[globalY * width + globalX];
    }

    // Synchronize all threads in the block
    __syncthreads();

    int x = blockStartX + tx;
    int y = blockStartY + ty;

    // Ignore threads outside the image
    if (x >= width || y >= height) {
        return;
    }

    int centerX = tx + radius;
    int centerY = ty + radius;

    float center =
        tile[centerY * tileWidth + centerX];

    float spatialFactor =
        2.0f * sigmaSpatial * sigmaSpatial;

    float rangeFactor =
        2.0f * sigmaRange * sigmaRange;

    float weightedSum = 0.0f;
    float weightSum = 0.0f;

    // Read neighboring pixels from shared memory
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {

            int nx = centerX + dx;
            int ny = centerY + dy;

            float neighbor =
                tile[ny * tileWidth + nx];

            float difference = neighbor - center;

            float spatialWeight = expf(
                -(dx * dx + dy * dy) /
                spatialFactor
            );

            float rangeWeight = expf(
                -(difference * difference) /
                rangeFactor
            );

            float weight =
                spatialWeight * rangeWeight;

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
            << "Usage: bilateral_shared input.pgm "
            << "output.pgm [block_size]\n";

        return 1;
    }

    try {
        Image input = readPGM(argv[1]);
        Image output = input;

        // Filter parameters
        int radius = 3;
        float sigmaSpatial = 2.0f;
        float sigmaRange = 25.0f;

        // Default CUDA block size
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

        // Allocate device memory
        DeviceBuffer d_input(bytes);
        DeviceBuffer d_output(bytes);

        // Configure CUDA execution
        dim3 block(blockSize, blockSize);

        dim3 grid(
            (input.width + block.x - 1) / block.x,
            (input.height + block.y - 1) / block.y
        );

        // Calculate shared memory requirements
        size_t sharedBytes =
            (block.x + 2 * radius) *
            (block.y + 2 * radius) *
            sizeof(uint8_t);

        auto totalStart = Clock::now();

        // Host to Device transfer
        auto h2dStart = Clock::now();

        checkCUDA(cudaMemcpy(
            d_input.ptr,
            input.pixels.data(),
            bytes,
            cudaMemcpyHostToDevice
        ));

        double h2dTime = elapsedMs(h2dStart);

        // GPU computation using shared memory
        auto kernelStart = Clock::now();

        bilateralKernel<<<grid, block, sharedBytes>>>(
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

        // Device to Host transfer
        auto d2hStart = Clock::now();

        checkCUDA(cudaMemcpy(
            output.pixels.data(),
            d_output.ptr,
            bytes,
            cudaMemcpyDeviceToHost
        ));

        double d2hTime = elapsedMs(d2hStart);

        double totalTime = elapsedMs(totalStart);

        // Save processed image
        writePGM(argv[2], output);

        // Display benchmark results
        std::cout << "Algorithm: Bilateral Filter\n";

        std::cout
            << "Version: CUDA Shared Memory\n";

        std::cout << "Image: " << input.width
                  << " x " << input.height << "\n";

        std::cout << "Radius: " << radius << "\n";

        std::cout << "Block: " << block.x
                  << " x " << block.y << "\n";

        std::cout << "Grid: " << grid.x
                  << " x " << grid.y << "\n";

        std::cout << "Shared memory per block: "
                  << sharedBytes << " bytes\n";

        std::cout << "Host to Device: "
                  << h2dTime << " ms\n";

        std::cout << "Kernel: "
                  << kernelTime << " ms\n";

        std::cout << "Device to Host: "
                  << d2hTime << " ms\n";

        std::cout << "Runtime: "
                  << totalTime << " ms\n";

        std::cout << "Output: "
                  << argv[2] << "\n";

        std::cout << "Processing: PASS\n";

    } catch (const std::exception& error) {

        std::cerr << "Error: "
                  << error.what() << "\n";

        return 1;
    }

    return 0;
}
