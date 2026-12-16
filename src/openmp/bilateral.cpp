
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <omp.h>

#include "../common/pgm.hpp"

Image bilateralFilter(
    const Image& input,
    int radius,
    float sigmaSpatial,
    float sigmaRange
) {
    Image output = input;

    const int width = input.width;
    const int height = input.height;

    const float spatialFactor =
        2.0f * sigmaSpatial * sigmaSpatial;

    const float rangeFactor =
        2.0f * sigmaRange * sigmaRange;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            float weightedSum = 0.0f;
            float weightSum = 0.0f;

            float center =
                input.pixels[y * width + x];

            for (int dy = -radius; dy <= radius; dy++) {
                for (int dx = -radius; dx <= radius; dx++) {

                    int nx = std::clamp(
                        x + dx, 0, width - 1
                    );

                    int ny = std::clamp(
                        y + dy, 0, height - 1
                    );

                    float neighbor =
                        input.pixels[ny * width + nx];

                    float difference = neighbor - center;

                    float spatialWeight = std::exp(
                        -(dx * dx + dy * dy) /
                        spatialFactor
                    );

                    float rangeWeight = std::exp(
                        -(difference * difference) /
                        rangeFactor
                    );

                    float weight =
                        spatialWeight * rangeWeight;

                    weightedSum += weight * neighbor;
                    weightSum += weight;
                }
            }

            output.pixels[y * width + x] =
                static_cast<uint8_t>(
                    std::clamp(
                        std::lround(weightedSum / weightSum),
                        0L, 255L
                    )
                );
        }
    }

    return output;
}

int main(int argc, char* argv[]) {

    if (argc != 3) {
        std::cerr << "Usage: bilateral_omp input.pgm output.pgm\n";
        return 1;
    }

    try {
        Image input = readPGM(argv[1]);

        int radius = 3;
        float sigmaSpatial = 2.0f;
        float sigmaRange = 25.0f;

        auto start = std::chrono::steady_clock::now();

        Image output = bilateralFilter(
            input,
            radius,
            sigmaSpatial,
            sigmaRange
        );

        auto end = std::chrono::steady_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        writePGM(argv[2], output);

        std::cout << "Algorithm: Bilateral Filter\n";
        std::cout << "Version: OpenMP\n";
        std::cout << "Max threads: "
                  << omp_get_max_threads() << "\n";
        std::cout << "Image: " << input.width
                  << " x " << input.height << "\n";
        std::cout << "Radius: " << radius << "\n";
        std::cout << "Runtime: "
                  << milliseconds << " ms\n";
        std::cout << "Output: " << argv[2] << "\n";
        std::cout << "Processing: PASS\n";

    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }

    return 0;
}
