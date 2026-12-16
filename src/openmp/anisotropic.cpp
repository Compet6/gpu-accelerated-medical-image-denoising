
#include <iostream>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <vector>
#include <omp.h>

#include "../common/pgm.hpp"

float conduction(float gradient, float kappa) {
    float ratio = gradient / kappa;
    return std::exp(-(ratio * ratio));
}

Image anisotropicDiffusion(
    const Image& input,
    int iterations,
    float kappa,
    float lambda
) {
    const int width = input.width;
    const int height = input.height;

    std::vector<float> current(
        input.pixels.begin(),
        input.pixels.end()
    );

    std::vector<float> next(current.size());

    for (int iter = 0; iter < iterations; iter++) {

        #pragma omp parallel for collapse(2) schedule(static)
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {

                int index = y * width + x;
                float center = current[index];

                int northY = std::max(y - 1, 0);
                int southY = std::min(y + 1, height - 1);
                int westX = std::max(x - 1, 0);
                int eastX = std::min(x + 1, width - 1);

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
        }

        current.swap(next);
    }

    Image output = input;

    for (size_t i = 0; i < current.size(); i++) {
        output.pixels[i] = static_cast<uint8_t>(
            std::clamp(
                std::lround(current[i]),
                0L, 255L
            )
        );
    }

    return output;
}

int main(int argc, char* argv[]) {

    if (argc != 3) {
        std::cerr
            << "Usage: anisotropic_omp input.pgm output.pgm\n";
        return 1;
    }

    try {
        Image input = readPGM(argv[1]);

        int iterations = 15;
        float kappa = 30.0f;
        float lambda = 0.20f;

        auto start = std::chrono::steady_clock::now();

        Image output = anisotropicDiffusion(
            input,
            iterations,
            kappa,
            lambda
        );

        auto end = std::chrono::steady_clock::now();

        double milliseconds =
            std::chrono::duration<double, std::milli>(
                end - start
            ).count();

        writePGM(argv[2], output);

        std::cout << "Algorithm: Anisotropic Diffusion\n";
        std::cout << "Version: OpenMP\n";
        std::cout << "Max threads: "
                  << omp_get_max_threads() << "\n";
        std::cout << "Image: " << input.width
                  << " x " << input.height << "\n";
        std::cout << "Iterations: " << iterations << "\n";
        std::cout << "Kappa: " << kappa << "\n";
        std::cout << "Lambda: " << lambda << "\n";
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
