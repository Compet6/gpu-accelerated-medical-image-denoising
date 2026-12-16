
#pragma once

#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <cstdint>

struct Image {
    int width;
    int height;
    std::vector<uint8_t> pixels;
};

inline Image readPGM(const std::string& path) {
    std::ifstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Cannot open: " + path);
    }

    std::string format;
    int maxValue;
    Image image{};

    file >> format;
    file >> image.width >> image.height;
    file >> maxValue;

    if (!file || format != "P5" ||
        maxValue != 255 ||
        image.width <= 0 || image.height <= 0) {
        throw std::runtime_error("Invalid PGM format");
    }

    file.get();

    image.pixels.resize(
        static_cast<size_t>(image.width) * image.height
    );

    file.read(
        reinterpret_cast<char*>(image.pixels.data()),
        image.pixels.size()
    );

    if (!file) {
        throw std::runtime_error("Incomplete image data");
    }

    return image;
}

inline void writePGM(
    const std::string& path,
    const Image& image
) {
    std::ofstream file(path, std::ios::binary);

    if (!file) {
        throw std::runtime_error("Cannot create: " + path);
    }

    file << "P5\n"
         << image.width << " "
         << image.height << "\n255\n";

    file.write(
        reinterpret_cast<const char*>(image.pixels.data()),
        image.pixels.size()
    );

    if (!file) {
        throw std::runtime_error("Error writing image");
    }
}
