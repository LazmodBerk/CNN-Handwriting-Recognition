#pragma once

#include <cstdint>

namespace handwriting {

// Donen 28x28 float* dizisinin sahipligi cagirandadir (delete[] ile silinir).
float* preprocess_canvas(const std::uint8_t* pixels, int width, int height,
                         int output_size = 28, int content_size = 20);

}  // namespace handwriting
