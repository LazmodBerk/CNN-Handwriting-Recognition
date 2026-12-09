#pragma once

#include <cstdint>

namespace handwriting {

using std::uint8_t;

// Donen 28x28 float* dizisinin sahipligi cagirandadir (delete[] ile silinir).
float* preprocess_canvas(const uint8_t* pixels, int width, int height,
                         int output_size = 28, int content_size = 20);

}  // namespace handwriting
