#pragma once

#include <cstdint>

namespace handwriting {

// Donen 28x28 float* dizisinin sahipligi cagirandadir (delete[] ile silinir).
float* preprocess_canvas(const std::uint8_t* pikseller, int width, int height,
                         int output_size = 28, int icerik_boyutu = 20);

}  // namespace handwriting
