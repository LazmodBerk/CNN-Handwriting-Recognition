#include "Preprocessing.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace handwriting {

using namespace std;

float* preprocess_canvas(const uint8_t* pixels, int width, int height,
                         int output_size, int content_size) {
    if (!pixels || width <= 0 || height <= 0 || output_size <= 0 ||
        content_size <= 0 || content_size > output_size) {
        throw invalid_argument("Canvas on isleme boyutlari gecersiz");
    }
    int left = width;
    int right = -1;
    int top = height;
    int bottom = -1;
    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {
            if (pixels[y * width + x] > 8U) {
                left = min(left, x);
                right = max(right, x);
                top = min(top, y);
                bottom = max(bottom, y);
            }
        }
    }
    float* output = new float[static_cast<size_t>(output_size) * output_size]();
    if (right < left || bottom < top) {
        return output;
    }

    const int crop_width = right - left + 1;
    const int crop_height = bottom - top + 1;
    const float scale = static_cast<float>(content_size) /
                        static_cast<float>(max(crop_width, crop_height));
    const int resized_width = max(1, static_cast<int>(round(crop_width * scale)));
    const int resized_height = max(1, static_cast<int>(round(crop_height * scale)));
    float* resized = new float[static_cast<size_t>(resized_width) * resized_height];

    for (int y = 0; y < resized_height; y++) {
        const float source_y = (static_cast<float>(y) + 0.5F) / scale - 0.5F;
        int y0 = static_cast<int>(floor(source_y));
        int y1 = y0 + 1;
        const float fy = source_y - y0;
        y0 = clamp(y0, 0, crop_height - 1);
        y1 = clamp(y1, 0, crop_height - 1);
        for (int x = 0; x < resized_width; x++) {
            const float source_x = (static_cast<float>(x) + 0.5F) / scale - 0.5F;
            int x0 = static_cast<int>(floor(source_x));
            int x1 = x0 + 1;
            const float fx = source_x - x0;
            x0 = clamp(x0, 0, crop_width - 1);
            x1 = clamp(x1, 0, crop_width - 1);
            const float p00 = pixels[(top + y0) * width + left + x0] / 255.0F;
            const float p01 = pixels[(top + y0) * width + left + x1] / 255.0F;
            const float p10 = pixels[(top + y1) * width + left + x0] / 255.0F;
            const float p11 = pixels[(top + y1) * width + left + x1] / 255.0F;
            resized[y * resized_width + x] =
                (1.0F - fy) * ((1.0F - fx) * p00 + fx * p01) +
                fy * ((1.0F - fx) * p10 + fx * p11);
        }
    }

    const int start_x = (output_size - resized_width) / 2;
    const int start_y = (output_size - resized_height) / 2;
    for (int y = 0; y < resized_height; y++) {
        memcpy(output + (start_y + y) * output_size + start_x,
                    resized + y * resized_width, sizeof(float) * resized_width);
    }
    delete[] resized;

    float mass = 0.0F;
    float weighted_x = 0.0F;
    float weighted_y = 0.0F;
    for (int y = 0; y < output_size; y++) {
        for (int x = 0; x < output_size; x++) {
            const float value = output[y * output_size + x];
            mass += value;
            weighted_x += value * x;
            weighted_y += value * y;
        }
    }
    if (mass > 1.0e-6F) {
        const int shift_x = round((output_size - 1) * 0.5F - weighted_x / mass);
        const int shift_y = round((output_size - 1) * 0.5F - weighted_y / mass);
        float* centered = new float[static_cast<size_t>(output_size) * output_size]();
        for (int y = 0; y < output_size; y++) {
            for (int x = 0; x < output_size; x++) {
                const int destination_x = x + shift_x;
                const int destination_y = y + shift_y;
                if (destination_x >= 0 && destination_x < output_size &&
                    destination_y >= 0 && destination_y < output_size) {
                    centered[destination_y * output_size + destination_x] = output[y * output_size + x];
                }
            }
        }
        delete[] output;
        output = centered;
    }
    return output;
}

}  // namespace handwriting
