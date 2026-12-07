#pragma once

#include <cstddef>

namespace handwriting {

struct TensorShape {
    int channels;
    int height;
    int width;

    TensorShape(int c = 0, int h = 0, int w = 0) : channels(c), height(h), width(w) {}
    std::size_t elements() const {
        return static_cast<std::size_t>(channels) * height * width;
    }
};

inline std::size_t chw_index(int channel, int row, int col, int height, int width) {
    return static_cast<std::size_t>((channel * height + row) * width + col);
}

inline std::size_t kernel_index(int out_channel, int in_channel, int kernel_row,
                                int kernel_col, int in_channels, int kernel_size) {
    return static_cast<std::size_t>(
        ((out_channel * in_channels + in_channel) * kernel_size + kernel_row) *
            kernel_size + kernel_col);
}

struct Architecture {
    int input_channels;
    int input_height;
    int input_width;
    int conv1_filters;
    int conv2_filters;
    int conv3_filters;
    int kernel_size;
    int conv_stride;
    int conv_padding;
    int pool_size;
    int pool_stride;
    int fully_connected_layer_count;  // Output katmani dahil: 2 veya 3.
    int fc1_neurons;
    int fc2_neurons;
    int output_classes;
    bool separate_output_heads;  // Ortak govde + 10 rakam ve 26 harf basligi.

    Architecture();
};

}  // namespace handwriting
