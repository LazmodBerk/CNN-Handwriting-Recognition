#include "MaxPoolingLayer.h"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace handwriting {

MaxPoolingLayer::MaxPoolingLayer(int pool_size, int stride)
    : pool_size_(pool_size), stride_(stride), output_(nullptr),
      maximum_indices_(nullptr), input_gradient_(nullptr) {
    if (pool_size <= 0 || stride <= 0) {
        throw std::invalid_argument("Gecersiz pooling boyutu");
    }
}

MaxPoolingLayer::~MaxPoolingLayer() { release_buffers(); }

void MaxPoolingLayer::release_buffers() {
    delete[] output_;
    delete[] maximum_indices_;
    delete[] input_gradient_;
    output_ = nullptr;
    maximum_indices_ = nullptr;
    input_gradient_ = nullptr;
}

const float* MaxPoolingLayer::forward(const float* input, const TensorShape& input_shape) {
    if (!input || input_shape.elements() == 0) {
        throw std::invalid_argument("Pooling girdisi gecersiz");
    }
    TensorShape next(input_shape.channels,
                     (input_shape.height - pool_size_) / stride_ + 1,
                     (input_shape.width - pool_size_) / stride_ + 1);
    if (next.height <= 0 || next.width <= 0) {
        throw std::invalid_argument("Pooling cikisi gecersiz");
    }
    if (!output_ || input_shape.channels != input_shape_.channels ||
        input_shape.height != input_shape_.height || input_shape.width != input_shape_.width) {
        release_buffers();
        input_shape_ = input_shape;
        output_shape_ = next;
        output_ = new float[output_shape_.elements()];
        maximum_indices_ = new int[output_shape_.elements()];
        input_gradient_ = new float[input_shape_.elements()];
    }

    const float* input_data = input;
    float* output_data = output_;
    int* max_index_data = maximum_indices_;
    for (int c = 0; c < input_shape_.channels; c++) {
        for (int output_row = 0; output_row < output_shape_.height; output_row++) {
            for (int output_col = 0; output_col < output_shape_.width; output_col++) {
                float maximum = -FLT_MAX;
                int selected = -1;
                for (int py = 0; py < pool_size_; py++) {
                    for (int px = 0; px < pool_size_; px++) {
                        const int iy = output_row * stride_ + py;
                        const int ix = output_col * stride_ + px;
                        const int offset = static_cast<int>(chw_index(
                            c, iy, ix, input_shape_.height, input_shape_.width));
                        const float value = input_data[offset];
                        if (value > maximum) {
                            maximum = value;
                            selected = offset;
                        }
                    }
                }
                const std::size_t output_offset = chw_index(
                    c, output_row, output_col, output_shape_.height, output_shape_.width);
                output_data[output_offset] = maximum;
                max_index_data[output_offset] = selected;
            }
        }
    }
    return output_;
}

float* MaxPoolingLayer::backward(const float* output_gradient) {
    if (!output_gradient || !maximum_indices_) {
        throw std::logic_error("Pooling backward once forward ister");
    }
    std::fill(input_gradient_, input_gradient_ + input_shape_.elements(), 0.0F);
    for (std::size_t i = 0; i < output_shape_.elements(); i++) {
        const int input_index = maximum_indices_[i];
        if (input_index >= 0) {
            input_gradient_[input_index] += output_gradient[i];
        }
    }
    return input_gradient_;
}

}  // namespace handwriting
