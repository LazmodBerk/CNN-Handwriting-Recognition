#pragma once

#include "Architecture.h"

namespace handwriting {

class MaxPoolingLayer {
public:
    MaxPoolingLayer(int pool_size, int stride);
    ~MaxPoolingLayer();

    MaxPoolingLayer(const MaxPoolingLayer&) = delete;
    MaxPoolingLayer& operator=(const MaxPoolingLayer&) = delete;

    const float* forward(const float* input, const TensorShape& input_shape);
    float* backward(const float* output_gradient);

    const TensorShape& output_shape() const { return output_shape_; }
    // Son forward() sonucu; yalnizca gorsellestirme icin salt-okunur.
    const float* output() const { return output_; }
    int output_count() const { return static_cast<int>(output_shape_.elements()); }

private:
    int pool_size_;
    int stride_;
    TensorShape input_shape_;
    TensorShape output_shape_;
    float* output_;
    int* maximum_indices_;
    float* input_gradient_;

    void release_buffers();
};

}  // namespace handwriting
