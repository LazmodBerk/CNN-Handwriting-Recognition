#pragma once

#include "Architecture.h"

namespace handwriting {

class MaxPoolingLayer {
public:
    MaxPoolingLayer(int pool_size, int stride);
    ~MaxPoolingLayer();

    MaxPoolingLayer(const MaxPoolingLayer&) = delete;
    MaxPoolingLayer& operator=(const MaxPoolingLayer&) = delete;

    const float* forward(const float* girdi, const TensorShape& girdi_boyutu);
    float* backward(const float* cikti_gradyani);

    const TensorShape& cikti_boyutu() const { return cikti_boyutu_; }
    int output_count() const { return static_cast<int>(cikti_boyutu_.elements()); }

private:
    int havuz_boyutu_;
    int adim_;
    TensorShape girdi_boyutu_;
    TensorShape cikti_boyutu_;
    float* ciktilar_;
    int* maksimum_indeksleri_;
    float* girdi_gradyanlari_;

    void release_buffers();
};

}  // namespace handwriting
