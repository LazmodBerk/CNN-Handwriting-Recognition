#include "ReLULayer.h"

#include <stdexcept>

namespace handwriting {

using namespace std;

ReLULayer::ReLULayer()
    : count_(0), output_(nullptr), input_gradient_(nullptr) {}

ReLULayer::~ReLULayer() {
    delete[] output_;
    delete[] input_gradient_;
}

void ReLULayer::resize(int count) {
    if (count == count_ && output_ && input_gradient_) {
        return;
    }
    float* next_output = new float[count];
    float* next_input_gradient = nullptr;
    try {
        next_input_gradient = new float[count];
    } catch (...) {
        delete[] next_output;
        throw;
    }
    delete[] output_;
    delete[] input_gradient_;
    output_ = next_output;
    input_gradient_ = next_input_gradient;
    count_ = count;
}

const float* ReLULayer::forward(const float* input, int count) {
    if (!input || count <= 0) {
        throw invalid_argument("ReLU girdisi gecersiz");
    }
    resize(count);
    for (int i = 0; i < count_; i++) {
        if (input[i] > 0.0F) {
            output_[i] = input[i];
        } else {
            output_[i] = 0.0F;
        }
    }
    return output_;
}

float* ReLULayer::backward(const float* output_gradient) {
    if (!output_gradient || !output_) {
        throw logic_error("ReLU backward icin once forward cagrilmali");
    }
    for (int i = 0; i < count_; i++) {
        if (output_[i] > 0.0F) {
            input_gradient_[i] = output_gradient[i];
        } else {
            input_gradient_[i] = 0.0F;
        }
    }
    return input_gradient_;
}

}  // namespace handwriting
