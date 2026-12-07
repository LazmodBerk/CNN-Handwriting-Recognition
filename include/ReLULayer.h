#pragma once

namespace handwriting {

class ReLULayer {
public:
    ReLULayer();
    ~ReLULayer();

    ReLULayer(const ReLULayer&) = delete;
    ReLULayer& operator=(const ReLULayer&) = delete;

    const float* forward(const float* input, int count);
    float* backward(const float* output_gradient);

    int count() const { return count_; }
    const float* output() const { return output_; }

private:
    int count_;
    float* output_;
    float* input_gradient_;

    void resize(int count);
};

}  // namespace handwriting
