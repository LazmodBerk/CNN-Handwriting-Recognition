#pragma once

#include <iosfwd>
#include <random>

namespace handwriting {

using std::istream;
using std::mt19937;
using std::ostream;

class FullyConnectedLayer {
public:
    FullyConnectedLayer(int input_size, int output_size, bool use_relu,
                        mt19937& generator);
    ~FullyConnectedLayer();

    FullyConnectedLayer(const FullyConnectedLayer&) = delete;
    FullyConnectedLayer& operator=(const FullyConnectedLayer&) = delete;

    const float* forward(const float* input);
    float* backward(const float* output_gradient);
    void zero_grad();
    void step(float learning_rate, int batch_size);
    void copy_parameters_from(const FullyConnectedLayer& other);
    void add_gradients_from(const FullyConnectedLayer& other);

    int input_size() const { return input_size_; }
    int output_size() const { return output_size_; }
    bool uses_relu() const { return use_relu_; }
    int weight_count() const { return input_size_ * output_size_; }

    float* weights() { return weights_; }
    float* biases() { return biases_; }
    const float* weights() const { return weights_; }
    const float* biases() const { return biases_; }
    const float* weight_gradients() const { return weight_gradients_; }

    void write(ostream& stream) const;
    void read(istream& stream);

private:
    int input_size_;
    int output_size_;
    bool use_relu_;
    float* weights_;
    float* biases_;
    float* weight_gradients_;
    float* bias_gradients_;
    float* input_cache_;
    float* output_;
    float* input_gradient_;
};

}  // namespace handwriting
