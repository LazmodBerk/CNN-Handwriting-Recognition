#include "FullyConnectedLayer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace handwriting {

FullyConnectedLayer::FullyConnectedLayer(int input_size, int output_size,
                                         bool use_relu, std::mt19937& generator)
    : input_size_(input_size), output_size_(output_size), use_relu_(use_relu),
      weights_(nullptr), biases_(nullptr), weight_gradients_(nullptr),
      bias_gradients_(nullptr), input_cache_(nullptr), output_(nullptr),
      input_gradient_(nullptr) {
    if (input_size <= 0 || output_size <= 0) {
        throw std::invalid_argument("FC boyutu gecersiz");
    }
    weights_ = new float[weight_count()];
    biases_ = new float[output_size_]();
    weight_gradients_ = new float[weight_count()]();
    bias_gradients_ = new float[output_size_]();
    input_cache_ = new float[input_size_];
    output_ = new float[output_size_];
    input_gradient_ = new float[input_size_];

    const float standard_deviation = std::sqrt(2.0F / (input_size_));
    std::normal_distribution<float> distribution(0.0F, standard_deviation);
    for (int i = 0; i < weight_count(); i++) {
        weights_[i] = distribution(generator);
    }
}

FullyConnectedLayer::~FullyConnectedLayer() {
    delete[] weights_;
    delete[] biases_;
    delete[] weight_gradients_;
    delete[] bias_gradients_;
    delete[] input_cache_;
    delete[] output_;
    delete[] input_gradient_;
}

const float* FullyConnectedLayer::forward(const float* input) {
    if (!input) {
        throw std::invalid_argument("FC girdisi null");
    }
    std::memcpy(input_cache_, input, sizeof(float) * input_size_);
    // Her cikis noronu icin bias ile basla, tum girdileri topla.
    for (int output_neuron = 0; output_neuron < output_size_; output_neuron++) {
        float sum = biases_[output_neuron];
        const std::size_t row_offset = std::size_t(output_neuron) * input_size_;
        for (int i = 0; i < input_size_; i++) {
            sum += weights_[row_offset + i] * input_cache_[i];
        }
        if (use_relu_ && sum < 0.0F) {
            sum = 0.0F;
        }
        output_[output_neuron] = sum;
    }
    return output_;
}

float* FullyConnectedLayer::backward(const float* output_gradient) {
    if (!output_gradient) {
        throw std::invalid_argument("FC gradient null");
    }
    std::fill(input_gradient_, input_gradient_ + input_size_, 0.0F);
    for (int output_neuron = 0; output_neuron < output_size_; output_neuron++) {
        float delta = output_gradient[output_neuron];
        if (use_relu_ && output_[output_neuron] <= 0.0F) {
            delta = 0.0F;
        }
        bias_gradients_[output_neuron] += delta;
        const std::size_t row_offset = static_cast<std::size_t>(output_neuron) * input_size_;
        for (int i = 0; i < input_size_; i++) {
            weight_gradients_[row_offset + i] += delta * input_cache_[i];
            input_gradient_[i] += delta * weights_[row_offset + i];
        }
    }
    return input_gradient_;
}

void FullyConnectedLayer::zero_grad() {
    std::fill(weight_gradients_, weight_gradients_ + weight_count(), 0.0F);
    std::fill(bias_gradients_, bias_gradients_ + output_size_, 0.0F);
}

void FullyConnectedLayer::step(float learning_rate, int batch_size) {
    if (batch_size <= 0) {
        throw std::invalid_argument("Batch size sifirdan buyuk olmali");
    }
    const float scale = learning_rate / (batch_size);
    for (int i = 0; i < weight_count(); i++) {
        weights_[i] -= scale * weight_gradients_[i];
    }
    for (int i = 0; i < output_size_; i++) {
        biases_[i] -= scale * bias_gradients_[i];
    }
}

void FullyConnectedLayer::copy_parameters_from(const FullyConnectedLayer& other) {
    if (input_size_ != other.input_size_ || output_size_ != other.output_size_ ||
        use_relu_ != other.use_relu_) {
        throw std::invalid_argument("FC parametre boyutlari uyusmuyor");
    }
    std::copy(other.weights_, other.weights_ + weight_count(), weights_);
    std::copy(other.biases_, other.biases_ + output_size_, biases_);
}

void FullyConnectedLayer::add_gradients_from(const FullyConnectedLayer& other) {
    if (input_size_ != other.input_size_ || output_size_ != other.output_size_) {
        throw std::invalid_argument("FC gradient boyutlari uyusmuyor");
    }
    for (int i = 0; i < weight_count(); i++) {
        weight_gradients_[i] += other.weight_gradients_[i];
    }
    for (int i = 0; i < output_size_; i++) {
        bias_gradients_[i] += other.bias_gradients_[i];
    }
}

void FullyConnectedLayer::write(std::ostream& stream) const {
    stream.write(reinterpret_cast<const char*>(weights_), sizeof(float) * weight_count());
    stream.write(reinterpret_cast<const char*>(biases_), sizeof(float) * output_size_);
}

void FullyConnectedLayer::read(std::istream& stream) {
    stream.read(reinterpret_cast<char*>(weights_), sizeof(float) * weight_count());
    stream.read(reinterpret_cast<char*>(biases_), sizeof(float) * output_size_);
    if (!stream) {
        throw std::runtime_error("FC parametreleri okunamadi");
    }
}

}  // namespace handwriting
