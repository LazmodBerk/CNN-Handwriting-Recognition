#include "FullyConnectedLayer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace handwriting {

using namespace std;

namespace {

// f(net) = 1 / (1 + exp(-net)); negatif net icin tasmasiz esdeger ifade.
float sigmoid(float net) {
    if (net >= 0.0F) {
        return 1.0F / (1.0F + exp(-net));
    }
    const float e = exp(net);
    return e / (1.0F + e);
}

}  // namespace

FullyConnectedLayer::FullyConnectedLayer(int input_size, int output_size,
                                         bool use_sigmoid, mt19937& generator)
    : input_size_(input_size), output_size_(output_size), use_sigmoid_(use_sigmoid),
      weights_(nullptr), biases_(nullptr), weight_gradients_(nullptr),
      bias_gradients_(nullptr), input_cache_(nullptr), output_(nullptr),
      input_gradient_(nullptr) {
    if (input_size <= 0 || output_size <= 0) {
        throw invalid_argument("FC boyutu gecersiz");
    }
    weights_ = new float[weight_count()];
    biases_ = new float[output_size_]();
    weight_gradients_ = new float[weight_count()]();
    bias_gradients_ = new float[output_size_]();
    input_cache_ = new float[input_size_];
    output_ = new float[output_size_];
    input_gradient_ = new float[input_size_];

    const float standard_deviation = use_sigmoid_
        ? sqrt(2.0F / (float(input_size_) + output_size_))
        : sqrt(2.0F / input_size_);
    normal_distribution<float> distribution(0.0F, standard_deviation);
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
        throw invalid_argument("FC girdisi null");
    }
    memcpy(input_cache_, input, sizeof(float) * input_size_);
    // Her cikis noronu icin bias ile basla, tum girdileri topla.
    for (int output_neuron = 0; output_neuron < output_size_; output_neuron++) {
        // net = b + sum(w_i * x_i)
        float net = biases_[output_neuron];
        const size_t row_offset = size_t(output_neuron) * input_size_;
        for (int i = 0; i < input_size_; i++) {
            net += weights_[row_offset + i] * input_cache_[i];
        }
        if (use_sigmoid_) {
            output_[output_neuron] = sigmoid(net);
        } else {
            output_[output_neuron] = net;
        }
    }
    return output_;
}

float* FullyConnectedLayer::backward(const float* output_gradient) {
    if (!output_gradient) {
        throw invalid_argument("FC gradient null");
    }
    fill(input_gradient_, input_gradient_ + input_size_, 0.0F);
    for (int output_neuron = 0; output_neuron < output_size_; output_neuron++) {
        // dE/dnet = dE/do * o * (1-o)
        float delta = output_gradient[output_neuron];
        if (use_sigmoid_) {
            const float o = output_[output_neuron];
            delta *= o * (1.0F - o);
        }
        bias_gradients_[output_neuron] += delta;
        const size_t row_offset = static_cast<size_t>(output_neuron) * input_size_;
        for (int i = 0; i < input_size_; i++) {
            weight_gradients_[row_offset + i] += delta * input_cache_[i];
            input_gradient_[i] += delta * weights_[row_offset + i];
        }
    }
    return input_gradient_;
}

void FullyConnectedLayer::zero_grad() {
    fill(weight_gradients_, weight_gradients_ + weight_count(), 0.0F);
    fill(bias_gradients_, bias_gradients_ + output_size_, 0.0F);
}

void FullyConnectedLayer::step(float learning_rate) {
    for (int i = 0; i < weight_count(); i++) {
        weights_[i] -= learning_rate * weight_gradients_[i];
    }
    for (int i = 0; i < output_size_; i++) {
        biases_[i] -= learning_rate * bias_gradients_[i];
    }
}

void FullyConnectedLayer::copy_parameters_from(const FullyConnectedLayer& other) {
    if (input_size_ != other.input_size_ || output_size_ != other.output_size_ ||
        use_sigmoid_ != other.use_sigmoid_) {
        throw invalid_argument("FC parametre boyutlari uyusmuyor");
    }
    copy(other.weights_, other.weights_ + weight_count(), weights_);
    copy(other.biases_, other.biases_ + output_size_, biases_);
}

void FullyConnectedLayer::write(ostream& stream) const {
    stream.write(reinterpret_cast<const char*>(weights_), sizeof(float) * weight_count());
    stream.write(reinterpret_cast<const char*>(biases_), sizeof(float) * output_size_);
}

void FullyConnectedLayer::read(istream& stream) {
    stream.read(reinterpret_cast<char*>(weights_), sizeof(float) * weight_count());
    stream.read(reinterpret_cast<char*>(biases_), sizeof(float) * output_size_);
    if (!stream) {
        throw runtime_error("FC parametreleri okunamadi");
    }
}

}  // namespace handwriting
