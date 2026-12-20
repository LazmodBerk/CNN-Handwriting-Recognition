#include "ConvolutionLayer.h"
#include "Architecture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace handwriting {

using namespace std;

ConvolutionLayer::ConvolutionLayer(int input_channels, int output_channels,
                                   int kernel_size, int stride, int padding,
                                   mt19937& generator)
    : input_channels_(input_channels), output_channels_(output_channels),
      kernel_size_(kernel_size), stride_(stride), padding_(padding),
      input_height_(0), input_width_(0), output_height_(0), output_width_(0),
      weights_(nullptr), biases_(nullptr), weight_gradients_(nullptr),
      bias_gradients_(nullptr), input_cache_(nullptr), output_(nullptr),
      input_gradient_(nullptr), padded_input_(nullptr), padded_gradient_(nullptr) {
    if (input_channels <= 0 || output_channels <= 0 || kernel_size <= 0 || stride <= 0) {
        throw invalid_argument("Gecersiz convolution boyutu");
    }
    const int count = weight_count();
    weights_ = new float[count];
    biases_ = new float[output_channels_]();
    weight_gradients_ = new float[count]();
    bias_gradients_ = new float[output_channels_]();

    const float standard_deviation = sqrt(2.0F /
        (input_channels_ * kernel_size_ * kernel_size_));
    normal_distribution<float> distribution(0.0F, standard_deviation);
    for (int i = 0; i < count; i++) {
        weights_[i] = distribution(generator);
    }
}

ConvolutionLayer::~ConvolutionLayer() {
    delete[] weights_;
    delete[] biases_;
    delete[] weight_gradients_;
    delete[] bias_gradients_;
    release_runtime_buffers();
}

int ConvolutionLayer::weight_count() const {
    return output_channels_ * input_channels_ * kernel_size_ * kernel_size_;
}

void ConvolutionLayer::release_runtime_buffers() {
    delete[] input_cache_;
    delete[] output_;
    delete[] input_gradient_;
    delete[] padded_input_;
    delete[] padded_gradient_;
    padded_gradient_ = nullptr;
    padded_input_ = nullptr;
    input_cache_ = nullptr;
    output_ = nullptr;
    input_gradient_ = nullptr;
}

const float* ConvolutionLayer::forward(const float* input, int input_height, int input_width) {
    if (!input || input_height <= 0 || input_width <= 0) {
        throw invalid_argument("Convolution girdisi gecersiz");
    }
    const int new_output_height = (input_height + 2 * padding_ - kernel_size_) / stride_ + 1;
    const int new_output_width = (input_width + 2 * padding_ - kernel_size_) / stride_ + 1;
    if (new_output_height <= 0 || new_output_width <= 0) {
        throw invalid_argument("Convolution cikis boyutu gecersiz");
    }
    if (input_height_ != input_height || input_width_ != input_width || !output_) {
        release_runtime_buffers();
        input_height_ = input_height;
        input_width_ = input_width;
        output_height_ = new_output_height;
        output_width_ = new_output_width;
        input_cache_ = new float[input_count()];
        output_ = new float[output_count()];
        input_gradient_ = new float[input_count()];
        padded_input_ = new float[padded_count()];
        padded_gradient_ = new float[padded_count()];
    }
    memcpy(input_cache_, input, sizeof(float) * input_count());

    forward_padded();
    return output_;
}

// Defterdeki mantik:
// 1) Girisin etrafina padding kadar fiziksel sifir eklenir.
// 2) Kernel, stride kadar kaydirilarak her konumda altta kalan giris degerleri
//    kernel agirliklariyla carpilip toplanir.
// 3) Butun giris kanallarindan gelen carpimlar tek toplamda birlesir ve bias
//    sadece bir kez eklenir.
// 4) Bu islem her filtre icin tekrarlanarak cikis feature map'leri olusur.
void ConvolutionLayer::forward_padded() {
    const int padded_height = input_height_ + 2 * padding_;
    const int padded_width = input_width_ + 2 * padding_;

    // 1) Sifirlarla dolu padded giris olustur, gercek girisi ortaya kopyala.
    fill(padded_input_, padded_input_ + padded_count(), 0.0F);
    for (int channel = 0; channel < input_channels_; channel++) {
        for (int row = 0; row < input_height_; row++) {
            const float* source = input_cache_ +
                chw_index(channel, row, 0, input_height_, input_width_);
            float* target = padded_input_ +
                chw_index(channel, row + padding_, padding_, padded_height, padded_width);
            copy(source, source + input_width_, target);
        }
    }

    // 2-4) Her filtre icin kernel padded giris uzerinde kaydirilir.
    for (int filter = 0; filter < output_channels_; filter++) {
        for (int out_row = 0; out_row < output_height_; out_row++) {
            for (int out_col = 0; out_col < output_width_; out_col++) {
                const int top = out_row * stride_;                                  // top ve left, kernelin padded girisindeki konumunu belirler
                const int left = out_col * stride_;
                float sum = 0.0F;
                for (int channel = 0; channel < input_channels_; channel++) {
                    for (int kernel_row = 0; kernel_row < kernel_size_; kernel_row++) {
                        for (int kernel_col = 0; kernel_col < kernel_size_; kernel_col++) {
                            const float value = padded_input_[chw_index(
                                channel, top + kernel_row, left + kernel_col,
                                padded_height, padded_width)];
                            const float weight = weights_[kernel_index(
                                filter, channel, kernel_row, kernel_col,
                                input_channels_, kernel_size_)];
                            sum += value * weight;
                        }
                    }
                }
                // Bias butun kanallar toplandiktan sonra yalnizca bir kez eklenir.
                output_[chw_index(filter, out_row, out_col, output_height_, output_width_)] =
                    sum + biases_[filter];
            }
        }
    }
}

float* ConvolutionLayer::backward(const float* output_gradient) {
    if (!output_gradient || !output_ || !input_cache_) {
        throw logic_error("Convolution backward icin once forward cagrilmali");
    }
    backward_padded(output_gradient);
    return input_gradient_;
}

// Forward ile ayni padded koordinatlari kullanilir:
// db += delta, dK += delta * padded_giris, d(padded_giris) += delta * K.
// Sonunda padding bolgesi atilir, ortadaki kisim giris gradyani olur.
void ConvolutionLayer::backward_padded(const float* output_gradient) {
    const int padded_height = input_height_ + 2 * padding_;
    const int padded_width = input_width_ + 2 * padding_;
    fill(padded_gradient_, padded_gradient_ + padded_count(), 0.0F);

    for (int filter = 0; filter < output_channels_; filter++) {
        for (int out_row = 0; out_row < output_height_; out_row++) {
            for (int out_col = 0; out_col < output_width_; out_col++) {
                const float delta = output_gradient[chw_index(
                    filter, out_row, out_col, output_height_, output_width_)];
                bias_gradients_[filter] += delta;
                const int top = out_row * stride_;
                const int left = out_col * stride_;
                
                for (int channel = 0; channel < input_channels_; channel++) {
                    for (int kernel_row = 0; kernel_row < kernel_size_; kernel_row++) {
                        for (int kernel_col = 0; kernel_col < kernel_size_; kernel_col++) {
                            const size_t padded_offset = chw_index(
                                channel, top + kernel_row, left + kernel_col,
                                padded_height, padded_width);
                            const size_t weight_offset = kernel_index(
                                filter, channel, kernel_row, kernel_col,
                                input_channels_, kernel_size_);
                            weight_gradients_[weight_offset] += delta * padded_input_[padded_offset];
                            padded_gradient_[padded_offset] += delta * weights_[weight_offset];
                        }
                    }
                }
            }
        }
    }

    // her bir filtre aynı çıktıya katkıda bulunduğu için filtre döngüsü dışında input kanalları için gradyanları topluyoruz.
    for (int channel = 0; channel < input_channels_; channel++) {
        for (int row = 0; row < input_height_; row++) {
            const float* source = padded_gradient_ +
                chw_index(channel, row + padding_, padding_, padded_height, padded_width);
            copy(source, source + input_width_,
                 input_gradient_ + chw_index(channel, row, 0, input_height_, input_width_));
        }
    }
}

void ConvolutionLayer::zero_grad() {
    fill(weight_gradients_, weight_gradients_ + weight_count(), 0.0F);
    fill(bias_gradients_, bias_gradients_ + output_channels_, 0.0F);
}

void ConvolutionLayer::step(float learning_rate) {
    for (int i = 0; i < weight_count(); i++) {
        weights_[i] -= learning_rate * weight_gradients_[i];
    }
    for (int i = 0; i < output_channels_; i++) {
        biases_[i] -= learning_rate * bias_gradients_[i];
    }
}

void ConvolutionLayer::copy_parameters_from(const ConvolutionLayer& other) {
    if (input_channels_ != other.input_channels_ ||
        output_channels_ != other.output_channels_ ||
        kernel_size_ != other.kernel_size_ || stride_ != other.stride_ ||
        padding_ != other.padding_) {
        throw invalid_argument("Convolution parametre boyutlari uyusmuyor");
    }
    copy(other.weights_, other.weights_ + weight_count(), weights_);
    copy(other.biases_, other.biases_ + output_channels_, biases_);
}

void ConvolutionLayer::write(ostream& stream) const {
    stream.write(reinterpret_cast<const char*>(weights_), sizeof(float) * weight_count());
    stream.write(reinterpret_cast<const char*>(biases_), sizeof(float) * output_channels_);
}

void ConvolutionLayer::read(istream& stream) {
    stream.read(reinterpret_cast<char*>(weights_), sizeof(float) * weight_count());
    stream.read(reinterpret_cast<char*>(biases_), sizeof(float) * output_channels_);
    if (!stream) {
        throw runtime_error("Convolution parametreleri okunamadi");
    }
}

}  // namespace handwriting
