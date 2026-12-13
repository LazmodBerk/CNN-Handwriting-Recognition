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
      input_gradient_(nullptr) {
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
    }
    memcpy(input_cache_, input, sizeof(float) * input_count());

    // Stride=1: satir pointer'lariyla hizli yol. Diger stride'lar: genel yol.
    if (stride_ == 1) {
        forward_stride_one();
    } else {
        forward_general();
    }
    return output_;
}

// Ayni evrisim toplami: bias + sum(input * kernel).
// Gecerli satir/sutun araliklari padding disindaki degerleri atlar.
void ConvolutionLayer::forward_stride_one() {
    const float* input_data = input_cache_;
    const float* kernel_data = weights_;
    const float* bias_data = biases_;
    float* output_data = output_;
    const int output_plane = output_height_ * output_width_;
    const int input_plane = input_height_ * input_width_;
    for (int output_channel = 0; output_channel < output_channels_; output_channel++) {
        float* output_plane_data = output_data +
            static_cast<size_t>(output_channel) * output_plane;
        fill(output_plane_data, output_plane_data + output_plane, bias_data[output_channel]);
        for (int input_channel = 0; input_channel < input_channels_; input_channel++) {
            const float* input_plane_data = input_data +
                static_cast<size_t>(input_channel) * input_plane;
            for (int kernel_row = 0; kernel_row < kernel_size_; kernel_row++) {
                const int oy_begin = max(0, padding_ - kernel_row);
                const int oy_end = min(output_height_, input_height_ + padding_ - kernel_row);
                for (int kernel_col = 0; kernel_col < kernel_size_; kernel_col++) {
                    const int ox_begin = max(0, padding_ - kernel_col);
                    const int ox_end = min(output_width_, input_width_ + padding_ - kernel_col);
                    const float weight = kernel_data[kernel_index(
                        output_channel, input_channel, kernel_row, kernel_col, input_channels_, kernel_size_)];
                    for (int output_row_index = oy_begin; output_row_index < oy_end; output_row_index++) {
                        const int input_y = output_row_index + kernel_row - padding_;
                        const float* input_row = input_plane_data +
                            static_cast<size_t>(input_y) * input_width_ + ox_begin + kernel_col - padding_;
                        float* output_row = output_plane_data +
                            static_cast<size_t>(output_row_index) * output_width_ + ox_begin;
                        const int width = ox_end - ox_begin;
                        for (int x = 0; x < width; x++) {
                            output_row[x] += input_row[x] * weight;
                        }
                    }
                }
            }
        }
    }
}

// Defterdeki kayan pencere: cikis konumu -> giris kanali -> kernel konumu.
void ConvolutionLayer::forward_general() {
    const float* input_data = input_cache_;
    const float* kernel_data = weights_;
    const float* bias_data = biases_;
    float* output_data = output_;
    for (int output_channel = 0; output_channel < output_channels_; output_channel++) {
        for (int output_row_index = 0; output_row_index < output_height_; output_row_index++) {
            for (int output_col_index = 0; output_col_index < output_width_; output_col_index++) {
                float sum = bias_data[output_channel];
                for (int input_channel = 0; input_channel < input_channels_; input_channel++) {
                    for (int kernel_row = 0; kernel_row < kernel_size_; kernel_row++) {
                        const int input_y = output_row_index * stride_ + kernel_row - padding_;
                        if (input_y < 0 || input_y >= input_height_) {
                            continue;
                        }
                        for (int kernel_col = 0; kernel_col < kernel_size_; kernel_col++) {
                            const int input_x = output_col_index * stride_ + kernel_col - padding_;
                            if (input_x < 0 || input_x >= input_width_) {
                                continue;
                            }
                            const size_t input_offset = chw_index(input_channel, input_y, input_x, input_height_, input_width_);
                            const size_t weight_offset = kernel_index(
                                output_channel, input_channel, kernel_row, kernel_col, input_channels_, kernel_size_);
                            sum += input_data[input_offset] * kernel_data[weight_offset];
                        }
                    }
                }
                const size_t output_offset = chw_index(
                    output_channel, output_row_index, output_col_index, output_height_, output_width_);
                output_data[output_offset] = sum;
            }
        }
    }
}

float* ConvolutionLayer::backward(const float* output_gradient) {
    if (!output_gradient || !output_ || !input_cache_) {
        throw logic_error("Convolution backward icin once forward cagrilmali");
    }
    fill(input_gradient_, input_gradient_ + input_count(), 0.0F);
    // Giris gradyani sifirlandi; agirlik/bias gradyanlari zero_grad ile sifirlanir.
    if (stride_ == 1) {
        backward_stride_one(output_gradient);
    } else {
        backward_general(output_gradient);
    }
    return input_gradient_;
}

// Hizli yol: db = sum(delta), dK += delta * X, dX += delta * K.
void ConvolutionLayer::backward_stride_one(const float* output_gradient) {
    const float* upstream = output_gradient;
    const float* cached_input = input_cache_;
    const float* kernel_data = weights_;
    float* kernel_gradient = weight_gradients_;
    float* bias_gradient = bias_gradients_;
    float* input_gradient = input_gradient_;
    const int output_plane = output_height_ * output_width_;
    const int input_plane = input_height_ * input_width_;
    for (int output_channel = 0; output_channel < output_channels_; output_channel++) {
        const float* upstream_plane = upstream +
            static_cast<size_t>(output_channel) * output_plane;
        float bias_sum = 0.0F;
        for (int i = 0; i < output_plane; i++) {
            bias_sum += upstream_plane[i];
        }
        bias_gradient[output_channel] += bias_sum;
        for (int input_channel = 0; input_channel < input_channels_; input_channel++) {
            const float* input_plane_data = cached_input +
                static_cast<size_t>(input_channel) * input_plane;
            float* input_gradient_plane = input_gradient +
                static_cast<size_t>(input_channel) * input_plane;
            for (int kernel_row = 0; kernel_row < kernel_size_; kernel_row++) {
                const int oy_begin = max(0, padding_ - kernel_row);
                const int oy_end = min(output_height_, input_height_ + padding_ - kernel_row);
                for (int kernel_col = 0; kernel_col < kernel_size_; kernel_col++) {
                    const int ox_begin = max(0, padding_ - kernel_col);
                    const int ox_end = min(output_width_, input_width_ + padding_ - kernel_col);
                    const size_t weight_offset = kernel_index(
                        output_channel, input_channel, kernel_row, kernel_col, input_channels_, kernel_size_);
                    const float weight = kernel_data[weight_offset];
                    float weight_sum = 0.0F;
                    for (int output_row_index = oy_begin; output_row_index < oy_end; output_row_index++) {
                        const int input_y = output_row_index + kernel_row - padding_;
                        const float* upstream_row = upstream_plane +
                            static_cast<size_t>(output_row_index) * output_width_ + ox_begin;
                        const float* input_row = input_plane_data +
                            static_cast<size_t>(input_y) * input_width_ + ox_begin + kernel_col - padding_;
                        float* input_gradient_row = input_gradient_plane +
                            static_cast<size_t>(input_y) * input_width_ + ox_begin + kernel_col - padding_;
                        const int width = ox_end - ox_begin;
                        for (int x = 0; x < width; x++) {
                            const float delta = upstream_row[x];
                            weight_sum += delta * input_row[x];
                            input_gradient_row[x] += delta * weight;
                        }
                    }
                    kernel_gradient[weight_offset] += weight_sum;
                }
            }
        }
    }
}

// Genel yol: forward'daki ayni indeksleri kullanarak zincir kuralini uygula.
void ConvolutionLayer::backward_general(const float* output_gradient) {
    const float* upstream = output_gradient;
    const float* cached_input = input_cache_;
    const float* kernel_data = weights_;
    float* kernel_gradient = weight_gradients_;
    float* bias_gradient = bias_gradients_;
    float* input_gradient = input_gradient_;
    for (int output_channel = 0; output_channel < output_channels_; output_channel++) {
        for (int output_row_index = 0; output_row_index < output_height_; output_row_index++) {
            for (int output_col_index = 0; output_col_index < output_width_; output_col_index++) {
                const size_t output_offset = chw_index(
                    output_channel, output_row_index, output_col_index, output_height_, output_width_);
                const float delta = upstream[output_offset];
                bias_gradient[output_channel] += delta;

                for (int input_channel = 0; input_channel < input_channels_; input_channel++) {
                    for (int kernel_row = 0; kernel_row < kernel_size_; kernel_row++) {
                        const int input_y = output_row_index * stride_ + kernel_row - padding_;
                        if (input_y < 0 || input_y >= input_height_) {
                            continue;
                        }
                        for (int kernel_col = 0; kernel_col < kernel_size_; kernel_col++) {
                            const int input_x = output_col_index * stride_ + kernel_col - padding_;
                            if (input_x < 0 || input_x >= input_width_) {
                                continue;
                            }
                            const size_t input_offset = chw_index(input_channel, input_y, input_x, input_height_, input_width_);
                            const size_t weight_offset = kernel_index(
                                output_channel, input_channel, kernel_row, kernel_col, input_channels_, kernel_size_);
                            kernel_gradient[weight_offset] +=
                                delta * cached_input[input_offset];
                            // Bu toplama, tam convolution geri yayilimini (180 derece donuk
                            // kernel etkisini) forward indekslerinin ters eslemesiyle gerceklestirir.
                            input_gradient[input_offset] +=
                                delta * kernel_data[weight_offset];
                        }
                    }
                }
            }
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
