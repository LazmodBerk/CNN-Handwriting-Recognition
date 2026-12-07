#include "ConvolutionLayer.h"
#include "Architecture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace handwriting {

ConvolutionLayer::ConvolutionLayer(int input_channels, int output_channels,
                                   int kernel_size, int stride, int padding,
                                   std::mt19937& generator)
    : input_channels_(input_channels), output_channels_(output_channels),
      kernel_size_(kernel_size), stride_(stride), padding_(padding),
      input_height_(0), input_width_(0), output_height_(0), output_width_(0),
      weights_(nullptr), biases_(nullptr), weight_gradients_(nullptr),
      bias_gradients_(nullptr), input_cache_(nullptr), output_(nullptr),
      input_gradient_(nullptr) {
    if (input_channels <= 0 || output_channels <= 0 || kernel_size <= 0 || stride <= 0) {
        throw std::invalid_argument("Gecersiz convolution boyutu");
    }
    const int count = weight_count();
    weights_ = new float[count];
    biases_ = new float[output_channels_]();
    weight_gradients_ = new float[count]();
    bias_gradients_ = new float[output_channels_]();

    const float standard_deviation = std::sqrt(2.0F /
        static_cast<float>(input_channels_ * kernel_size_ * kernel_size_));
    std::normal_distribution<float> distribution(0.0F, standard_deviation);
    float* weight = weights_;
    for (int i = 0; i < count; ++i, ++weight) *weight = distribution(generator);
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
        throw std::invalid_argument("Convolution girdisi gecersiz");
    }
    const int new_output_height = (input_height + 2 * padding_ - kernel_size_) / stride_ + 1;
    const int new_output_width = (input_width + 2 * padding_ - kernel_size_) / stride_ + 1;
    if (new_output_height <= 0 || new_output_width <= 0) {
        throw std::invalid_argument("Convolution cikis boyutu gecersiz");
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
    std::memcpy(input_cache_, input, sizeof(float) * input_count());

    const float* input_data = input_cache_;
    const float* kernel_data = weights_;
    const float* bias_data = biases_;
    float* output_data = output_;
    if (stride_ == 1) {
        const int output_plane = output_height_ * output_width_;
        const int input_plane = input_height_ * input_width_;
        for (int oc = 0; oc < output_channels_; ++oc) {
            float* output_plane_data = output_data +
                static_cast<std::size_t>(oc) * output_plane;
            std::fill(output_plane_data, output_plane_data + output_plane, bias_data[oc]);
            for (int ic = 0; ic < input_channels_; ++ic) {
                const float* input_plane_data = input_data +
                    static_cast<std::size_t>(ic) * input_plane;
                for (int ky = 0; ky < kernel_size_; ++ky) {
                    const int oy_begin = std::max(0, padding_ - ky);
                    const int oy_end = std::min(output_height_, input_height_ + padding_ - ky);
                    for (int kx = 0; kx < kernel_size_; ++kx) {
                        const int ox_begin = std::max(0, padding_ - kx);
                        const int ox_end = std::min(output_width_, input_width_ + padding_ - kx);
                        const float weight = kernel_data[kernel_index(
                            oc, ic, ky, kx, input_channels_, kernel_size_)];
                        for (int oy = oy_begin; oy < oy_end; ++oy) {
                            const int iy = oy + ky - padding_;
                            const float* input_row = input_plane_data +
                                static_cast<std::size_t>(iy) * input_width_ + ox_begin + kx - padding_;
                            float* output_row = output_plane_data +
                                static_cast<std::size_t>(oy) * output_width_ + ox_begin;
                            const int width = ox_end - ox_begin;
                            for (int x = 0; x < width; ++x) {
                                output_row[x] += input_row[x] * weight;
                            }
                        }
                    }
                }
            }
        }
        return output_;
    }
    for (int oc = 0; oc < output_channels_; ++oc) {
        for (int oy = 0; oy < output_height_; ++oy) {
            for (int ox = 0; ox < output_width_; ++ox) {
                float sum = *(bias_data + oc);
                for (int ic = 0; ic < input_channels_; ++ic) {
                    for (int ky = 0; ky < kernel_size_; ++ky) {
                        const int iy = oy * stride_ + ky - padding_;
                        if (iy < 0 || iy >= input_height_) continue;
                        for (int kx = 0; kx < kernel_size_; ++kx) {
                            const int ix = ox * stride_ + kx - padding_;
                            if (ix < 0 || ix >= input_width_) continue;
                            const std::size_t input_offset = chw_index(ic, iy, ix, input_height_, input_width_);
                            const std::size_t weight_offset = kernel_index(
                                oc, ic, ky, kx, input_channels_, kernel_size_);
                            sum += *(input_data + input_offset) * *(kernel_data + weight_offset);
                        }
                    }
                }
                const std::size_t output_offset = chw_index(
                    oc, oy, ox, output_height_, output_width_);
                *(output_data + output_offset) = sum;
            }
        }
    }
    return output_;
}

float* ConvolutionLayer::backward(const float* output_gradient) {
    if (!output_gradient || !output_ || !input_cache_) {
        throw std::logic_error("Convolution backward icin once forward cagrilmali");
    }
    std::fill(input_gradient_, input_gradient_ + input_count(), 0.0F);
    const float* upstream = output_gradient;
    const float* cached_input = input_cache_;
    const float* kernel_data = weights_;
    float* kernel_gradient = weight_gradients_;
    float* bias_gradient = bias_gradients_;
    float* input_gradient = input_gradient_;

    if (stride_ == 1) {
        const int output_plane = output_height_ * output_width_;
        const int input_plane = input_height_ * input_width_;
        for (int oc = 0; oc < output_channels_; ++oc) {
            const float* upstream_plane = upstream +
                static_cast<std::size_t>(oc) * output_plane;
            float bias_sum = 0.0F;
            for (int i = 0; i < output_plane; ++i) bias_sum += upstream_plane[i];
            bias_gradient[oc] += bias_sum;
            for (int ic = 0; ic < input_channels_; ++ic) {
                const float* input_plane_data = cached_input +
                    static_cast<std::size_t>(ic) * input_plane;
                float* input_gradient_plane = input_gradient +
                    static_cast<std::size_t>(ic) * input_plane;
                for (int ky = 0; ky < kernel_size_; ++ky) {
                    const int oy_begin = std::max(0, padding_ - ky);
                    const int oy_end = std::min(output_height_, input_height_ + padding_ - ky);
                    for (int kx = 0; kx < kernel_size_; ++kx) {
                        const int ox_begin = std::max(0, padding_ - kx);
                        const int ox_end = std::min(output_width_, input_width_ + padding_ - kx);
                        const std::size_t weight_offset = kernel_index(
                            oc, ic, ky, kx, input_channels_, kernel_size_);
                        const float weight = kernel_data[weight_offset];
                        float weight_sum = 0.0F;
                        for (int oy = oy_begin; oy < oy_end; ++oy) {
                            const int iy = oy + ky - padding_;
                            const float* upstream_row = upstream_plane +
                                static_cast<std::size_t>(oy) * output_width_ + ox_begin;
                            const float* input_row = input_plane_data +
                                static_cast<std::size_t>(iy) * input_width_ + ox_begin + kx - padding_;
                            float* input_gradient_row = input_gradient_plane +
                                static_cast<std::size_t>(iy) * input_width_ + ox_begin + kx - padding_;
                            const int width = ox_end - ox_begin;
                            for (int x = 0; x < width; ++x) {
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
        return input_gradient_;
    }

    for (int oc = 0; oc < output_channels_; ++oc) {
        for (int oy = 0; oy < output_height_; ++oy) {
            for (int ox = 0; ox < output_width_; ++ox) {
                const std::size_t output_offset = chw_index(
                    oc, oy, ox, output_height_, output_width_);
                const float delta = *(upstream + output_offset);
                *(bias_gradient + oc) += delta;

                for (int ic = 0; ic < input_channels_; ++ic) {
                    for (int ky = 0; ky < kernel_size_; ++ky) {
                        const int iy = oy * stride_ + ky - padding_;
                        if (iy < 0 || iy >= input_height_) continue;
                        for (int kx = 0; kx < kernel_size_; ++kx) {
                            const int ix = ox * stride_ + kx - padding_;
                            if (ix < 0 || ix >= input_width_) continue;
                            const std::size_t input_offset = chw_index(ic, iy, ix, input_height_, input_width_);
                            const std::size_t weight_offset = kernel_index(
                                oc, ic, ky, kx, input_channels_, kernel_size_);
                            *(kernel_gradient + weight_offset) +=
                                delta * *(cached_input + input_offset);
                            // Bu toplama, tam convolution geri yayilimini (180 derece donuk
                            // kernel etkisini) forward indekslerinin ters eslemesiyle gerceklestirir.
                            *(input_gradient + input_offset) +=
                                delta * *(kernel_data + weight_offset);
                        }
                    }
                }
            }
        }
    }
    return input_gradient_;
}

void ConvolutionLayer::zero_grad() {
    std::fill(weight_gradients_, weight_gradients_ + weight_count(), 0.0F);
    std::fill(bias_gradients_, bias_gradients_ + output_channels_, 0.0F);
}

void ConvolutionLayer::step(float learning_rate, int batch_size) {
    if (batch_size <= 0) throw std::invalid_argument("Batch size sifirdan buyuk olmali");
    const float scale = learning_rate / static_cast<float>(batch_size);
    for (int i = 0; i < weight_count(); ++i) weights_[i] -= scale * weight_gradients_[i];
    for (int i = 0; i < output_channels_; ++i) biases_[i] -= scale * bias_gradients_[i];
}

void ConvolutionLayer::copy_parameters_from(const ConvolutionLayer& other) {
    if (input_channels_ != other.input_channels_ ||
        output_channels_ != other.output_channels_ ||
        kernel_size_ != other.kernel_size_ || stride_ != other.stride_ ||
        padding_ != other.padding_) {
        throw std::invalid_argument("Convolution parametre boyutlari uyusmuyor");
    }
    std::copy(other.weights_, other.weights_ + weight_count(), weights_);
    std::copy(other.biases_, other.biases_ + output_channels_, biases_);
}

void ConvolutionLayer::add_gradients_from(const ConvolutionLayer& other) {
    if (input_channels_ != other.input_channels_ ||
        output_channels_ != other.output_channels_ ||
        kernel_size_ != other.kernel_size_) {
        throw std::invalid_argument("Convolution gradient boyutlari uyusmuyor");
    }
    for (int i = 0; i < weight_count(); ++i) {
        weight_gradients_[i] += other.weight_gradients_[i];
    }
    for (int i = 0; i < output_channels_; ++i) {
        bias_gradients_[i] += other.bias_gradients_[i];
    }
}

void ConvolutionLayer::write(std::ostream& stream) const {
    stream.write(reinterpret_cast<const char*>(weights_), sizeof(float) * weight_count());
    stream.write(reinterpret_cast<const char*>(biases_), sizeof(float) * output_channels_);
}

void ConvolutionLayer::read(std::istream& stream) {
    stream.read(reinterpret_cast<char*>(weights_), sizeof(float) * weight_count());
    stream.read(reinterpret_cast<char*>(biases_), sizeof(float) * output_channels_);
    if (!stream) throw std::runtime_error("Convolution parametreleri okunamadi");
}

}  // namespace handwriting
