#pragma once

#include <cstddef>
#include <iosfwd>
#include <random>

namespace handwriting {

using std::istream;
using std::mt19937;
using std::ostream;

class ConvolutionLayer {
public:
    ConvolutionLayer(int input_channels, int output_channels, int kernel_size,
                     int stride, int padding, mt19937& generator);
    ~ConvolutionLayer();

    ConvolutionLayer(const ConvolutionLayer&) = delete;
    ConvolutionLayer& operator=(const ConvolutionLayer&) = delete;

    const float* forward(const float* input, int input_height, int input_width);
    float* backward(const float* output_gradient);
    void zero_grad();
    void step(float learning_rate);
    void copy_parameters_from(const ConvolutionLayer& other);

    int input_channels() const { return input_channels_; }
    int output_channels() const { return output_channels_; }
    int output_height() const { return output_height_; }
    int output_width() const { return output_width_; }
    int output_count() const { return output_channels_ * output_height_ * output_width_; }
    int input_count() const { return input_channels_ * input_height_ * input_width_; }
    int weight_count() const;
    int kernel_size() const { return kernel_size_; }
    int stride() const { return stride_; }
    int padding() const { return padding_; }

    float* weights() { return weights_; }
    float* biases() { return biases_; }
    const float* weights() const { return weights_; }
    const float* biases() const { return biases_; }
    const float* weight_gradients() const { return weight_gradients_; }
    // Son forward() sonucu (ReLU oncesi); yalnizca gorsellestirme icin salt-okunur.
    const float* output() const { return output_; }

    void write(ostream& stream) const;
    void read(istream& stream);

private:
    int input_channels_;
    int output_channels_;
    int kernel_size_;
    int stride_;
    int padding_;
    int input_height_;
    int input_width_;
    int output_height_;
    int output_width_;

    float* weights_;
    float* biases_;
    float* weight_gradients_;
    float* bias_gradients_;
    float* input_cache_;
    float* output_;
    float* input_gradient_;
    float* padded_input_;
    float* padded_gradient_;

    void release_runtime_buffers();
    void forward_padded();
    int padded_count() const {
        return input_channels_ * (input_height_ + 2 * padding_) * (input_width_ + 2 * padding_);
    }
    void backward_padded(const float* output_gradient);
};

}  // namespace handwriting
