#pragma once

#include <cstddef>
#include <iosfwd>
#include <random>

namespace handwriting {

class ConvolutionLayer {
public:
    ConvolutionLayer(int input_channels, int output_channels, int kernel_size,
                     int stride, int padding, std::mt19937& uretec);
    ~ConvolutionLayer();

    ConvolutionLayer(const ConvolutionLayer&) = delete;
    ConvolutionLayer& operator=(const ConvolutionLayer&) = delete;

    const float* forward(const float* girdi, int input_height, int input_width);
    float* backward(const float* cikti_gradyani);
    void zero_grad();
    void step(float learning_rate, int batch_size);
    void copy_parameters_from(const ConvolutionLayer& diger);
    void add_gradients_from(const ConvolutionLayer& diger);

    int input_channels() const { return girdi_kanallari_; }
    int output_channels() const { return cikti_kanallari_; }
    int output_height() const { return cikti_yuksekligi_; }
    int output_width() const { return cikti_genisligi_; }
    int output_count() const { return cikti_kanallari_ * cikti_yuksekligi_ * cikti_genisligi_; }
    int input_count() const { return girdi_kanallari_ * girdi_yuksekligi_ * girdi_genisligi_; }
    int weight_count() const;
    int kernel_size() const { return filtre_boyutu_; }
    int stride() const { return adim_; }
    int padding() const { return dolgu_; }

    float* weights() { return agirliklar_; }
    float* biases() { return biaslar_; }
    const float* weights() const { return agirliklar_; }
    const float* biases() const { return biaslar_; }
    const float* weight_gradients() const { return agirlik_gradyanlari_; }

    void write(std::ostream& dosya_akisi) const;
    void read(std::istream& dosya_akisi);

private:
    int girdi_kanallari_;
    int cikti_kanallari_;
    int filtre_boyutu_;
    int adim_;
    int dolgu_;
    int girdi_yuksekligi_;
    int girdi_genisligi_;
    int cikti_yuksekligi_;
    int cikti_genisligi_;

    float* agirliklar_;
    float* biaslar_;
    float* agirlik_gradyanlari_;
    float* bias_gradyanlari_;
    float* girdi_bellegi_;
    float* ciktilar_;
    float* girdi_gradyanlari_;

    void release_runtime_buffers();
};

}  // namespace handwriting
