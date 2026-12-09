#pragma once

#include <iosfwd>
#include <random>

namespace handwriting {

class FullyConnectedLayer {
public:
    FullyConnectedLayer(int input_size, int output_size, bool use_relu,
                        std::mt19937& uretec);
    ~FullyConnectedLayer();

    FullyConnectedLayer(const FullyConnectedLayer&) = delete;
    FullyConnectedLayer& operator=(const FullyConnectedLayer&) = delete;

    const float* forward(const float* girdi);
    float* backward(const float* cikti_gradyani);
    void zero_grad();
    void step(float learning_rate, int batch_size);
    void copy_parameters_from(const FullyConnectedLayer& diger);
    void add_gradients_from(const FullyConnectedLayer& diger);

    int input_size() const { return girdi_sayisi_; }
    int output_size() const { return cikti_sayisi_; }
    bool uses_relu() const { return relu_kullan_; }
    int weight_count() const { return girdi_sayisi_ * cikti_sayisi_; }

    float* weights() { return agirliklar_; }
    float* biases() { return biaslar_; }
    const float* weights() const { return agirliklar_; }
    const float* biases() const { return biaslar_; }
    const float* weight_gradients() const { return agirlik_gradyanlari_; }

    void write(std::ostream& dosya_akisi) const;
    void read(std::istream& dosya_akisi);

private:
    int girdi_sayisi_;
    int cikti_sayisi_;
    bool relu_kullan_;
    float* agirliklar_;
    float* biaslar_;
    float* agirlik_gradyanlari_;
    float* bias_gradyanlari_;
    float* girdi_bellegi_;
    float* ciktilar_;
    float* girdi_gradyanlari_;
};

}  // namespace handwriting
