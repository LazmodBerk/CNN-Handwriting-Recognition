#pragma once

#include "Architecture.h"
#include "ConvolutionLayer.h"
#include "FullyConnectedLayer.h"
#include "MaxPoolingLayer.h"
#include "ReLULayer.h"

#include <cstdint>
#include <string>

namespace handwriting {

struct Prediction {
    int class_index;
    float probability;
    int probability_count;
    float* probabilities;

    explicit Prediction(int count);
    ~Prediction();
    Prediction(const Prediction&) = delete;
    Prediction& operator=(const Prediction&) = delete;
};

class CNN {
public:
    explicit CNN(const Architecture& architecture = Architecture{},
                 std::uint32_t rastgelelik_tohumu = 1337U);
    ~CNN();

    CNN(const CNN&) = delete;
    CNN& operator=(const CNN&) = delete;

    const float* forward(const float* girdi);
    float backward(int hedef_sinif);
    void zero_grad();
    void step(float learning_rate, int batch_size);
    void copy_parameters_from(const CNN& diger);
    void add_gradients_from(const CNN& diger);
    Prediction* predict(const float* girdi);

    const Architecture& architecture() const { return mimari_; }
    const float* probabilities() const { return olasiliklar_; }
    int probability_count() const { return mimari_.output_classes; }
    bool has_separate_output_heads() const { return mimari_.separate_output_heads; }
    int predicted_class_for_target(int hedef_sinif) const;
    ConvolutionLayer* convolution(int index);
    const float* feature_maps(int index) const;
    TensorShape feature_map_shape(int index) const;
    FullyConnectedLayer* fully_connected(int index);
    int fully_connected_count() const { return tam_baglantili_katman_sayisi_; }

    void save(const std::string& path, const std::string* sinif_adlari,
              int sinif_adi_sayisi, const std::string& on_isleme) const;
    static CNN* load(const std::string& path, std::string*& sinif_adlari,
                     int& sinif_adi_sayisi, std::string& on_isleme);

private:
    Architecture mimari_;
    ConvolutionLayer** evrisim_katmanlari_;
    ReLULayer** relu_katmanlari_;
    MaxPoolingLayer** havuzlama_katmanlari_;
    FullyConnectedLayer** tam_baglantili_katmanlar_;
    int tam_baglantili_katman_sayisi_;
    TensorShape evrisim_boyutlari_[3];
    TensorShape havuzlama_boyutlari_[2];
    float* logitler_;
    float* olasiliklar_;
    int ortak_katman_sayisi_;
    int rakam_ornek_sayisi_;
    int harf_ornek_sayisi_;

    void backward_feature_layers(float* gradyan);
    void validate_architecture() const;
    static void stable_softmax(const float* logits, int count, float* probabilities);
};

}  // namespace handwriting
