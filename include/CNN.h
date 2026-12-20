#pragma once

#include "Architecture.h"
#include "ConvolutionLayer.h"
#include "FullyConnectedLayer.h"
#include "MaxPoolingLayer.h"
#include "ReLULayer.h"

#include <cstdint>
#include <string>

namespace handwriting {

using std::string;
using std::uint32_t;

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
                 uint32_t seed = 1337U);
    ~CNN();

    CNN(const CNN&) = delete;
    CNN& operator=(const CNN&) = delete;

    const float* forward(const float* input);
    float backward(int target_class);
    float loss_for_target(int target_class) const;
    void zero_grad();
    void step(float learning_rate);
    void copy_parameters_from(const CNN& other);
    Prediction* predict(const float* input);

    const Architecture& architecture() const { return architecture_; }
    // Legacy API name: independent sigmoid scores, not normalized probabilities.
    const float* probabilities() const { return probabilities_; }
    int probability_count() const { return architecture_.output_classes; }
    int predicted_class() const;
    ConvolutionLayer* convolution(int index);
    const float* feature_maps(int index) const;
    TensorShape feature_map_shape(int index) const;
    // Gorsellestirme icin son forward() ara cikti erisimcileri (salt-okunur).
    // conv: index 0..2 (ReLU oncesi), relu: 0..2, pool: 0..1.
    const float* conv_output(int index) const;
    const float* relu_output(int index) const;
    const float* pool_output(int index) const;
    TensorShape conv_output_shape(int index) const;   // relu cikti sekli de aynidir
    TensorShape pool_output_shape(int index) const;
    FullyConnectedLayer* fully_connected(int index);
    int fully_connected_count() const { return fully_connected_count_; }

    void save(const string& path, const string* class_names,
              int class_name_count, const string& preprocessing) const;
    static CNN* load(const string& path, string*& class_names,
                     int& class_name_count, string& preprocessing);

private:
    Architecture architecture_;
    ConvolutionLayer** convolutions_;
    ReLULayer** relus_;
    MaxPoolingLayer** pools_;
    FullyConnectedLayer** fully_connected_layers_;
    int fully_connected_count_;
    TensorShape conv_shapes_[3];
    TensorShape pool_shapes_[2];
    float* probabilities_;

    void check_target(int target_class) const;
    void backward_feature_layers(float* gradient);
    void validate_architecture() const;
};

}  // namespace handwriting
