#include "CNN.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

namespace handwriting {
namespace {

const char kModelMagicV1[8] = {'H', 'W', 'C', 'N', 'N', '0', '1', '\0'};
const char kModelMagicV2[8] = {'H', 'W', 'C', 'N', 'N', '0', '2', '\0'};

void write_int(std::ostream& stream, int value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

int read_int(std::istream& stream) {
    int value = 0;
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!stream) {
        throw std::runtime_error("Model dosyasi eksik veya bozuk");
    }
    return value;
}

void write_string(std::ostream& stream, const std::string& value) {
    write_int(stream, static_cast<int>(value.size()));
    stream.write(value.data(), static_cast<std::streamsize>(value.size()));
}

std::string read_string(std::istream& stream) {
    const int length = read_int(stream);
    if (length < 0 || length > 1024 * 1024) {
        throw std::runtime_error("Model string uzunlugu gecersiz");
    }
    char* text = new char[static_cast<std::size_t>(length) + 1];
    stream.read(text, length);
    if (!stream) {
        delete[] text;
        throw std::runtime_error("Model string verisi eksik");
    }
    text[length] = '\0';
    std::string result(text, static_cast<std::size_t>(length));
    delete[] text;
    return result;
}

TensorShape convolution_shape(const TensorShape& input, int filters,
                              int kernel, int stride, int padding) {
    return TensorShape(filters,
        (input.height + 2 * padding - kernel) / stride + 1,
        (input.width + 2 * padding - kernel) / stride + 1);
}

TensorShape pooling_shape(const TensorShape& input, int size, int stride) {
    return TensorShape(input.channels,
        (input.height - size) / stride + 1,
        (input.width - size) / stride + 1);
}

}  // namespace

Prediction::Prediction(int count)
    : class_index(-1), probability(0.0F), probability_count(count),
      probabilities(count > 0 ? new float[count] : nullptr) {}

Prediction::~Prediction() { delete[] probabilities; }

CNN::CNN(const Architecture& architecture, std::uint32_t seed)
    : architecture_(architecture), convolutions_(nullptr), relus_(nullptr), pools_(nullptr),
      fully_connected_layers_(nullptr), fully_connected_count_(0),
      logits_(nullptr), probabilities_(nullptr), shared_fully_connected_count_(0),
      digit_batch_samples_(0), letter_batch_samples_(0) {
    validate_architecture();
    std::mt19937 generator(seed);

    convolutions_ = new ConvolutionLayer*[3];
    relus_ = new ReLULayer*[3];
    pools_ = new MaxPoolingLayer*[2];
    for (int i = 0; i < 3; i++) {
        convolutions_[i] = nullptr;
    }
    for (int i = 0; i < 3; i++) {
        relus_[i] = nullptr;
    }
    for (int i = 0; i < 2; i++) {
        pools_[i] = nullptr;
    }

    try {
        convolutions_[0] = new ConvolutionLayer(
            architecture_.input_channels, architecture_.conv1_filters,
            architecture_.kernel_size, architecture_.conv_stride,
            architecture_.conv_padding, generator);
        convolutions_[1] = new ConvolutionLayer(
            architecture_.conv1_filters, architecture_.conv2_filters,
            architecture_.kernel_size, architecture_.conv_stride,
            architecture_.conv_padding, generator);
        convolutions_[2] = new ConvolutionLayer(
            architecture_.conv2_filters, architecture_.conv3_filters,
            architecture_.kernel_size, architecture_.conv_stride,
            architecture_.conv_padding, generator);
        for (int i = 0; i < 3; i++) {
            relus_[i] = new ReLULayer();
        }
        pools_[0] = new MaxPoolingLayer(architecture_.pool_size, architecture_.pool_stride);
        pools_[1] = new MaxPoolingLayer(architecture_.pool_size, architecture_.pool_stride);

        const TensorShape input_shape(architecture_.input_channels,
                                      architecture_.input_height,
                                      architecture_.input_width);
        conv_shapes_[0] = convolution_shape(input_shape, architecture_.conv1_filters,
            architecture_.kernel_size, architecture_.conv_stride, architecture_.conv_padding);
        pool_shapes_[0] = pooling_shape(conv_shapes_[0], architecture_.pool_size,
                                       architecture_.pool_stride);
        conv_shapes_[1] = convolution_shape(pool_shapes_[0], architecture_.conv2_filters,
            architecture_.kernel_size, architecture_.conv_stride, architecture_.conv_padding);
        pool_shapes_[1] = pooling_shape(conv_shapes_[1], architecture_.pool_size,
                                       architecture_.pool_stride);
        conv_shapes_[2] = convolution_shape(pool_shapes_[1], architecture_.conv3_filters,
            architecture_.kernel_size, architecture_.conv_stride, architecture_.conv_padding);

        shared_fully_connected_count_ = architecture_.fully_connected_layer_count - 1;
        fully_connected_count_ = architecture_.fully_connected_layer_count +
                                 (architecture_.separate_output_heads ? 1 : 0);
        fully_connected_layers_ = new FullyConnectedLayer*[fully_connected_count_];
        for (int i = 0; i < fully_connected_count_; i++) {
            fully_connected_layers_[i] = nullptr;
        }
        const int flattened = conv_shapes_[2].elements();
        fully_connected_layers_[0] = new FullyConnectedLayer(
            flattened, architecture_.fc1_neurons, true, generator);
        if (architecture_.separate_output_heads) {
            if (architecture_.fully_connected_layer_count == 3) {
                fully_connected_layers_[1] = new FullyConnectedLayer(
                    architecture_.fc1_neurons, architecture_.fc2_neurons, true, generator);
            }
            const int head_input = architecture_.fully_connected_layer_count == 2
                ? architecture_.fc1_neurons : architecture_.fc2_neurons;
            fully_connected_layers_[shared_fully_connected_count_] =
                new FullyConnectedLayer(head_input, 10, false, generator);
            fully_connected_layers_[shared_fully_connected_count_ + 1] =
                new FullyConnectedLayer(head_input, 26, false, generator);
        } else if (fully_connected_count_ == 2) {
            fully_connected_layers_[1] = new FullyConnectedLayer(
                architecture_.fc1_neurons, architecture_.output_classes, false, generator);
        } else {
            fully_connected_layers_[1] = new FullyConnectedLayer(
                architecture_.fc1_neurons, architecture_.fc2_neurons, true, generator);
            fully_connected_layers_[2] = new FullyConnectedLayer(
                architecture_.fc2_neurons, architecture_.output_classes, false, generator);
        }
        logits_ = new float[architecture_.output_classes];
        probabilities_ = new float[architecture_.output_classes];
    } catch (...) {
        if (convolutions_) {
            for (int i = 0; i < 3; i++) {
                delete convolutions_[i];
            }
        }
        if (pools_) {
            for (int i = 0; i < 2; i++) {
                delete pools_[i];
            }
        }
        if (relus_) {
            for (int i = 0; i < 3; i++) {
                delete relus_[i];
            }
        }
        if (fully_connected_layers_) {
            for (int i = 0; i < fully_connected_count_; i++) {
                delete fully_connected_layers_[i];
            }
        }
        delete[] convolutions_;
        delete[] relus_;
        delete[] pools_;
        delete[] fully_connected_layers_;
        delete[] logits_;
        delete[] probabilities_;
        throw;
    }
}

CNN::~CNN() {
    if (convolutions_) {
        for (int i = 0; i < 3; i++) {
            delete convolutions_[i];
        }
    }
    if (pools_) {
        for (int i = 0; i < 2; i++) {
            delete pools_[i];
        }
    }
    if (relus_) {
        for (int i = 0; i < 3; i++) {
            delete relus_[i];
        }
    }
    if (fully_connected_layers_) {
        for (int i = 0; i < fully_connected_count_; i++) {
            delete fully_connected_layers_[i];
        }
    }
    delete[] convolutions_;
    delete[] relus_;
    delete[] pools_;
    delete[] fully_connected_layers_;
    delete[] logits_;
    delete[] probabilities_;
}

void CNN::validate_architecture() const {
    if (architecture_.input_channels <= 0 || architecture_.input_height <= 0 ||
        architecture_.input_width <= 0 || architecture_.conv1_filters <= 0 ||
        architecture_.conv2_filters <= 0 || architecture_.conv3_filters <= 0 ||
        architecture_.kernel_size <= 0 || architecture_.conv_stride <= 0 ||
        architecture_.pool_size <= 0 || architecture_.pool_stride <= 0 ||
        architecture_.fc1_neurons <= 0 || architecture_.output_classes <= 1) {
        throw std::invalid_argument("CNN mimarisi gecersiz");
    }
    if (architecture_.fully_connected_layer_count != 2 &&
        architecture_.fully_connected_layer_count != 3) {
        throw std::invalid_argument("FC katman sayisi yalnizca 2 veya 3 olabilir");
    }
    if (architecture_.fully_connected_layer_count == 3 && architecture_.fc2_neurons <= 0) {
        throw std::invalid_argument("3 FC mimarisi icin FC2 noron sayisi gerekli");
    }
    if (architecture_.separate_output_heads && architecture_.output_classes != 36) {
        throw std::invalid_argument("Ayri rakam/harf basliklari 10+26=36 sinif gerektirir");
    }
}

void CNN::stable_softmax(const float* logits, int count, float* probabilities) {
    float maximum = *logits;
    for (int i = 1; i < count; i++) {
        maximum = std::max(maximum, logits[i]);
    }
    float sum = 0.0F;
    for (int i = 0; i < count; i++) {
        probabilities[i] = std::exp(logits[i] - maximum);
        sum += probabilities[i];
    }
    if (sum <= std::numeric_limits<float>::min()) {
        throw std::runtime_error("Softmax toplami sifir");
    }
    for (int i = 0; i < count; i++) {
        probabilities[i] /= sum;
    }
}

const float* CNN::forward(const float* input) {
    if (!input) {
        throw std::invalid_argument("CNN girdisi null");
    }
    const float* activation = convolutions_[0]->forward(
        input, architecture_.input_height, architecture_.input_width);
    activation = relus_[0]->forward(activation, convolutions_[0]->output_count());
    activation = pools_[0]->forward(activation, conv_shapes_[0]);
    activation = convolutions_[1]->forward(
        activation, pool_shapes_[0].height, pool_shapes_[0].width);
    activation = relus_[1]->forward(activation, convolutions_[1]->output_count());
    activation = pools_[1]->forward(activation, conv_shapes_[1]);
    activation = convolutions_[2]->forward(
        activation, pool_shapes_[1].height, pool_shapes_[1].width);
    activation = relus_[2]->forward(activation, convolutions_[2]->output_count());

    if (architecture_.separate_output_heads) {
        for (int i = 0; i < shared_fully_connected_count_; i++) {
            activation = fully_connected_layers_[i]->forward(activation);
        }
        const float* digit_logits =
            fully_connected_layers_[shared_fully_connected_count_]->forward(activation);
        std::memcpy(logits_, digit_logits, sizeof(float) * 10);
        const float* letter_logits =
            fully_connected_layers_[shared_fully_connected_count_ + 1]->forward(activation);
        std::memcpy(logits_ + 10, letter_logits, sizeof(float) * 26);
        stable_softmax(logits_, 10, probabilities_);
        stable_softmax(logits_ + 10, 26, probabilities_ + 10);
        return probabilities_;
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        activation = fully_connected_layers_[i]->forward(activation);
    }
    std::memcpy(logits_, activation, sizeof(float) * architecture_.output_classes);
    stable_softmax(logits_, architecture_.output_classes, probabilities_);
    return probabilities_;
}

float CNN::backward(int target_class) {
    if (target_class < 0 || target_class >= architecture_.output_classes) {
        throw std::out_of_range("Hedef sinif model araligi disinda");
    }
    const float target_probability = std::max(probabilities_[target_class], 1.0e-12F);
    const float loss = -std::log(target_probability);
    if (architecture_.separate_output_heads) {
        const bool digit = target_class < 10;
        const int offset = digit ? 0 : 10;
        const int count = digit ? 10 : 26;
        const int local_target = target_class - offset;
        float* output_gradient = new float[count];
        std::memcpy(output_gradient, probabilities_ + offset, sizeof(float) * count);
        output_gradient[local_target] -= 1.0F;
        const int head_index = shared_fully_connected_count_ + (digit ? 0 : 1);
        float* gradient = fully_connected_layers_[head_index]->backward(output_gradient);
        delete[] output_gradient;
        if (digit) {
            digit_batch_samples_++;
        } else {
            letter_batch_samples_++;
        }
        for (int i = shared_fully_connected_count_ - 1; i >= 0; --i) {
            gradient = fully_connected_layers_[i]->backward(gradient);
        }
        backward_feature_layers(gradient);
        return loss;
    }
    float* output_gradient = new float[architecture_.output_classes];
    std::memcpy(output_gradient, probabilities_, sizeof(float) * architecture_.output_classes);
    output_gradient[target_class] -= 1.0F;

    float* gradient = fully_connected_layers_[fully_connected_count_ - 1]->backward(output_gradient);
    delete[] output_gradient;
    for (int i = fully_connected_count_ - 2; i >= 0; --i) {
        gradient = fully_connected_layers_[i]->backward(gradient);
    }
    backward_feature_layers(gradient);
    return loss;
}

// Ortak evrisim, ReLU ve pooling katmanlarinda geriye dogru ilerle.
void CNN::backward_feature_layers(float* gradient) {
    gradient = relus_[2]->backward(gradient);
    gradient = convolutions_[2]->backward(gradient);
    gradient = pools_[1]->backward(gradient);
    gradient = relus_[1]->backward(gradient);
    gradient = convolutions_[1]->backward(gradient);
    gradient = pools_[0]->backward(gradient);
    gradient = relus_[0]->backward(gradient);
    convolutions_[0]->backward(gradient);
}

void CNN::zero_grad() {
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->zero_grad();
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        fully_connected_layers_[i]->zero_grad();
    }
    digit_batch_samples_ = 0;
    letter_batch_samples_ = 0;
}

void CNN::step(float learning_rate, int batch_size) {
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->step(learning_rate, batch_size);
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        int divisor = batch_size;
        if (architecture_.separate_output_heads && i >= shared_fully_connected_count_) {
            divisor = i == shared_fully_connected_count_
                ? digit_batch_samples_ : letter_batch_samples_;
            if (divisor == 0) {
                continue;
            }
        }
        fully_connected_layers_[i]->step(learning_rate, divisor);
    }
}

void CNN::copy_parameters_from(const CNN& other) {
    if (fully_connected_count_ != other.fully_connected_count_ ||
        architecture_.output_classes != other.architecture_.output_classes ||
        architecture_.separate_output_heads != other.architecture_.separate_output_heads) {
        throw std::invalid_argument("CNN mimarileri parametre kopyasi icin uyusmuyor");
    }
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->copy_parameters_from(*other.convolutions_[i]);
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        fully_connected_layers_[i]->copy_parameters_from(*other.fully_connected_layers_[i]);
    }
}

void CNN::add_gradients_from(const CNN& other) {
    if (fully_connected_count_ != other.fully_connected_count_ ||
        architecture_.output_classes != other.architecture_.output_classes ||
        architecture_.separate_output_heads != other.architecture_.separate_output_heads) {
        throw std::invalid_argument("CNN mimarileri gradient birlestirme icin uyusmuyor");
    }
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->add_gradients_from(*other.convolutions_[i]);
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        fully_connected_layers_[i]->add_gradients_from(*other.fully_connected_layers_[i]);
    }
    digit_batch_samples_ += other.digit_batch_samples_;
    letter_batch_samples_ += other.letter_batch_samples_;
}

int CNN::predicted_class_for_target(int target_class) const {
    if (target_class < 0 || target_class >= architecture_.output_classes) {
        throw std::out_of_range("Hedef sinif model araligi disinda");
    }
    const int begin = architecture_.separate_output_heads && target_class >= 10 ? 10 : 0;
    const int end = architecture_.separate_output_heads
        ? (target_class >= 10 ? 36 : 10) : architecture_.output_classes;
    int prediction = begin;
    for (int c = begin + 1; c < end; c++) {
        if (probabilities_[c] > probabilities_[prediction]) {
            prediction = c;
        }
    }
    return prediction;
}

Prediction* CNN::predict(const float* input) {
    const float* result = forward(input);
    Prediction* prediction = new Prediction(architecture_.output_classes);
    std::memcpy(prediction->probabilities, result,
                sizeof(float) * architecture_.output_classes);
    prediction->class_index = 0;
    prediction->probability = result[0];
    for (int i = 1; i < architecture_.output_classes; i++) {
        if (result[i] > prediction->probability) {
            prediction->class_index = i;
            prediction->probability = result[i];
        }
    }
    return prediction;
}

ConvolutionLayer* CNN::convolution(int index) {
    if (index < 0 || index >= 3) {
        throw std::out_of_range("Convolution indeksi gecersiz");
    }
    return convolutions_[index];
}

const float* CNN::feature_maps(int index) const {
    if (index < 0 || index >= 3) {
        throw std::out_of_range("Feature map indeksi gecersiz");
    }
    return relus_[index]->output();
}

TensorShape CNN::feature_map_shape(int index) const {
    if (index < 0 || index >= 3) {
        throw std::out_of_range("Feature map indeksi gecersiz");
    }
    return conv_shapes_[index];
}

FullyConnectedLayer* CNN::fully_connected(int index) {
    if (index < 0 || index >= fully_connected_count_) {
        throw std::out_of_range("FC indeksi gecersiz");
    }
    return fully_connected_layers_[index];
}

void CNN::save(const std::string& path, const std::string* class_names,
               int class_name_count, const std::string& preprocessing) const {
    if (!class_names || class_name_count != architecture_.output_classes) {
        throw std::invalid_argument("Sinif adlari model cikis sayisiyla ayni olmali");
    }
    std::ofstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Model dosyasi olusturulamadi: " + path);
    }
    stream.write(kModelMagicV2, sizeof(kModelMagicV2));
    const int values[] = {
        architecture_.input_channels, architecture_.input_height, architecture_.input_width,
        architecture_.conv1_filters, architecture_.conv2_filters, architecture_.conv3_filters,
        architecture_.kernel_size, architecture_.conv_stride, architecture_.conv_padding,
        architecture_.pool_size, architecture_.pool_stride,
        architecture_.fully_connected_layer_count, architecture_.fc1_neurons,
        architecture_.fc2_neurons, architecture_.output_classes,
        architecture_.separate_output_heads ? 1 : 0
    };
    for (int i = 0; i < 16; i++) {
        write_int(stream, values[i]);
    }
    write_string(stream, preprocessing);
    write_int(stream, class_name_count);
    for (int i = 0; i < class_name_count; i++) {
        write_string(stream, class_names[i]);
    }
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->write(stream);
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        fully_connected_layers_[i]->write(stream);
    }
    if (!stream) {
        throw std::runtime_error("Model dosyasi yazilirken hata olustu");
    }
}

CNN* CNN::load(const std::string& path, std::string*& class_names,
               int& class_name_count, std::string& preprocessing) {
    class_names = nullptr;
    class_name_count = 0;
    std::ifstream stream(path, std::ios::binary);
    if (!stream) {
        throw std::runtime_error("Model dosyasi acilamadi: " + path);
    }
    char magic[sizeof(kModelMagicV1)]{};
    stream.read(magic, sizeof(magic));
    const bool version1 = std::memcmp(magic, kModelMagicV1, sizeof(magic)) == 0;
    const bool version2 = std::memcmp(magic, kModelMagicV2, sizeof(magic)) == 0;
    if (!version1 && !version2) {
        throw std::runtime_error("Taninmayan model dosyasi");
    }
    Architecture architecture;
    int* fields[] = {
        &architecture.input_channels, &architecture.input_height, &architecture.input_width,
        &architecture.conv1_filters, &architecture.conv2_filters, &architecture.conv3_filters,
        &architecture.kernel_size, &architecture.conv_stride, &architecture.conv_padding,
        &architecture.pool_size, &architecture.pool_stride,
        &architecture.fully_connected_layer_count, &architecture.fc1_neurons,
        &architecture.fc2_neurons, &architecture.output_classes
    };
    for (int i = 0; i < 15; i++) {
        *fields[i] = read_int(stream);
    }
    architecture.separate_output_heads = version2 ? read_int(stream) != 0 : false;
    preprocessing = read_string(stream);
    class_name_count = read_int(stream);
    if (class_name_count != architecture.output_classes) {
        throw std::runtime_error("Model sinif eslemesi bozuk");
    }
    class_names = new std::string[class_name_count];
    try {
        for (int i = 0; i < class_name_count; i++) {
            class_names[i] = read_string(stream);
        }
        CNN* model = new CNN(architecture, 1U);
        try {
            for (int i = 0; i < 3; i++) {
                model->convolutions_[i]->read(stream);
            }
            for (int i = 0; i < model->fully_connected_count_; i++) {
                model->fully_connected_layers_[i]->read(stream);
            }
        } catch (...) {
            delete model;
            throw;
        }
        return model;
    } catch (...) {
        delete[] class_names;
        class_names = nullptr;
        class_name_count = 0;
        throw;
    }
}

}  // namespace handwriting
