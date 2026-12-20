#include "CNN.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>

namespace handwriting {

using namespace std;
namespace {

const char kModelMagicV1[8] = {'H', 'W', 'C', 'N', 'N', '0', '1', '\0'};
const char kModelMagicV2[8] = {'H', 'W', 'C', 'N', 'N', '0', '2', '\0'};
const char kModelMagicV3[8] = {'H', 'W', 'C', 'N', 'N', '0', '3', '\0'};
const char kModelMagicV4[8] = {'H', 'W', 'C', 'N', 'N', '0', '4', '\0'};

void write_int(ostream& stream, int value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

int read_int(istream& stream) {
    int value = 0;
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (!stream) {
        throw runtime_error("Model dosyasi eksik veya bozuk");
    }
    return value;
}

void write_string(ostream& stream, const string& value) {
    write_int(stream, static_cast<int>(value.size()));
    stream.write(value.data(), static_cast<streamsize>(value.size()));
}

string read_string(istream& stream) {
    const int length = read_int(stream);
    if (length < 0 || length > 1024 * 1024) {
        throw runtime_error("Model string uzunlugu gecersiz");
    }
    char* text = new char[static_cast<size_t>(length) + 1];
    stream.read(text, length);
    if (!stream) {
        delete[] text;
        throw runtime_error("Model string verisi eksik");
    }
    text[length] = '\0';
    string result(text, static_cast<size_t>(length));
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

CNN::CNN(const Architecture& architecture, uint32_t seed)
    : architecture_(architecture), convolutions_(nullptr), relus_(nullptr), pools_(nullptr),
      fully_connected_layers_(nullptr), fully_connected_count_(0),
      probabilities_(nullptr) {
    validate_architecture();
    mt19937 generator(seed);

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

        fully_connected_count_ = architecture_.fully_connected_layer_count;
        fully_connected_layers_ = new FullyConnectedLayer*[fully_connected_count_];
        for (int i = 0; i < fully_connected_count_; i++) {
            fully_connected_layers_[i] = nullptr;
        }
        const int flattened = conv_shapes_[2].elements();
        fully_connected_layers_[0] = new FullyConnectedLayer(
            flattened, architecture_.fc1_neurons, true, generator);
        if (fully_connected_count_ == 2) {
            fully_connected_layers_[1] = new FullyConnectedLayer(
                architecture_.fc1_neurons, architecture_.output_classes, true, generator);
        } else {
            fully_connected_layers_[1] = new FullyConnectedLayer(
                architecture_.fc1_neurons, architecture_.fc2_neurons, true, generator);
            fully_connected_layers_[2] = new FullyConnectedLayer(
                architecture_.fc2_neurons, architecture_.output_classes, true, generator);
        }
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
    delete[] probabilities_;
}

void CNN::validate_architecture() const {
    if (architecture_.input_channels <= 0 || architecture_.input_height <= 0 ||
        architecture_.input_width <= 0 || architecture_.conv1_filters <= 0 ||
        architecture_.conv2_filters <= 0 || architecture_.conv3_filters <= 0 ||
        architecture_.kernel_size <= 0 || architecture_.conv_stride <= 0 ||
        architecture_.pool_size <= 0 || architecture_.pool_stride <= 0 ||
        architecture_.fc1_neurons <= 0 || architecture_.output_classes <= 1) {
        throw invalid_argument("CNN mimarisi gecersiz");
    }
    if (architecture_.fully_connected_layer_count != 2 &&
        architecture_.fully_connected_layer_count != 3) {
        throw invalid_argument("FC katman sayisi yalnizca 2 veya 3 olabilir");
    }
    if (architecture_.fully_connected_layer_count == 3 && architecture_.fc2_neurons <= 0) {
        throw invalid_argument("3 FC mimarisi icin FC2 noron sayisi gerekli");
    }
}

const float* CNN::forward(const float* input) {
    if (!input) {
        throw invalid_argument("CNN girdisi null");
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

    for (int i = 0; i < fully_connected_count_; i++) {
        activation = fully_connected_layers_[i]->forward(activation);
    }
    memcpy(probabilities_, activation, sizeof(float) * architecture_.output_classes);
    return probabilities_;
}

void CNN::check_target(int target_class) const {
    if (target_class < 0 || target_class >= architecture_.output_classes) {
        throw out_of_range("Hedef sinif model araligi disinda");
    }
}

// Ders notu: E = 0.5 * sum((o - d)^2), tum cikislar uzerinden.
float CNN::loss_for_target(int target_class) const {
    check_target(target_class);
    float loss = 0.0F;
    for (int i = 0; i < architecture_.output_classes; i++) {
        const float desired = i == target_class ? 1.0F : 0.0F;
        const float error = probabilities_[i] - desired;
        loss += 0.5F * error * error;
    }
    return loss;
}

float CNN::backward(int target_class) {
    const float loss = loss_for_target(target_class);
    const int count = architecture_.output_classes;

    // dE/do = o - d. Hedef sinifin d degeri 1, digerleri 0.
    float* output_gradient = new float[count];
    memcpy(output_gradient, probabilities_, sizeof(float) * count);
    output_gradient[target_class] -= 1.0F;

    // FC backward sigmoid turevini bir kez uygular.
    float* gradient = output_gradient;
    for (int i = fully_connected_count_ - 1; i >= 0; --i) {
        gradient = fully_connected_layers_[i]->backward(gradient);
    }
    delete[] output_gradient;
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
}

void CNN::step(float learning_rate) {
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->step(learning_rate);
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        fully_connected_layers_[i]->step(learning_rate);
    }
}

void CNN::copy_parameters_from(const CNN& other) {
    if (fully_connected_count_ != other.fully_connected_count_ ||
        architecture_.output_classes != other.architecture_.output_classes) {
        throw invalid_argument("CNN mimarileri parametre kopyasi icin uyusmuyor");
    }
    for (int i = 0; i < 3; i++) {
        convolutions_[i]->copy_parameters_from(*other.convolutions_[i]);
    }
    for (int i = 0; i < fully_connected_count_; i++) {
        fully_connected_layers_[i]->copy_parameters_from(*other.fully_connected_layers_[i]);
    }
}


// ArgMax işlemi ile en yüksek olasılığa sahip sınıfı döndürür.
int CNN::predicted_class() const {
    int prediction = 0;
    for (int c = 1; c < architecture_.output_classes; c++) {
        if (probabilities_[c] > probabilities_[prediction]) {
            prediction = c;
        }
    }
    return prediction;
}

Prediction* CNN::predict(const float* input) {
    const float* result = forward(input);
    Prediction* prediction = new Prediction(architecture_.output_classes);
    memcpy(prediction->probabilities, result,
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
        throw out_of_range("Convolution indeksi gecersiz");
    }
    return convolutions_[index];
}

const float* CNN::feature_maps(int index) const {
    if (index < 0 || index >= 3) {
        throw out_of_range("Feature map indeksi gecersiz");
    }
    return relus_[index]->output();
}

TensorShape CNN::feature_map_shape(int index) const {
    if (index < 0 || index >= 3) {
        throw out_of_range("Feature map indeksi gecersiz");
    }
    return conv_shapes_[index];
}

const float* CNN::conv_output(int index) const {
    if (index < 0 || index >= 3) {
        throw out_of_range("Convolution cikti indeksi gecersiz");
    }
    return convolutions_[index]->output();
}

const float* CNN::relu_output(int index) const {
    return feature_maps(index);
}

const float* CNN::pool_output(int index) const {
    if (index < 0 || index >= 2) {
        throw out_of_range("Pooling cikti indeksi gecersiz");
    }
    return pools_[index]->output();
}

TensorShape CNN::conv_output_shape(int index) const {
    return feature_map_shape(index);
}

TensorShape CNN::pool_output_shape(int index) const {
    if (index < 0 || index >= 2) {
        throw out_of_range("Pooling cikti indeksi gecersiz");
    }
    return pool_shapes_[index];
}

FullyConnectedLayer* CNN::fully_connected(int index) {
    if (index < 0 || index >= fully_connected_count_) {
        throw out_of_range("FC indeksi gecersiz");
    }
    return fully_connected_layers_[index];
}

void CNN::save(const string& path, const string* class_names,
               int class_name_count, const string& preprocessing) const {
    if (!class_names || class_name_count != architecture_.output_classes) {
        throw invalid_argument("Sinif adlari model cikis sayisiyla ayni olmali");
    }
    ofstream stream(path, ios::binary);
    if (!stream) {
        throw runtime_error("Model dosyasi olusturulamadi: " + path);
    }
    stream.write(kModelMagicV4, sizeof(kModelMagicV4));
    const int values[] = {
        architecture_.input_channels, architecture_.input_height, architecture_.input_width,
        architecture_.conv1_filters, architecture_.conv2_filters, architecture_.conv3_filters,
        architecture_.kernel_size, architecture_.conv_stride, architecture_.conv_padding,
        architecture_.pool_size, architecture_.pool_stride,
        architecture_.fully_connected_layer_count, architecture_.fc1_neurons,
        architecture_.fc2_neurons, architecture_.output_classes
    };
    for (int i = 0; i < 15; i++) {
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
        throw runtime_error("Model dosyasi yazilirken hata olustu");
    }
}

CNN* CNN::load(const string& path, string*& class_names,
               int& class_name_count, string& preprocessing) {
    class_names = nullptr;
    class_name_count = 0;
    ifstream stream(path, ios::binary);
    if (!stream) {
        throw runtime_error("Model dosyasi acilamadi: " + path);
    }
    char magic[sizeof(kModelMagicV1)]{};
    stream.read(magic, sizeof(magic));
    const bool version1 = memcmp(magic, kModelMagicV1, sizeof(magic)) == 0;
    const bool version2 = memcmp(magic, kModelMagicV2, sizeof(magic)) == 0;
    const bool version3 = memcmp(magic, kModelMagicV3, sizeof(magic)) == 0;
    if (version1 || version2) {
        throw runtime_error("Eski Softmax modeli; Sigmoid modeli yeniden egitilmelidir");
    }
    if (version3) {
        throw runtime_error("Eski ortak govdeli model; rakam ve harf aglari ayri egitilmelidir");
    }
    if (memcmp(magic, kModelMagicV4, sizeof(magic)) != 0) {
        throw runtime_error("Taninmayan model dosyasi");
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
    preprocessing = read_string(stream);
    class_name_count = read_int(stream);
    if (class_name_count != architecture.output_classes) {
        throw runtime_error("Model sinif eslemesi bozuk");
    }
    class_names = new string[class_name_count];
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
