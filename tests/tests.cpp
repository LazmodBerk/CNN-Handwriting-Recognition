#include "Architecture.h"
#include "CNN.h"
#include "ConvolutionLayer.h"
#include "CudaTrainer.h"
#include "DatasetLoader.h"
#include "FullyConnectedLayer.h"
#include "FeatureMapExporter.h"
#include "MaxPoolingLayer.h"
#include "Preprocessing.h"
#include "ReLULayer.h"
#include "Trainer.h"
#include "TrainingHistory.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace handwriting;

using namespace std;

namespace {

int passed = 0;
int failed = 0;
int progress_events = 0;
TrainingProgress last_progress{};

void capture_progress(const TrainingProgress& progress, void*) {
    ++progress_events;
    last_progress = progress;
}

void check(bool condition, const char* name) {
    if (condition) {
        ++passed;
        cout << "[PASS] " << name << '\n';
    } else {
        ++failed;
        cerr << "[FAIL] " << name << '\n';
    }
}

bool close(float a, float b, float tolerance = 1.0e-3F) {
    return fabs(a - b) <= tolerance;
}

Architecture tiny_architecture(int fc_count) {
    Architecture architecture;
    architecture.input_height = 8;
    architecture.input_width = 8;
    architecture.conv1_filters = 2;
    architecture.conv2_filters = 2;
    architecture.conv3_filters = 2;
    architecture.fully_connected_layer_count = fc_count;
    architecture.fc1_neurons = 5;
    architecture.fc2_neurons = 4;
    architecture.output_classes = 3;
    return architecture;
}

void test_indexing() {
    check(chw_index(2, 3, 4, 5, 6) == static_cast<size_t>((2 * 5 + 3) * 6 + 4),
          "CHW tek boyutlu pointer indeksi");
    check(kernel_index(1, 2, 1, 0, 3, 3) ==
              static_cast<size_t>(((1 * 3 + 2) * 3 + 1) * 3),
          "Kernel tek boyutlu pointer indeksi");
}

void test_convolution_forward_and_gradient() {
    mt19937 generator(7U);
    ConvolutionLayer layer(1, 1, 2, 1, 0, generator);
    float* weights = layer.weights();
    weights[0] = 1.0F; weights[1] = 2.0F; weights[2] = 3.0F; weights[3] = 4.0F;
    layer.biases()[0] = 0.0F;
    float input[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    const float* output = layer.forward(input, 3, 3);
    check(layer.output_height() == 2 && layer.output_width() == 2,
          "Convolution cikis boyutu");
    check(close(output[0], 37.0F) && close(output[1], 47.0F) &&
          close(output[2], 67.0F) && close(output[3], 77.0F),
          "Convolution forward sonucu");

    float upstream[4] = {1, 1, 1, 1};
    layer.zero_grad();
    layer.backward(upstream);
    const float analytical = layer.weight_gradients()[0];
    const float original = weights[0];
    const float epsilon = 1.0e-3F;
    weights[0] = original + epsilon;
    output = layer.forward(input, 3, 3);
    float plus = output[0] + output[1] + output[2] + output[3];
    weights[0] = original - epsilon;
    output = layer.forward(input, 3, 3);
    float minus = output[0] + output[1] + output[2] + output[3];
    weights[0] = original;
    const float numerical = (plus - minus) / (2.0F * epsilon);
    check(close(analytical, numerical, 2.0e-2F), "Convolution finite-difference gradient");
    const float before_step = weights[0];
    layer.step(0.01F);
    check(weights[0] != before_step, "Convolution agirligi SGD ile guncellendi");
}

void test_convolution_and_relu_are_separate() {
    mt19937 generator(8U);
    ConvolutionLayer convolution(1, 1, 1, 1, 0, generator);
    convolution.weights()[0] = -2.0F;
    convolution.biases()[0] = 0.5F;
    float input[1] = {1.0F};
    const float* raw = convolution.forward(input, 1, 1);
    check(close(raw[0], -1.5F), "Convolution ham negatif cikisi korur");

    ReLULayer relu;
    const float* activated = relu.forward(raw, 1);
    check(close(activated[0], 0.0F), "Ayri ReLU forward");
    float upstream[1] = {3.0F};
    float* relu_gradient = relu.backward(upstream);
    check(close(relu_gradient[0], 0.0F), "Ayri ReLU backward");

    convolution.zero_grad();
    convolution.backward(upstream);
    check(close(convolution.weight_gradients()[0], 3.0F),
          "Convolution backward ReLU'dan bagimsiz");
}

void test_dense_forward_and_gradient() {
    mt19937 generator(9U);
    FullyConnectedLayer layer(3, 2, false, generator);
    float* weights = layer.weights();
    float values[6] = {1, 2, 3, 4, 5, 6};
    memcpy(weights, values, sizeof(values));
    layer.biases()[0] = 0.5F;
    layer.biases()[1] = -0.5F;
    float input[3] = {1, 2, 3};
    const float* output = layer.forward(input);
    check(close(output[0], 14.5F) && close(output[1], 31.5F), "FC pointer forward sonucu");

    float upstream[2] = {0.25F, -0.5F};
    layer.zero_grad();
    layer.backward(upstream);
    const float analytical = layer.weight_gradients()[1];
    const float original = weights[1];
    const float epsilon = 1.0e-3F;
    weights[1] = original + epsilon;
    output = layer.forward(input);
    const float plus = output[0] * upstream[0] + output[1] * upstream[1];
    weights[1] = original - epsilon;
    output = layer.forward(input);
    const float minus = output[0] * upstream[0] + output[1] * upstream[1];
    weights[1] = original;
    const float numerical = (plus - minus) / (2.0F * epsilon);
    check(close(analytical, numerical, 2.0e-3F), "FC finite-difference gradient");
    const float before_step = weights[1];
    layer.step(0.01F);
    check(weights[1] != before_step, "FC agirligi SGD ile guncellendi");
}

void test_sigmoid_squared_error() {
    mt19937 generator(19U);
    FullyConnectedLayer layer(2, 1, true, generator);
    float input[2] = {2.0F, 3.0F};
    layer.weights()[0] = 0.0F;
    layer.weights()[1] = 0.0F;
    layer.biases()[0] = 0.0F;
    const float output = layer.forward(input)[0];
    check(close(output, 0.5F), "Sigmoid net=0 icin cikis 0.5");
    const float error[1] = {output - 1.0F};
    layer.zero_grad();
    layer.backward(error);
    check(close(layer.weight_gradients()[0], -0.25F) &&
          close(layer.weight_gradients()[1], -0.375F),
          "Sigmoid kare hata zincir kurali");
    const float epsilon = 0.001F;
    layer.weights()[0] = epsilon;
    float e = layer.forward(input)[0] - 1.0F;
    const float plus = 0.5F * e * e;
    layer.weights()[0] = -epsilon;
    e = layer.forward(input)[0] - 1.0F;
    const float minus = 0.5F * e * e;
    layer.weights()[0] = 0.0F;
    check(close(layer.weight_gradients()[0], (plus - minus) / (2 * epsilon), 1.0e-4F),
          "Sigmoid kare hata finite-difference gradient");
    layer.step(0.1F);
    e = layer.forward(input)[0] - 1.0F;
    check(0.5F * e * e < 0.125F, "SGD kare hatayi azaltir");
}

void test_cnn_loss_consistency() {
    Architecture architecture = tiny_architecture(2);
    CNN model(architecture, 23U);
    float image[64]{};
    image[10] = 1.0F;
    const float* o = model.forward(image);
    float expected = 0.0F;
    for (int i = 0; i < 3; i++) {
        const float error = o[i] - (i == 1 ? 1.0F : 0.0F);
        expected += 0.5F * error * error;
    }
    model.zero_grad();
    check(close(model.backward(1), expected, 1.0e-6F),
          "CNN backward yarim kare hata");
    Dataset data(8, 8, 3);
    data.append(image, 1);
    Metrics* metrics = Trainer::evaluate(model, data);
    check(close(metrics->loss, expected, 1.0e-6F),
          "Validation/test ve egitim ayni kayip fonksiyonu");
    delete metrics;
    // Hem ortak FC hem cikis FC gradyanini sayisal turevle dogrula.
    for (int i = 0; i < model.fully_connected_count(); i++) {
        FullyConnectedLayer* fc = model.fully_connected(i);
        const float original = fc->weights()[0];
        const float analytical = fc->weight_gradients()[0];
        const float epsilon = 0.001F;
        fc->weights()[0] = original + epsilon;
        model.forward(image);
        const float plus = model.loss_for_target(1);
        fc->weights()[0] = original - epsilon;
        model.forward(image);
        const float minus = model.loss_for_target(1);
        fc->weights()[0] = original;
        check(close(analytical, (plus - minus) / (2 * epsilon), 2.0e-4F),
              "CNN FC sigmoid finite-difference gradient");
    }
}

void test_max_pooling() {
    MaxPoolingLayer layer(2, 2);
    float input[16] = {1, 2, 3, 4, 5, 9, 7, 8, 1, 3, 2, 6, 4, 5, 8, 7};
    const float* output = layer.forward(input, TensorShape(1, 4, 4));
    check(close(output[0], 9.0F) && close(output[1], 8.0F) &&
          close(output[2], 5.0F) && close(output[3], 8.0F),
          "MaxPool forward ve maksimum indeksleri");
    float upstream[4] = {1, 2, 3, 4};
    float* gradient = layer.backward(upstream);
    check(close(gradient[5], 1.0F) && close(gradient[7], 2.0F) &&
          close(gradient[13], 3.0F) && close(gradient[14], 4.0F),
          "MaxPool backward indeks yonlendirmesi");
}

void test_architectures() {
    float input[64]{};
    input[27] = 1.0F;
    input[28] = 0.5F;
    Architecture two_fc = tiny_architecture(2);
    CNN model_two(two_fc, 11U);
    const float* probabilities = model_two.forward(input);
    bool valid_scores = true;
    for (int i = 0; i < 3; i++)
        valid_scores = valid_scores && probabilities[i] >= 0.0F && probabilities[i] <= 1.0F;
    check(model_two.fully_connected_count() == 2 && valid_scores,
          "3 Conv + 2 FC forward");
    model_two.zero_grad();
    const float loss_two = model_two.backward(1);
    check(isfinite(loss_two), "3 Conv + 2 FC backward");

    Architecture three_fc = tiny_architecture(3);
    CNN model_three(three_fc, 12U);
    probabilities = model_three.forward(input);
    valid_scores = true;
    for (int i = 0; i < 3; i++)
        valid_scores = valid_scores && probabilities[i] >= 0.0F && probabilities[i] <= 1.0F;
    check(model_three.fully_connected_count() == 3 && valid_scores,
          "3 Conv + 3 FC forward");
    model_three.zero_grad();
    const float loss_three = model_three.backward(2);
    check(isfinite(loss_three), "3 Conv + 3 FC backward");

    Architecture default_architecture;
    CNN default_model(default_architecture, 13U);
    float* default_input = new float[784]();
    default_model.forward(default_input);
    check(default_model.convolution(0)->output_height() == 28 &&
          default_model.convolution(1)->output_height() == 14 &&
          default_model.convolution(2)->output_height() == 7 &&
          default_model.fully_connected(0)->input_size() == 3136 &&
          default_model.architecture().output_classes == 36 &&
          default_model.fully_connected(default_model.fully_connected_count() - 1)->output_size() == 36,
          "Varsayilan 28x28 katman boyutlari, 3136 flatten ve 36 sinif");
    delete[] default_input;

    Architecture multi_head = tiny_architecture(2);
    multi_head.output_classes = 36;
    multi_head.separate_output_heads = true;
    CNN shared_model(multi_head, 14U);
    probabilities = shared_model.forward(input);
    // Sifir agirlik ve bias: her sigmoid cikisi 0.5; normalize edilmez.
    for (int h = 1; h <= 2; h++) {
        FullyConnectedLayer* head = shared_model.fully_connected(h);
        for (int i = 0; i < head->weight_count(); i++) head->weights()[i] = 0.0F;
        for (int i = 0; i < head->output_size(); i++) head->biases()[i] = 0.0F;
    }
    probabilities = shared_model.forward(input);
    bool all_half = true;
    for (int i = 0; i < 36; i++) all_half = all_half && close(probabilities[i], 0.5F);
    check(shared_model.fully_connected_count() == 3 && all_half,
          "Ortak govde + iki bagimsiz sigmoid cikis basligi");
    check(close(shared_model.loss_for_target(3), 1.25F) &&
          close(shared_model.loss_for_target(12), 3.25F),
          "Yarim kare hata sadece ilgili 10 veya 26 cikisi toplar");
    shared_model.zero_grad();
    const float digit_loss = shared_model.backward(3);
    shared_model.forward(input);
    const float letter_loss = shared_model.backward(12);
    check(close(digit_loss, 1.25F) && close(letter_loss, 3.25F),
          "Rakam ve harf basliklari ayri backward");
}

void test_model_io() {
    Architecture architecture = tiny_architecture(2);
    CNN model(architecture, 42U);
    float input[64]{};
    input[20] = 0.8F;
    Prediction* before = model.predict(input);
    string names[3] = {"zero", "one", "two"};
    const filesystem::path path = filesystem::temp_directory_path() / "handwriting_cnn_test.model";
    model.save(path.string(), names, 3, "test preprocessing");
    string* loaded_names = nullptr;
    int loaded_count = 0;
    string preprocessing;
    CNN* loaded = CNN::load(path.string(), loaded_names, loaded_count, preprocessing);
    Prediction* after = loaded->predict(input);
    bool same = loaded_count == 3 && preprocessing == "test preprocessing" &&
                before->class_index == after->class_index;
    for (int i = 0; i < 3; ++i) same = same && close(before->probabilities[i], after->probabilities[i], 1.0e-6F);
    check(same, "Model kaydet/yukle round-trip");
    delete before;
    delete after;
    delete loaded;
    delete[] loaded_names;
    filesystem::remove(path);

    // Eski model basligi sigmoid olarak yorumlanmamali.
    {
        ofstream legacy(path, ios::binary);
        legacy.write("HWCNN02", 8);
    }
    bool rejected = false;
    try {
        CNN* old = CNN::load(path.string(), loaded_names, loaded_count, preprocessing);
        delete old;
        delete[] loaded_names;
    } catch (const runtime_error&) {
        rejected = true;
    }
    check(rejected, "Eski softmax model dosyasi reddedilir");
    filesystem::remove(path);

    Architecture heads = tiny_architecture(2);
    heads.output_classes = 36;
    heads.separate_output_heads = true;
    CNN head_model(heads, 43U);
    string head_names[36];
    for (int i = 0; i < 36; ++i) head_names[i] = to_string(i);
    const filesystem::path head_path =
        filesystem::temp_directory_path() / "handwriting_heads_test.model";
    const float* before_heads = head_model.forward(input);
    head_model.save(head_path.string(), head_names, 36, "shared heads");
    loaded_names = nullptr;
    loaded_count = 0;
    CNN* loaded_heads = CNN::load(head_path.string(), loaded_names,
                                  loaded_count, preprocessing);
    const float* loaded_probabilities = loaded_heads->forward(input);
    bool same_heads = true;
    for (int i = 0; i < 36; i++)
        same_heads = same_heads && close(before_heads[i], loaded_probabilities[i], 1.0e-6F);
    check(loaded_heads->has_separate_output_heads() && loaded_count == 36 && same_heads,
          "Iki baslikli model kaydet/yukle round-trip");
    delete loaded_heads;
    delete[] loaded_names;
    filesystem::remove(head_path);
}

void test_preprocessing() {
    uint8_t* canvas = new uint8_t[100 * 100]();
    for (int y = 20; y < 80; ++y) {
        for (int x = 45; x < 55; ++x) canvas[y * 100 + x] = 255;
    }
    float* image = preprocess_canvas(canvas, 100, 100);
    float mass = 0.0F;
    float center_x = 0.0F;
    float center_y = 0.0F;
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            mass += image[y * 28 + x];
            center_x += image[y * 28 + x] * x;
            center_y += image[y * 28 + x] * y;
        }
    }
    center_x /= mass;
    center_y /= mass;
    check(mass > 0.0F && fabs(center_x - 13.5F) < 1.0F &&
          fabs(center_y - 13.5F) < 1.0F,
          "Mouse canvas 28x28 kirpma ve kutle merkezi");
    delete[] image;
    delete[] canvas;
}

void write_big_endian(ostream& stream, uint32_t value) {
    unsigned char bytes[4] = {
        static_cast<unsigned char>((value >> 24U) & 0xFFU),
        static_cast<unsigned char>((value >> 16U) & 0xFFU),
        static_cast<unsigned char>((value >> 8U) & 0xFFU),
        static_cast<unsigned char>(value & 0xFFU)
    };
    stream.write(reinterpret_cast<const char*>(bytes), 4);
}

void test_idx_loader() {
    const filesystem::path directory = filesystem::temp_directory_path();
    const filesystem::path image_path = directory / "pointer_cnn_images.idx3";
    const filesystem::path label_path = directory / "pointer_cnn_labels.idx1";
    {
        ofstream images(image_path, ios::binary);
        write_big_endian(images, 2051U);
        write_big_endian(images, 1U);
        write_big_endian(images, 28U);
        write_big_endian(images, 28U);
        unsigned char pixels[784]{};
        pixels[100] = 255;
        images.write(reinterpret_cast<const char*>(pixels), sizeof(pixels));
    }
    {
        ofstream labels(label_path, ios::binary);
        write_big_endian(labels, 2049U);
        write_big_endian(labels, 1U);
        const unsigned char label = 1;
        labels.write(reinterpret_cast<const char*>(&label), 1);
    }
    DatasetSource source;
    source.images_path = image_path.string();
    source.labels_path = label_path.string();
    source.label_base = 1;
    source.class_offset = 10;
    Dataset* dataset = load_idx_dataset(source, 36);
    check(dataset->size() == 1 && dataset->label(0) == 10 &&
          close(dataset->image(0)[100], 1.0F),
          "IDX okuma, normalizasyon ve sinif offset eslemesi");
    delete dataset;

    source.orientation = Orientation::EmnistTransposeFlipHorizontal;
    dataset = load_idx_dataset(source, 36);
    check(close(dataset->image(0)[16 * 28 + 3], 1.0F) &&
          close(dataset->image(0)[100], 0.0F),
          "EMNIST goruntusu yalnizca transpoz edilir");
    delete dataset;
    filesystem::remove(image_path);
    filesystem::remove(label_path);
}

void test_training_loop() {
    Architecture architecture = tiny_architecture(2);
    CNN model(architecture, 71U);
    Dataset dataset(8, 8, 3);
    float sample[64]{};
    for (int label = 0; label < 3; ++label) {
        memset(sample, 0, sizeof(sample));
        sample[10 + label * 8] = 1.0F;
        sample[11 + label * 8] = 0.7F;
        dataset.append(sample, label);
    }
    TrainingOptions options;
    options.epochs = 1;
    options.learning_rate = 0.005F;
    int report_count = 0;
    progress_events = 0;
    EpochReport* reports = Trainer::train(model, dataset, nullptr, options, report_count,
                                          nullptr, nullptr, capture_progress, nullptr);
    check(report_count == 1 && isfinite(reports[0].training_loss) &&
          reports[0].training_accuracy >= 0.0F,
          "Ornek basina SGD egitim dongusu");
    check(progress_events > 0 && last_progress.processed_samples == dataset.size() &&
          last_progress.total_samples == dataset.size(),
          "Egitim ici canli ilerleme bildirimi");
    Metrics* metrics = Trainer::evaluate(model, dataset);
    check(isfinite(metrics->loss) && metrics->class_count == 3,
          "Test metrikleri ve confusion matrix");
    delete metrics;
    delete[] reports;

    atomic<bool> cancel_requested(true);
    bool cancelled = false;
    try {
        reports = Trainer::train(model, dataset, nullptr, options, report_count,
                                 nullptr, nullptr, nullptr, nullptr, &cancel_requested);
        delete[] reports;
    } catch (const runtime_error&) {
        cancelled = true;
    }
    check(cancelled, "Egitimi guvenli durdurma");
}

void test_single_sample_sgd() {
    Architecture architecture = tiny_architecture(2);
    architecture.output_classes = 36;
    architecture.separate_output_heads = true;
    CNN model(architecture, 93U);
    CNN reference(architecture, 93U);
    Dataset training(8, 8, 36);
    Dataset ordered(8, 8, 36);
    Dataset validation(8, 8, 36);
    float image[64]{};
    image[10] = 1.0F;
    training.append(image, 3);
    ordered.append(image, 3);
    validation.append(image, 3);
    memset(image, 0, sizeof(image));
    image[35] = 1.0F;
    training.append(image, 12);
    ordered.append(image, 12);
    validation.append(image, 12);

    TrainingOptions options;
    options.epochs = 1;
    options.cpu_threads = 2;
    options.learning_rate = 0.005F;
    ordered.shuffle(options.shuffle_seed);
    bool inactive_head_unchanged = true;
    for (size_t sample = 0; sample < ordered.size(); sample++) {
        const int truth = ordered.label(sample);
        FullyConnectedLayer* inactive = reference.fully_connected(truth < 10 ? 2 : 1);
        float* before = new float[inactive->weight_count()];
        float* before_bias = new float[inactive->output_size()];
        memcpy(before, inactive->weights(), sizeof(float) * inactive->weight_count());
        memcpy(before_bias, inactive->biases(), sizeof(float) * inactive->output_size());
        reference.zero_grad();
        reference.forward(ordered.image(sample));
        reference.backward(truth);
        reference.step(options.learning_rate, truth);
        inactive_head_unchanged = inactive_head_unchanged &&
            memcmp(before, inactive->weights(), sizeof(float) * inactive->weight_count()) == 0 &&
            memcmp(before_bias, inactive->biases(), sizeof(float) * inactive->output_size()) == 0;
        delete[] before;
        delete[] before_bias;
    }
    check(inactive_head_unchanged, "SGD yalnizca ilgili cikis basligini gunceller");

    int report_count = 0;
    EpochReport* reports = Trainer::train(model, training, &validation, options, report_count);
    bool matches = true;
    for (int i = 0; i < 3; i++) {
        ConvolutionLayer* actual = model.convolution(i);
        ConvolutionLayer* expected = reference.convolution(i);
        for (int j = 0; j < actual->weight_count(); j++) {
            matches = matches && close(actual->weights()[j], expected->weights()[j], 1.0e-6F);
        }
        for (int j = 0; j < actual->output_channels(); j++) {
            matches = matches && close(actual->biases()[j], expected->biases()[j], 1.0e-6F);
        }
    }
    for (int i = 0; i < model.fully_connected_count(); i++) {
        FullyConnectedLayer* actual = model.fully_connected(i);
        FullyConnectedLayer* expected = reference.fully_connected(i);
        for (int j = 0; j < actual->weight_count(); j++) {
            matches = matches && close(actual->weights()[j], expected->weights()[j], 1.0e-6F);
        }
        for (int j = 0; j < actual->output_size(); j++) {
            matches = matches && close(actual->biases()[j], expected->biases()[j], 1.0e-6F);
        }
    }
    check(matches, "Trainer ornek basina SGD ile ayni parametreleri uretir; validation degistirmez");
    check(report_count == 1 && isfinite(reports[0].validation_loss) &&
          reports[0].validation_accuracy >= 0.0F && reports[0].validation_accuracy <= 100.0F,
          "Ornek basina SGD sonrasinda validation");
    delete[] reports;
}

void test_three_way_split_and_feature_maps() {
    Dataset source(8, 8, 3);
    float image[64]{};
    for (int i = 0; i < 100; ++i) {
        image[i % 64] = 1.0F;
        source.append(image, i % 3);
        image[i % 64] = 0.0F;
    }
    Dataset* training = nullptr;
    Dataset* validation = nullptr;
    Dataset* test = nullptr;
    split_dataset_three_way(source, 0.1F, 0.1F, 42U,
                            training, validation, test);
    check(training->size() == 80 && validation->size() == 10 && test->size() == 10,
          "Dataset %80/%10/%10 bolme");

    Architecture architecture = tiny_architecture(2);
    CNN model(architecture, 99U);
    model.forward(test->image(0));
    const filesystem::path directory =
        filesystem::temp_directory_path() / "handwriting_feature_map_test";
    FeatureMapExporter::export_all(model, directory.string(), "unit");
    const bool files_exist =
        filesystem::file_size(directory / "unit_conv1.bmp") > 54U &&
        filesystem::file_size(directory / "unit_conv2.bmp") > 54U &&
        filesystem::file_size(directory / "unit_conv3.bmp") > 54U;
    check(files_exist, "Uc convolution katmani feature map BMP ciktilari");
    filesystem::remove_all(directory);
    delete training;
    delete validation;
    delete test;
}

void test_training_history_csv() {
    EpochReport reports[2] = {
        {1, 1.25F, 40.0F, 1.5F, 35.0F},
        {2, 0.75F, 70.0F, 0.9F, 65.0F}
    };
    const filesystem::path path =
        filesystem::temp_directory_path() / "handwriting_history_test.csv";
    save_training_history(path.string(), reports, 2);
    int count = 0;
    EpochReport* loaded = load_training_history(path.string(), count);
    check(count == 2 && loaded[1].epoch == 2 &&
          close(loaded[1].training_loss, 0.75F) &&
          close(loaded[1].validation_accuracy, 65.0F),
          "Egitim gecmisi CSV kaydet/yukle");
    check(history_path_for_model("models/shared.model") ==
              (filesystem::path("models") / "shared_history.csv").string(),
          "Model yolundan egitim gecmisi yolu");
    delete[] loaded;
    filesystem::remove(path);
}

#ifdef HANDWRITING_HAS_CUDA
void test_cuda_training_loop() {
    string device_name;
    string reason;
    if (!CudaTrainer::is_available(device_name, reason)) {
        cout << "[SKIP] CUDA egitim testi: " << reason << '\n';
        return;
    }
    Architecture architecture = tiny_architecture(2);
    CNN model(architecture, 91U);
    Dataset dataset(8, 8, 3);
    float sample[64]{};
    for (int label = 0; label < 3; ++label) {
        memset(sample, 0, sizeof(sample));
        sample[8 + label * 9] = 1.0F;
        dataset.append(sample, label);
    }
    TrainingOptions options;
    options.epochs = 1;
    options.learning_rate = 0.001F;
    int report_count = 0;
    EpochReport* reports = CudaTrainer::train(
        model, dataset, nullptr, options, report_count);
    check(report_count == 1 && isfinite(reports[0].training_loss),
          "CUDA forward/backward/SGD egitim dongusu");
    delete[] reports;

    Architecture multi_head = tiny_architecture(2);
    multi_head.output_classes = 36;
    multi_head.separate_output_heads = true;
    CNN multi_head_model(multi_head, 92U);
    Dataset multi_head_dataset(8, 8, 36);
    memset(sample, 0, sizeof(sample));
    sample[10] = 1.0F;
    multi_head_dataset.append(sample, 3);
    memset(sample, 0, sizeof(sample));
    sample[35] = 1.0F;
    multi_head_dataset.append(sample, 12);
    reports = CudaTrainer::train(
        multi_head_model, multi_head_dataset, nullptr, options, report_count);
    check(report_count == 1 && isfinite(reports[0].training_loss),
          "CUDA ortak govde + ayri rakam/harf basliklari");
    delete[] reports;
}
#endif

}  // namespace

int main() {
    try {
        test_indexing();
        test_convolution_forward_and_gradient();
        test_convolution_and_relu_are_separate();
        test_dense_forward_and_gradient();
        test_sigmoid_squared_error();
        test_cnn_loss_consistency();
        test_max_pooling();
        test_architectures();
        test_model_io();
        test_preprocessing();
        test_idx_loader();
        test_training_loop();
        test_single_sample_sgd();
        test_three_way_split_and_feature_maps();
        test_training_history_csv();
#ifdef HANDWRITING_HAS_CUDA
        test_cuda_training_loop();
#endif
    } catch (const exception& error) {
        cerr << "Beklenmeyen test hatasi: " << error.what() << '\n';
        ++failed;
    }
    cout << "Passed: " << passed << ", Failed: " << failed << '\n';
    return failed == 0 ? 0 : 1;
}
