#include "DatasetLoader.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace handwriting {

using namespace std;
namespace {

uint32_t read_big_endian_u32(istream& stream) {
    unsigned char bytes[4]{};
    stream.read(reinterpret_cast<char*>(bytes), 4);
    if (!stream) {
        throw runtime_error("IDX basligi eksik");
    }
    return (static_cast<uint32_t>(bytes[0]) << 24U) |
           (static_cast<uint32_t>(bytes[1]) << 16U) |
           (static_cast<uint32_t>(bytes[2]) << 8U) |
           static_cast<uint32_t>(bytes[3]);
}

string trim(const string& text) {
    size_t first = 0;
    while (first < text.size() && isspace(static_cast<unsigned char>(text[first]))) {
        ++first;
    }
    size_t last = text.size();
    while (last > first && isspace(static_cast<unsigned char>(text[last - 1]))) {
        --last;
    }
    return text.substr(first, last - first);
}

// Ham piksel dizisini [0,1]'e cevir; EMNIST icin ayni transpose islemi.
void normalize_image(const unsigned char* raw, float* normalized,
                     uint32_t rows, uint32_t cols, Orientation orientation) {
    if (orientation == Orientation::None) {
        for (size_t p = 0; p < rows * cols; p++) {
            normalized[p] = raw[p] / 255.0F;
        }
    } else {
        // EMNIST IDX goruntuleri sutun/satir sirasi ters yazilmistir.
        // Dik karakteri elde etmek icin gereken islem yalnizca transpozdur.
        for (int y = 0; y < static_cast<int>(rows); y++) {
            for (int x = 0; x < static_cast<int>(cols); x++) {
                const int source_index = x * static_cast<int>(cols) + y;
                normalized[y * static_cast<int>(cols) + x] = raw[source_index] / 255.0F;
            }
        }
    }
}

}  // namespace

Dataset::Dataset(int rows, int cols, int classes)
    : rows_(rows), cols_(cols), classes_(classes), sample_count_(0), capacity_(0),
      images_(nullptr), labels_(nullptr) {
    if (rows <= 0 || cols <= 0 || classes <= 1) {
        throw invalid_argument("Dataset boyutu gecersiz");
    }
}

Dataset::~Dataset() {
    delete[] images_;
    delete[] labels_;
}

const float* Dataset::image(size_t index) const {               // veri setindeki belirli bir indeksteki görüntününü başlangıç adresini döndürür
    if (index >= sample_count_) {
        throw out_of_range("Ornek indeksi gecersiz");
    }
    return images_ + index * static_cast<size_t>(rows_ * cols_);
}

int Dataset::label(size_t index) const {                        
    if (index >= sample_count_) {
        throw out_of_range("Etiket indeksi gecersiz");
    }
    return labels_[index];
}
                                                                // capacity, istenen yeni kapasite; capacity_ ise mevcut kapasite
void Dataset::reserve(size_t capacity) {
    if (capacity <= capacity_) {
        return;
    }
    float* new_images = new float[capacity * static_cast<size_t>(rows_ * cols_)];
    int* new_labels = new int[capacity];
    if (sample_count_ > 0) {
        memcpy(new_images, images_, sizeof(float) * sample_count_ * rows_ * cols_);
        memcpy(new_labels, labels_, sizeof(int) * sample_count_);
    }
    delete[] images_;
    delete[] labels_;
    images_ = new_images;
    labels_ = new_labels;
    capacity_ = capacity;
}

void Dataset::append(const float* image_data, int image_label) {                        // veri setine yeni görüntü ve etiketini ekler
    if (!image_data) {
        throw invalid_argument("Dataset resmi null");
    }
    if (image_label < 0 || image_label >= classes_) {
        throw out_of_range("Dataset etiketi sinif araligi disinda");
    }
    if (sample_count_ == capacity_) {
        reserve(capacity_ == 0 ? 256 : capacity_ * 2);
    }
    const size_t pixels = rows_ * cols_;
    memcpy(images_ + sample_count_ * pixels, image_data, sizeof(float) * pixels);
    labels_[sample_count_] = image_label;
    ++sample_count_;
}

void Dataset::append(const Dataset& other) {                                              // herhangi bir veri setine başka bir veri setini ekler
    if (rows_ != other.rows_ || cols_ != other.cols_ || classes_ != other.classes_) {
        throw invalid_argument("Dataset boyutlari uyusmuyor");
    }
    reserve(sample_count_ + other.sample_count_);
    const size_t pixels = rows_ * cols_;
    memcpy(images_ + sample_count_ * pixels, other.images_,
                sizeof(float) * other.sample_count_ * pixels);
    memcpy(labels_ + sample_count_, other.labels_, sizeof(int) * other.sample_count_);
    sample_count_ += other.sample_count_;
}

void Dataset::shuffle(uint32_t seed) {                          // veri setindeki örnekleri rastgele karıştırır
    if (sample_count_ < 2) {
        return;
    }
    mt19937 generator(seed);
    const size_t pixels = rows_ * cols_;
    float* temporary = new float[pixels];
    for (size_t i = sample_count_ - 1; i > 0; --i) {
        uniform_int_distribution<size_t> distribution(0, i);
        const size_t j = distribution(generator);
        if (i == j) {
            continue;
        }
        float* first = images_ + i * pixels;
        float* second = images_ + j * pixels;
        memcpy(temporary, first, sizeof(float) * pixels);
        memcpy(first, second, sizeof(float) * pixels);
        memcpy(second, temporary, sizeof(float) * pixels);
        swap(labels_[i], labels_[j]);
    }
    delete[] temporary;
}

DatasetSource::DatasetSource()
    : label_base(0), class_offset(0), orientation(Orientation::None), limit(0) {}

Dataset* load_idx_dataset(const DatasetSource& source, int total_classes) {
    ifstream images(source.images_path, ios::binary);
    ifstream labels(source.labels_path, ios::binary);
    if (!images) {
        throw runtime_error("IDX resim dosyasi acilamadi: " + source.images_path);
    }
    if (!labels) {
        throw runtime_error("IDX etiket dosyasi acilamadi: " + source.labels_path);
    }

    const uint32_t image_magic = read_big_endian_u32(images);
    const uint32_t image_count = read_big_endian_u32(images);
    const uint32_t rows = read_big_endian_u32(images);
    const uint32_t cols = read_big_endian_u32(images);
    const uint32_t label_magic = read_big_endian_u32(labels);
    const uint32_t label_count = read_big_endian_u32(labels);
    if (image_magic != 2051U || label_magic != 2049U) {
        throw runtime_error("IDX magic number gecersiz");
    }
    if (image_count != label_count) {
        throw runtime_error("IDX resim ve etiket sayilari farkli");
    }
    if (rows != 28U || cols != 28U) {
        throw runtime_error("CNN yalnizca 28x28 girdi bekliyor");
    }

    size_t count = image_count;
    if (source.limit > 0 && source.limit < count) {
        count = source.limit;
    }
    Dataset* dataset = new Dataset(static_cast<int>(rows), static_cast<int>(cols), total_classes);
    unsigned char* raw = new unsigned char[rows * cols];
    float* normalized = new float[rows * cols];
    try {
        for (size_t sample = 0; sample < count; sample++) {
            unsigned char raw_label = 0;
            images.read(reinterpret_cast<char*>(raw), rows * cols);
            labels.read(reinterpret_cast<char*>(&raw_label), 1);
            if (!images || !labels) {
                throw runtime_error("IDX dosyasi beklenenden kisa");
            }
            const int mapped_label = static_cast<int>(raw_label) - source.label_base + source.class_offset;
            if (mapped_label < 0 || mapped_label >= total_classes) {
                throw runtime_error("IDX etiketi model sinif eslemesinin disinda");
            }
            normalize_image(raw, normalized, rows, cols, source.orientation);
            dataset->append(normalized, mapped_label);
        }
    } catch (...) {
        delete[] raw;
        delete[] normalized;
        delete dataset;
        throw;
    }
    delete[] raw;
    delete[] normalized;
    return dataset;
}

Dataset* load_manifest_dataset(const string& manifest_path, int total_classes) {
    ifstream stream(manifest_path);
    if (!stream) {
        throw runtime_error("Manifest acilamadi: " + manifest_path);
    }
    Dataset* dataset = new Dataset(28, 28, total_classes);
    float* pixels = new float[784];
    string line;
    int line_number = 0;
    try {
        while (getline(stream, line)) {
            ++line_number;
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            istringstream row(line);
            int label = -1;
            row >> label;
            for (int i = 0; i < 784; i++) {
                float value = 0.0F;
                if (!(row >> value)) {
                    throw runtime_error("Manifest satirinda 784 piksel yok: " + to_string(line_number));
                }
                pixels[i] = value > 1.0F ? value / 255.0F : value;
            }
            dataset->append(pixels, label);
        }
    } catch (...) {
        delete[] pixels;
        delete dataset;
        throw;
    }
    delete[] pixels;
    return dataset;
}

void split_dataset(const Dataset& source, float validation_ratio, uint32_t seed,
                   Dataset*& training, Dataset*& validation) {
    if (validation_ratio <= 0.0F || validation_ratio >= 1.0F) {
        throw invalid_argument("Validation orani 0 ile 1 arasinda olmali");
    }
    training = new Dataset(source.rows(), source.cols(), source.classes());
    validation = new Dataset(source.rows(), source.cols(), source.classes());
    size_t* indices = new size_t[source.size()];
    for (size_t i = 0; i < source.size(); i++) {
        indices[i] = i;
    }
    mt19937 generator(seed);
    shuffle(indices, indices + source.size(), generator);
    const size_t validation_count = source.size() * validation_ratio;
    for (size_t i = 0; i < source.size(); i++) {
        Dataset* target = i < validation_count ? validation : training;
        target->append(source.image(indices[i]), source.label(indices[i]));
    }
    delete[] indices;
}

void split_dataset_three_way(const Dataset& source, float validation_ratio,
                             float test_ratio, uint32_t seed,
                             Dataset*& training, Dataset*& validation,
                             Dataset*& test) {
    if (validation_ratio <= 0.0F || test_ratio <= 0.0F ||
        validation_ratio + test_ratio >= 1.0F) {
        throw invalid_argument(
            "Validation ve test oranlari pozitif olmali; toplamlari 1'den kucuk olmali");
    }
    training = new Dataset(source.rows(), source.cols(), source.classes());
    validation = new Dataset(source.rows(), source.cols(), source.classes());
    test = new Dataset(source.rows(), source.cols(), source.classes());
    size_t* indices = new size_t[source.size()];
    for (size_t i = 0; i < source.size(); i++) {
        indices[i] = i;
    }
    mt19937 generator(seed);
    shuffle(indices, indices + source.size(), generator);
    const size_t validation_count =
        static_cast<size_t>(source.size() * validation_ratio);
    const size_t test_count =
        static_cast<size_t>(source.size() * test_ratio);
    for (size_t i = 0; i < source.size(); i++) {
        Dataset* target = nullptr;
        if (i < validation_count) {
            target = validation;
        }
        else if (i < validation_count + test_count) {
            target = test;
        }
        else target = training;
        target->append(source.image(indices[i]), source.label(indices[i]));
    }
    delete[] indices;
}

string* load_class_names(const string& path, int expected_count) {
    ifstream stream(path);
    if (!stream) {
        throw runtime_error("Sinif listesi acilamadi: " + path);
    }
    string* names = new string[expected_count];
    string line;
    int count = 0;
    while (getline(stream, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (count >= expected_count) {
            delete[] names;
            throw runtime_error("Sinif listesinde beklenenden fazla satir var");
        }
        names[count++] = line;
    }
    if (count != expected_count) {
        delete[] names;
        throw runtime_error("Sinif listesi tam olarak " + to_string(expected_count) + " ad icermeli");
    }
    return names;
}

Orientation parse_orientation(const string& text) {
    if (text == "none") {
        return Orientation::None;
    }
    if (text == "emnist" || text == "emnist_transpose" ||
        text == "emnist_transpose_flip_horizontal") {
        return Orientation::EmnistTransposeFlipHorizontal;
    }
    throw invalid_argument("Bilinmeyen goruntu yonelimi: " + text);
}

}  // namespace handwriting
