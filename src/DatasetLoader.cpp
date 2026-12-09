#include "DatasetLoader.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace handwriting {
namespace {

std::uint32_t read_big_endian_u32(std::istream& stream) {
    unsigned char bytes[4]{};
    stream.read(reinterpret_cast<char*>(bytes), 4);
    if (!stream) {
        throw std::runtime_error("IDX basligi eksik");
    }
    return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
           (static_cast<std::uint32_t>(bytes[1]) << 16U) |
           (static_cast<std::uint32_t>(bytes[2]) << 8U) |
           static_cast<std::uint32_t>(bytes[3]);
}

std::string trim(const std::string& text) {
    std::size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) {
        ++first;
    }
    std::size_t last = text.size();
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
        --last;
    }
    return text.substr(first, last - first);
}

}  // namespace

Dataset::Dataset(int rows, int cols, int classes)
    : rows_(rows), cols_(cols), classes_(classes), sample_count_(0), capacity_(0),
      images_(nullptr), labels_(nullptr) {
    if (rows <= 0 || cols <= 0 || classes <= 1) {
        throw std::invalid_argument("Dataset boyutu gecersiz");
    }
}

Dataset::~Dataset() {
    delete[] images_;
    delete[] labels_;
}

const float* Dataset::image(std::size_t index) const {
    if (index >= sample_count_) {
        throw std::out_of_range("Ornek indeksi gecersiz");
    }
    return images_ + index * static_cast<std::size_t>(rows_ * cols_);
}

int Dataset::label(std::size_t index) const {
    if (index >= sample_count_) {
        throw std::out_of_range("Etiket indeksi gecersiz");
    }
    return labels_[index];
}

void Dataset::reserve(std::size_t capacity) {
    if (capacity <= capacity_) {
        return;
    }
    float* new_images = new float[capacity * static_cast<std::size_t>(rows_ * cols_)];
    int* new_labels = new int[capacity];
    if (sample_count_ > 0) {
        std::memcpy(new_images, images_, sizeof(float) * sample_count_ * rows_ * cols_);
        std::memcpy(new_labels, labels_, sizeof(int) * sample_count_);
    }
    delete[] images_;
    delete[] labels_;
    images_ = new_images;
    labels_ = new_labels;
    capacity_ = capacity;
}

void Dataset::append(const float* image_data, int image_label) {
    if (!image_data) {
        throw std::invalid_argument("Dataset resmi null");
    }
    if (image_label < 0 || image_label >= classes_) {
        throw std::out_of_range("Dataset etiketi sinif araligi disinda");
    }
    if (sample_count_ == capacity_) {
        reserve(capacity_ == 0 ? 256 : capacity_ * 2);
    }
    const std::size_t pixels = rows_ * cols_;
    std::memcpy(images_ + sample_count_ * pixels, image_data, sizeof(float) * pixels);
    labels_[sample_count_] = image_label;
    ++sample_count_;
}

void Dataset::append(const Dataset& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_ || classes_ != other.classes_) {
        throw std::invalid_argument("Dataset boyutlari uyusmuyor");
    }
    reserve(sample_count_ + other.sample_count_);
    const std::size_t pixels = rows_ * cols_;
    std::memcpy(images_ + sample_count_ * pixels, other.images_,
                sizeof(float) * other.sample_count_ * pixels);
    std::memcpy(labels_ + sample_count_, other.labels_, sizeof(int) * other.sample_count_);
    sample_count_ += other.sample_count_;
}

void Dataset::shuffle(std::uint32_t seed) {
    if (sample_count_ < 2) {
        return;
    }
    std::mt19937 generator(seed);
    const std::size_t pixels = rows_ * cols_;
    float* temporary = new float[pixels];
    for (std::size_t i = sample_count_ - 1; i > 0; --i) {
        std::uniform_int_distribution<std::size_t> distribution(0, i);
        const std::size_t j = distribution(generator);
        if (i == j) {
            continue;
        }
        float* first = images_ + i * pixels;
        float* second = images_ + j * pixels;
        std::memcpy(temporary, first, sizeof(float) * pixels);
        std::memcpy(first, second, sizeof(float) * pixels);
        std::memcpy(second, temporary, sizeof(float) * pixels);
        std::swap(labels_[i], labels_[j]);
    }
    delete[] temporary;
}

DatasetSource::DatasetSource()
    : label_base(0), class_offset(0), orientation(Orientation::None), limit(0) {}

Dataset* load_idx_dataset(const DatasetSource& source, int total_classes) {
    std::ifstream images(source.images_path, std::ios::binary);
    std::ifstream labels(source.labels_path, std::ios::binary);
    if (!images) {
        throw std::runtime_error("IDX resim dosyasi acilamadi: " + source.images_path);
    }
    if (!labels) {
        throw std::runtime_error("IDX etiket dosyasi acilamadi: " + source.labels_path);
    }

    const std::uint32_t image_magic = read_big_endian_u32(images);
    const std::uint32_t image_count = read_big_endian_u32(images);
    const std::uint32_t rows = read_big_endian_u32(images);
    const std::uint32_t cols = read_big_endian_u32(images);
    const std::uint32_t label_magic = read_big_endian_u32(labels);
    const std::uint32_t label_count = read_big_endian_u32(labels);
    if (image_magic != 2051U || label_magic != 2049U) {
        throw std::runtime_error("IDX magic number gecersiz");
    }
    if (image_count != label_count) {
        throw std::runtime_error("IDX resim ve etiket sayilari farkli");
    }
    if (rows != 28U || cols != 28U) {
        throw std::runtime_error("CNN yalnizca 28x28 girdi bekliyor");
    }

    std::size_t count = image_count;
    if (source.limit > 0 && source.limit < count) {
        count = source.limit;
    }
    Dataset* dataset = new Dataset(static_cast<int>(rows), static_cast<int>(cols), total_classes);
    unsigned char* raw = new unsigned char[rows * cols];
    float* normalized = new float[rows * cols];
    try {
        for (std::size_t sample = 0; sample < count; sample++) {
            unsigned char raw_label = 0;
            images.read(reinterpret_cast<char*>(raw), rows * cols);
            labels.read(reinterpret_cast<char*>(&raw_label), 1);
            if (!images || !labels) {
                throw std::runtime_error("IDX dosyasi beklenenden kisa");
            }
            const int mapped_label = static_cast<int>(raw_label) - source.label_base + source.class_offset;
            if (mapped_label < 0 || mapped_label >= total_classes) {
                throw std::runtime_error("IDX etiketi model sinif eslemesinin disinda");
            }
            if (source.orientation == Orientation::None) {
                for (std::size_t p = 0; p < rows * cols; p++) {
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

Dataset* load_manifest_dataset(const std::string& manifest_path, int total_classes) {
    std::ifstream stream(manifest_path);
    if (!stream) {
        throw std::runtime_error("Manifest acilamadi: " + manifest_path);
    }
    Dataset* dataset = new Dataset(28, 28, total_classes);
    float* pixels = new float[784];
    std::string line;
    int line_number = 0;
    try {
        while (std::getline(stream, line)) {
            ++line_number;
            line = trim(line);
            if (line.empty() || line[0] == '#') {
                continue;
            }
            std::istringstream row(line);
            int label = -1;
            row >> label;
            for (int i = 0; i < 784; i++) {
                float value = 0.0F;
                if (!(row >> value)) {
                    throw std::runtime_error("Manifest satirinda 784 piksel yok: " + std::to_string(line_number));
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

void split_dataset(const Dataset& source, float validation_ratio, std::uint32_t seed,
                   Dataset*& training, Dataset*& validation) {
    if (validation_ratio <= 0.0F || validation_ratio >= 1.0F) {
        throw std::invalid_argument("Validation orani 0 ile 1 arasinda olmali");
    }
    training = new Dataset(source.rows(), source.cols(), source.classes());
    validation = new Dataset(source.rows(), source.cols(), source.classes());
    std::size_t* indices = new std::size_t[source.size()];
    for (std::size_t i = 0; i < source.size(); i++) {
        indices[i] = i;
    }
    std::mt19937 generator(seed);
    std::shuffle(indices, indices + source.size(), generator);
    const std::size_t validation_count = source.size() * validation_ratio;
    for (std::size_t i = 0; i < source.size(); i++) {
        Dataset* target = i < validation_count ? validation : training;
        target->append(source.image(indices[i]), source.label(indices[i]));
    }
    delete[] indices;
}

void split_dataset_three_way(const Dataset& source, float validation_ratio,
                             float test_ratio, std::uint32_t seed,
                             Dataset*& training, Dataset*& validation,
                             Dataset*& test) {
    if (validation_ratio <= 0.0F || test_ratio <= 0.0F ||
        validation_ratio + test_ratio >= 1.0F) {
        throw std::invalid_argument(
            "Validation ve test oranlari pozitif olmali; toplamlari 1'den kucuk olmali");
    }
    training = new Dataset(source.rows(), source.cols(), source.classes());
    validation = new Dataset(source.rows(), source.cols(), source.classes());
    test = new Dataset(source.rows(), source.cols(), source.classes());
    std::size_t* indices = new std::size_t[source.size()];
    for (std::size_t i = 0; i < source.size(); i++) {
        indices[i] = i;
    }
    std::mt19937 generator(seed);
    std::shuffle(indices, indices + source.size(), generator);
    const std::size_t validation_count =
        static_cast<std::size_t>(source.size() * validation_ratio);
    const std::size_t test_count =
        static_cast<std::size_t>(source.size() * test_ratio);
    for (std::size_t i = 0; i < source.size(); i++) {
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

std::string* load_class_names(const std::string& path, int expected_count) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("Sinif listesi acilamadi: " + path);
    }
    std::string* names = new std::string[expected_count];
    std::string line;
    int count = 0;
    while (std::getline(stream, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') {
            continue;
        }
        if (count >= expected_count) {
            delete[] names;
            throw std::runtime_error("Sinif listesinde beklenenden fazla satir var");
        }
        names[count++] = line;
    }
    if (count != expected_count) {
        delete[] names;
        throw std::runtime_error("Sinif listesi tam olarak " + std::to_string(expected_count) + " ad icermeli");
    }
    return names;
}

Orientation parse_orientation(const std::string& text) {
    if (text == "none") {
        return Orientation::None;
    }
    if (text == "emnist" || text == "emnist_transpose" ||
        text == "emnist_transpose_flip_horizontal") {
        return Orientation::EmnistTransposeFlipHorizontal;
    }
    throw std::invalid_argument("Bilinmeyen goruntu yonelimi: " + text);
}

}  // namespace handwriting
