#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace handwriting {

enum class Orientation {
    None,
    EmnistTransposeFlipHorizontal
};

class Dataset {
public:
    Dataset(int rows = 28, int cols = 28, int classes = 36);
    ~Dataset();

    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;

    std::size_t size() const { return sample_count_; }
    bool empty() const { return sample_count_ == 0; }
    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int classes() const { return classes_; }
    const float* image(std::size_t index) const;
    int label(std::size_t index) const;
    float* images() { return images_; }
    int* labels() { return labels_; }
    const float* images() const { return images_; }
    const int* labels() const { return labels_; }

    void append(const float* image, int label);
    void append(const Dataset& other);
    void shuffle(std::uint32_t seed);

private:
    int rows_;
    int cols_;
    int classes_;
    std::size_t sample_count_;
    std::size_t capacity_;
    float* images_;
    int* labels_;

    void reserve(std::size_t capacity);
};

struct DatasetSource {
    std::string images_path;
    std::string labels_path;
    int label_base;
    int class_offset;
    Orientation orientation;
    std::size_t limit;

    DatasetSource();
};

Dataset* load_idx_dataset(const DatasetSource& source, int total_classes);
Dataset* load_manifest_dataset(const std::string& manifest_path, int total_classes);
void split_dataset(const Dataset& source, float validation_ratio, std::uint32_t seed,
                   Dataset*& training, Dataset*& validation);
void split_dataset_three_way(const Dataset& source, float validation_ratio,
                             float test_ratio, std::uint32_t seed,
                             Dataset*& training, Dataset*& validation,
                             Dataset*& test);
std::string* load_class_names(const std::string& path, int expected_count);
Orientation parse_orientation(const std::string& text);

}  // namespace handwriting
