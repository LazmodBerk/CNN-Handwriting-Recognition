#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace handwriting {

using std::size_t;
using std::string;
using std::uint32_t;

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

    size_t size() const { return sample_count_; }               // veri setindeki örnek sayısını döndürür
    bool empty() const { return sample_count_ == 0; }
    int rows() const { return rows_; }
    int cols() const { return cols_; }
    int classes() const { return classes_; }
    const float* image(size_t index) const;
    int label(size_t index) const;
    float* images() { return images_; }
    int* labels() { return labels_; }
    const float* images() const { return images_; }
    const int* labels() const { return labels_; }

    void append(const float* image, int label);
    void append(const Dataset& other);
    void shuffle(uint32_t seed);

private:
    int rows_;
    int cols_;
    int classes_;
    size_t sample_count_;                           // veri setindeki örnek sayısı
    size_t capacity_;
    float* images_;
    int* labels_;

    void reserve(size_t capacity);
};

struct DatasetSource {
    string images_path;
    string labels_path;
    int label_base;
    int class_offset;
    Orientation orientation;
    size_t limit;

    DatasetSource();
};

Dataset* load_idx_dataset(const DatasetSource& source, int total_classes);
Dataset* load_manifest_dataset(const string& manifest_path, int total_classes);
void split_dataset(const Dataset& source, float validation_ratio, uint32_t seed,
                   Dataset*& training, Dataset*& validation);
void split_dataset_three_way(const Dataset& source, float validation_ratio,
                             float test_ratio, uint32_t seed,
                             Dataset*& training, Dataset*& validation,
                             Dataset*& test);
string* load_class_names(const string& path, int expected_count);
Orientation parse_orientation(const string& text);

}  // namespace handwriting
