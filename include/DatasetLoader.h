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

    std::size_t size() const { return ornek_sayisi_; }
    bool empty() const { return ornek_sayisi_ == 0; }
    int rows() const { return satir_sayisi_; }
    int cols() const { return sutun_sayisi_; }
    int classes() const { return sinif_sayisi_; }
    const float* image(std::size_t index) const;
    int label(std::size_t index) const;
    float* images() { return goruntuler_; }
    int* labels() { return etiketler_; }
    const float* images() const { return goruntuler_; }
    const int* labels() const { return etiketler_; }

    void append(const float* image, int label);
    void append(const Dataset& diger);
    void shuffle(std::uint32_t rastgelelik_tohumu);

private:
    int satir_sayisi_;
    int sutun_sayisi_;
    int sinif_sayisi_;
    std::size_t ornek_sayisi_;
    std::size_t kapasite_;
    float* goruntuler_;
    int* etiketler_;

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

Dataset* load_idx_dataset(const DatasetSource& kaynak, int toplam_sinif_sayisi);
Dataset* load_manifest_dataset(const std::string& manifest_path, int toplam_sinif_sayisi);
void split_dataset(const Dataset& kaynak, float validation_ratio, std::uint32_t rastgelelik_tohumu,
                   Dataset*& training, Dataset*& validation);
void split_dataset_three_way(const Dataset& kaynak, float validation_ratio,
                             float test_ratio, std::uint32_t rastgelelik_tohumu,
                             Dataset*& training, Dataset*& validation,
                             Dataset*& test);
std::string* load_class_names(const std::string& path, int beklenen_sayi);
Orientation parse_orientation(const std::string& text);

}  // namespace handwriting
