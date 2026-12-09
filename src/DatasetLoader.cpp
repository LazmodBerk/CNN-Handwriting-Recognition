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

std::uint32_t read_big_endian_u32(std::istream& dosya_akisi) {
    unsigned char baytlar[4]{};
    dosya_akisi.read(reinterpret_cast<char*>(baytlar), 4);
    if (!dosya_akisi) {
        throw std::runtime_error("IDX basligi eksik");
    }
    return (static_cast<std::uint32_t>(baytlar[0]) << 24U) |
           (static_cast<std::uint32_t>(baytlar[1]) << 16U) |
           (static_cast<std::uint32_t>(baytlar[2]) << 8U) |
           static_cast<std::uint32_t>(baytlar[3]);
}

std::string trim(const std::string& metin) {
    std::size_t first = 0;
    while (first < metin.size() && std::isspace(static_cast<unsigned char>(metin[first]))) {
        ++first;
    }
    std::size_t last = metin.size();
    while (last > first && std::isspace(static_cast<unsigned char>(metin[last - 1]))) {
        --last;
    }
    return metin.substr(first, last - first);
}

}  // namespace

Dataset::Dataset(int rows, int cols, int classes)
    : satir_sayisi_(rows), sutun_sayisi_(cols), sinif_sayisi_(classes), ornek_sayisi_(0), kapasite_(0),
      goruntuler_(nullptr), etiketler_(nullptr) {
    if (rows <= 0 || cols <= 0 || classes <= 1) {
        throw std::invalid_argument("Dataset boyutu gecersiz");
    }
}

Dataset::~Dataset() {
    delete[] goruntuler_;
    delete[] etiketler_;
}

const float* Dataset::image(std::size_t indeks) const {
    if (indeks >= ornek_sayisi_) {
        throw std::out_of_range("Ornek indeksi gecersiz");
    }
    return goruntuler_ + indeks * static_cast<std::size_t>(satir_sayisi_ * sutun_sayisi_);
}

int Dataset::label(std::size_t indeks) const {
    if (indeks >= ornek_sayisi_) {
        throw std::out_of_range("Etiket indeksi gecersiz");
    }
    return etiketler_[indeks];
}

void Dataset::reserve(std::size_t kapasite) {
    if (kapasite <= kapasite_) {
        return;
    }
    float* yeni_goruntuler = new float[kapasite * static_cast<std::size_t>(satir_sayisi_ * sutun_sayisi_)];
    int* yeni_etiketler = new int[kapasite];
    if (ornek_sayisi_ > 0) {
        std::memcpy(yeni_goruntuler, goruntuler_, sizeof(float) * ornek_sayisi_ * satir_sayisi_ * sutun_sayisi_);
        std::memcpy(yeni_etiketler, etiketler_, sizeof(int) * ornek_sayisi_);
    }
    delete[] goruntuler_;
    delete[] etiketler_;
    goruntuler_ = yeni_goruntuler;
    etiketler_ = yeni_etiketler;
    kapasite_ = kapasite;
}

void Dataset::append(const float* goruntu_verisi, int goruntu_etiketi) {
    if (!goruntu_verisi) {
        throw std::invalid_argument("Dataset resmi null");
    }
    if (goruntu_etiketi < 0 || goruntu_etiketi >= sinif_sayisi_) {
        throw std::out_of_range("Dataset etiketi sinif araligi disinda");
    }
    if (ornek_sayisi_ == kapasite_) {
        reserve(kapasite_ == 0 ? 256 : kapasite_ * 2);
    }
    const std::size_t pikseller = satir_sayisi_ * sutun_sayisi_;
    std::memcpy(goruntuler_ + ornek_sayisi_ * pikseller, goruntu_verisi, sizeof(float) * pikseller);
    etiketler_[ornek_sayisi_] = goruntu_etiketi;
    ++ornek_sayisi_;
}

void Dataset::append(const Dataset& diger) {
    if (satir_sayisi_ != diger.satir_sayisi_ || sutun_sayisi_ != diger.sutun_sayisi_ || sinif_sayisi_ != diger.sinif_sayisi_) {
        throw std::invalid_argument("Dataset boyutlari uyusmuyor");
    }
    reserve(ornek_sayisi_ + diger.ornek_sayisi_);
    const std::size_t pikseller = satir_sayisi_ * sutun_sayisi_;
    std::memcpy(goruntuler_ + ornek_sayisi_ * pikseller, diger.goruntuler_,
                sizeof(float) * diger.ornek_sayisi_ * pikseller);
    std::memcpy(etiketler_ + ornek_sayisi_, diger.etiketler_, sizeof(int) * diger.ornek_sayisi_);
    ornek_sayisi_ += diger.ornek_sayisi_;
}

void Dataset::shuffle(std::uint32_t rastgelelik_tohumu) {
    if (ornek_sayisi_ < 2) {
        return;
    }
    std::mt19937 uretec(rastgelelik_tohumu);
    const std::size_t pikseller = satir_sayisi_ * sutun_sayisi_;
    float* gecici = new float[pikseller];
    for (std::size_t i = ornek_sayisi_ - 1; i > 0; --i) {
        std::uniform_int_distribution<std::size_t> dagilim(0, i);
        const std::size_t j = dagilim(uretec);
        if (i == j) {
            continue;
        }
        float* first = goruntuler_ + i * pikseller;
        float* second = goruntuler_ + j * pikseller;
        std::memcpy(gecici, first, sizeof(float) * pikseller);
        std::memcpy(first, second, sizeof(float) * pikseller);
        std::memcpy(second, gecici, sizeof(float) * pikseller);
        std::swap(etiketler_[i], etiketler_[j]);
    }
    delete[] gecici;
}

DatasetSource::DatasetSource()
    : label_base(0), class_offset(0), orientation(Orientation::None), limit(0) {}

Dataset* load_idx_dataset(const DatasetSource& kaynak, int toplam_sinif_sayisi) {
    std::ifstream images(kaynak.images_path, std::ios::binary);
    std::ifstream labels(kaynak.labels_path, std::ios::binary);
    if (!images) {
        throw std::runtime_error("IDX resim dosyasi acilamadi: " + kaynak.images_path);
    }
    if (!labels) {
        throw std::runtime_error("IDX etiket dosyasi acilamadi: " + kaynak.labels_path);
    }

    const std::uint32_t goruntu_imzasi = read_big_endian_u32(images);
    const std::uint32_t goruntu_sayisi = read_big_endian_u32(images);
    const std::uint32_t rows = read_big_endian_u32(images);
    const std::uint32_t cols = read_big_endian_u32(images);
    const std::uint32_t etiket_imzasi = read_big_endian_u32(labels);
    const std::uint32_t etiket_sayisi = read_big_endian_u32(labels);
    if (goruntu_imzasi != 2051U || etiket_imzasi != 2049U) {
        throw std::runtime_error("IDX magic number gecersiz");
    }
    if (goruntu_sayisi != etiket_sayisi) {
        throw std::runtime_error("IDX resim ve etiket sayilari farkli");
    }
    if (rows != 28U || cols != 28U) {
        throw std::runtime_error("CNN yalnizca 28x28 girdi bekliyor");
    }

    std::size_t sayi = goruntu_sayisi;
    if (kaynak.limit > 0 && kaynak.limit < sayi) {
        sayi = kaynak.limit;
    }
    Dataset* veri_kumesi = new Dataset(static_cast<int>(rows), static_cast<int>(cols), toplam_sinif_sayisi);
    unsigned char* ham_veri = new unsigned char[rows * cols];
    float* normalize_deger = new float[rows * cols];
    try {
        for (std::size_t ornek = 0; ornek < sayi; ornek++) {
            unsigned char ham_etiket = 0;
            images.read(reinterpret_cast<char*>(ham_veri), rows * cols);
            labels.read(reinterpret_cast<char*>(&ham_etiket), 1);
            if (!images || !labels) {
                throw std::runtime_error("IDX dosyasi beklenenden kisa");
            }
            const int eslenen_etiket = static_cast<int>(ham_etiket) - kaynak.label_base + kaynak.class_offset;
            if (eslenen_etiket < 0 || eslenen_etiket >= toplam_sinif_sayisi) {
                throw std::runtime_error("IDX etiketi model sinif eslemesinin disinda");
            }
            if (kaynak.orientation == Orientation::None) {
                for (std::size_t p = 0; p < rows * cols; p++) {
                    normalize_deger[p] = ham_veri[p] / 255.0F;
                }
            } else {
                // EMNIST IDX goruntuleri sutun/satir sirasi ters yazilmistir.
                // Dik karakteri elde etmek icin gereken islem yalnizca transpozdur.
                for (int y = 0; y < static_cast<int>(rows); y++) {
                    for (int x = 0; x < static_cast<int>(cols); x++) {
                        const int kaynak_indeksi = x * static_cast<int>(cols) + y;
                        normalize_deger[y * static_cast<int>(cols) + x] = ham_veri[kaynak_indeksi] / 255.0F;
                    }
                }
            }
            veri_kumesi->append(normalize_deger, eslenen_etiket);
        }
    } catch (...) {
        delete[] ham_veri;
        delete[] normalize_deger;
        delete veri_kumesi;
        throw;
    }
    delete[] ham_veri;
    delete[] normalize_deger;
    return veri_kumesi;
}

Dataset* load_manifest_dataset(const std::string& manifest_path, int toplam_sinif_sayisi) {
    std::ifstream dosya_akisi(manifest_path);
    if (!dosya_akisi) {
        throw std::runtime_error("Manifest acilamadi: " + manifest_path);
    }
    Dataset* veri_kumesi = new Dataset(28, 28, toplam_sinif_sayisi);
    float* pikseller = new float[784];
    std::string satir;
    int satir_numarasi = 0;
    try {
        while (std::getline(dosya_akisi, satir)) {
            ++satir_numarasi;
            satir = trim(satir);
            if (satir.empty() || satir[0] == '#') {
                continue;
            }
            std::istringstream row(satir);
            int label = -1;
            row >> label;
            for (int i = 0; i < 784; i++) {
                float deger = 0.0F;
                if (!(row >> deger)) {
                    throw std::runtime_error("Manifest satirinda 784 piksel yok: " + std::to_string(satir_numarasi));
                }
                pikseller[i] = deger > 1.0F ? deger / 255.0F : deger;
            }
            veri_kumesi->append(pikseller, label);
        }
    } catch (...) {
        delete[] pikseller;
        delete veri_kumesi;
        throw;
    }
    delete[] pikseller;
    return veri_kumesi;
}

void split_dataset(const Dataset& kaynak, float validation_ratio, std::uint32_t rastgelelik_tohumu,
                   Dataset*& egitim, Dataset*& dogrulama) {
    if (validation_ratio <= 0.0F || validation_ratio >= 1.0F) {
        throw std::invalid_argument("Validation orani 0 ile 1 arasinda olmali");
    }
    egitim = new Dataset(kaynak.rows(), kaynak.cols(), kaynak.classes());
    dogrulama = new Dataset(kaynak.rows(), kaynak.cols(), kaynak.classes());
    std::size_t* indeksler = new std::size_t[kaynak.size()];
    for (std::size_t i = 0; i < kaynak.size(); i++) {
        indeksler[i] = i;
    }
    std::mt19937 uretec(rastgelelik_tohumu);
    std::shuffle(indeksler, indeksler + kaynak.size(), uretec);
    const std::size_t dogrulama_sayisi = kaynak.size() * validation_ratio;
    for (std::size_t i = 0; i < kaynak.size(); i++) {
        Dataset* target = i < dogrulama_sayisi ? dogrulama : egitim;
        target->append(kaynak.image(indeksler[i]), kaynak.label(indeksler[i]));
    }
    delete[] indeksler;
}

void split_dataset_three_way(const Dataset& kaynak, float validation_ratio,
                             float test_ratio, std::uint32_t rastgelelik_tohumu,
                             Dataset*& egitim, Dataset*& dogrulama,
                             Dataset*& test_verisi) {
    if (validation_ratio <= 0.0F || test_ratio <= 0.0F ||
        validation_ratio + test_ratio >= 1.0F) {
        throw std::invalid_argument(
            "Validation ve test oranlari pozitif olmali; toplamlari 1'den kucuk olmali");
    }
    egitim = new Dataset(kaynak.rows(), kaynak.cols(), kaynak.classes());
    dogrulama = new Dataset(kaynak.rows(), kaynak.cols(), kaynak.classes());
    test_verisi = new Dataset(kaynak.rows(), kaynak.cols(), kaynak.classes());
    std::size_t* indeksler = new std::size_t[kaynak.size()];
    for (std::size_t i = 0; i < kaynak.size(); i++) {
        indeksler[i] = i;
    }
    std::mt19937 uretec(rastgelelik_tohumu);
    std::shuffle(indeksler, indeksler + kaynak.size(), uretec);
    const std::size_t dogrulama_sayisi =
        static_cast<std::size_t>(kaynak.size() * validation_ratio);
    const std::size_t test_sayisi =
        static_cast<std::size_t>(kaynak.size() * test_ratio);
    for (std::size_t i = 0; i < kaynak.size(); i++) {
        Dataset* target = nullptr;
        if (i < dogrulama_sayisi) {
            target = dogrulama;
        }
        else if (i < dogrulama_sayisi + test_sayisi) {
            target = test_verisi;
        }
        else target = egitim;
        target->append(kaynak.image(indeksler[i]), kaynak.label(indeksler[i]));
    }
    delete[] indeksler;
}

std::string* load_class_names(const std::string& path, int beklenen_sayi) {
    std::ifstream dosya_akisi(path);
    if (!dosya_akisi) {
        throw std::runtime_error("Sinif listesi acilamadi: " + path);
    }
    std::string* names = new std::string[beklenen_sayi];
    std::string satir;
    int sayi = 0;
    while (std::getline(dosya_akisi, satir)) {
        satir = trim(satir);
        if (satir.empty() || satir[0] == '#') {
            continue;
        }
        if (sayi >= beklenen_sayi) {
            delete[] names;
            throw std::runtime_error("Sinif listesinde beklenenden fazla satir var");
        }
        names[sayi++] = satir;
    }
    if (sayi != beklenen_sayi) {
        delete[] names;
        throw std::runtime_error("Sinif listesi tam olarak " + std::to_string(beklenen_sayi) + " ad icermeli");
    }
    return names;
}

Orientation parse_orientation(const std::string& metin) {
    if (metin == "none") {
        return Orientation::None;
    }
    if (metin == "emnist" || metin == "emnist_transpose" ||
        metin == "emnist_transpose_flip_horizontal") {
        return Orientation::EmnistTransposeFlipHorizontal;
    }
    throw std::invalid_argument("Bilinmeyen goruntu yonelimi: " + metin);
}

}  // namespace handwriting
