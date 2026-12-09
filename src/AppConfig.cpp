#include "AppConfig.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace handwriting {
namespace {

std::string trim(const std::string& text) {
    std::size_t ilk = 0;
    while (ilk < text.size() && std::isspace(static_cast<unsigned char>(text[ilk]))) {
        ++ilk;
    }
    std::size_t son = text.size();
    while (son > ilk && std::isspace(static_cast<unsigned char>(text[son - 1]))) {
        --son;
    }
    return text.substr(ilk, son - ilk);
}

std::string resolve_path(const std::filesystem::path& temel_dizin, const std::string& deger) {
    if (deger.empty()) {
        return deger;
    }
    const std::filesystem::path dosya_yolu(deger);
    return (dosya_yolu.is_absolute() ? dosya_yolu : temel_dizin / dosya_yolu).lexically_normal().string();
}

DatasetSource parse_source(const std::string& deger, const std::filesystem::path& temel_dizin) {
    std::string alanlar[6];
    int alan_sayisi = 0;
    std::size_t baslangic = 0;
    while (baslangic <= deger.size() && alan_sayisi < 6) {
        const std::size_t ayirac = deger.find(';', baslangic);
        alanlar[alan_sayisi++] = trim(deger.substr(baslangic,
            ayirac == std::string::npos ? std::string::npos : ayirac - baslangic));
        if (ayirac == std::string::npos) {
            break;
        }
        baslangic = ayirac + 1;
    }
    if (alan_sayisi < 2) {
        throw std::runtime_error("Dataset source: images;labels;base;offset;orientation;limit olmali");
    }
    DatasetSource kaynak;
    kaynak.images_path = resolve_path(temel_dizin, alanlar[0]);
    kaynak.labels_path = resolve_path(temel_dizin, alanlar[1]);
    if (alan_sayisi > 2 && !alanlar[2].empty()) {
        kaynak.label_base = std::stoi(alanlar[2]);
    }
    if (alan_sayisi > 3 && !alanlar[3].empty()) {
        kaynak.class_offset = std::stoi(alanlar[3]);
    }
    if (alan_sayisi > 4 && !alanlar[4].empty()) {
        kaynak.orientation = parse_orientation(alanlar[4]);
    }
    if (alan_sayisi > 5 && !alanlar[5].empty()) {
        kaynak.limit = static_cast<std::size_t>(std::stoull(alanlar[5]));
    }
    return kaynak;
}

void append_source(DatasetSource*& kaynaklar, int& sayi, const DatasetSource& kaynak) {
    DatasetSource* yeni_dizi = new DatasetSource[sayi + 1];
    for (int i = 0; i < sayi; i++) {
        yeni_dizi[i] = kaynaklar[i];
    }
    yeni_dizi[sayi] = kaynak;
    delete[] kaynaklar;
    kaynaklar = yeni_dizi;
    ++sayi;
}

}  // namespace

AppConfig::AppConfig()
    : training_sources(nullptr), training_source_count(0),
      validation_sources(nullptr), validation_source_count(0),
      test_sources(nullptr), test_source_count(0), validation_ratio(0.1F),
      test_ratio(0.1F),
      model_path("handwriting_shared_heads.model"),
      history_path("handwriting_shared_heads_history.csv") {}

AppConfig::~AppConfig() {
    delete[] training_sources;
    delete[] validation_sources;
    delete[] test_sources;
}

void AppConfig::add_training_source(const DatasetSource& kaynak) {
    append_source(training_sources, training_source_count, kaynak);
}

void AppConfig::add_validation_source(const DatasetSource& kaynak) {
    append_source(validation_sources, validation_source_count, kaynak);
}

void AppConfig::add_test_source(const DatasetSource& kaynak) {
    append_source(test_sources, test_source_count, kaynak);
}

AppConfig* load_config(const std::string& dosya_yolu) {
    std::ifstream dosya_akisi(dosya_yolu);
    if (!dosya_akisi) {
        throw std::runtime_error("Yapilandirma dosyasi acilamadi: " + dosya_yolu);
    }
    const std::filesystem::path temel_dizin = std::filesystem::absolute(dosya_yolu).parent_path();
    AppConfig* ayarlar = new AppConfig();
    std::string satir;
    int satir_numarasi = 0;
    try {
        while (std::getline(dosya_akisi, satir)) {
            ++satir_numarasi;
            satir = trim(satir);
            if (satir.empty() || satir[0] == '#' || satir[0] == ';') {
                continue;
            }
            const std::size_t equals = satir.find('=');
            if (equals == std::string::npos) {
                throw std::runtime_error("Config satirinda '=' yok: " + std::to_string(satir_numarasi));
            }
            const std::string anahtar = trim(satir.substr(0, equals));
            const std::string deger = trim(satir.substr(equals + 1));
            Architecture& mimari = ayarlar->architecture;
            TrainingOptions& egitim_ayarlari = ayarlar->training;
            if (anahtar == "conv1_filters") {
                mimari.conv1_filters = std::stoi(deger);
            }
            else if (anahtar == "conv2_filters") {
                mimari.conv2_filters = std::stoi(deger);
            }
            else if (anahtar == "conv3_filters") {
                mimari.conv3_filters = std::stoi(deger);
            }
            else if (anahtar == "kernel_size") {
                mimari.kernel_size = std::stoi(deger);
            }
            else if (anahtar == "conv_stride") {
                mimari.conv_stride = std::stoi(deger);
            }
            else if (anahtar == "conv_padding") {
                mimari.conv_padding = std::stoi(deger);
            }
            else if (anahtar == "pool_size") {
                mimari.pool_size = std::stoi(deger);
            }
            else if (anahtar == "pool_stride") {
                mimari.pool_stride = std::stoi(deger);
            }
            else if (anahtar == "fully_connected_layers") {
                mimari.fully_connected_layer_count = std::stoi(deger);
            }
            else if (anahtar == "fc1_neurons") {
                mimari.fc1_neurons = std::stoi(deger);
            }
            else if (anahtar == "fc2_neurons") {
                mimari.fc2_neurons = std::stoi(deger);
            }
            else if (anahtar == "output_classes") {
                mimari.output_classes = std::stoi(deger);
            }
            else if (anahtar == "separate_output_heads") {
                mimari.separate_output_heads = deger == "1" || deger == "true" || deger == "yes";
            }
            else if (anahtar == "epochs") {
                egitim_ayarlari.epochs = std::stoi(deger);
            }
            else if (anahtar == "batch_size") {
                egitim_ayarlari.batch_size = std::stoi(deger);
            }
            else if (anahtar == "cpu_threads") {
                egitim_ayarlari.cpu_threads = std::stoi(deger);
            }
            else if (anahtar == "learning_rate") {
                egitim_ayarlari.learning_rate = std::stof(deger);
            }
            else if (anahtar == "shuffle_seed") {
                egitim_ayarlari.shuffle_seed = static_cast<std::uint32_t>(std::stoul(deger));
            }
            else if (anahtar == "validation_ratio") {
                ayarlar->validation_ratio = std::stof(deger);
            }
            else if (anahtar == "test_ratio") {
                ayarlar->test_ratio = std::stof(deger);
            }
            else if (anahtar == "class_names") {
                ayarlar->class_names_path = resolve_path(temel_dizin, deger);
            }
            else if (anahtar == "model_path") {
                ayarlar->model_path = resolve_path(temel_dizin, deger);
            }
            else if (anahtar == "history_path") {
                ayarlar->history_path = resolve_path(temel_dizin, deger);
            }
            else if (anahtar == "train_source") {
                ayarlar->add_training_source(parse_source(deger, temel_dizin));
            }
            else if (anahtar == "validation_source") {
                ayarlar->add_validation_source(parse_source(deger, temel_dizin));
            }
            else if (anahtar == "test_source") {
                ayarlar->add_test_source(parse_source(deger, temel_dizin));
            }
            else throw std::runtime_error("Bilinmeyen config anahtari: " + anahtar);
        }
    } catch (...) {
        delete ayarlar;
        throw;
    }
    return ayarlar;
}

}  // namespace handwriting
