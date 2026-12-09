#include "TrainingHistory.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace handwriting {

void save_training_history(const std::string& dosya_yolu,
                           const EpochReport* raporlar, int rapor_sayisi) {
    if (!raporlar || rapor_sayisi <= 0) {
        throw std::invalid_argument("Kaydedilecek egitim gecmisi bos");
    }
    const std::filesystem::path dosya(dosya_yolu);
    if (dosya.has_parent_path()) {
        std::filesystem::create_directories(dosya.parent_path());
    }
    std::ofstream dosya_akisi(dosya_yolu);
    if (!dosya_akisi) {
        throw std::runtime_error("Egitim gecmisi olusturulamadi: " + dosya_yolu);
    }
    dosya_akisi << "epoch,train_loss,train_accuracy,validation_loss,validation_accuracy\n";
    dosya_akisi << std::setprecision(9);
    for (int i = 0; i < rapor_sayisi; i++) {
        const EpochReport& rapor = raporlar[i];
        dosya_akisi << rapor.epoch << ',' << rapor.training_loss << ','
               << rapor.training_accuracy << ',' << rapor.validation_loss << ','
               << rapor.validation_accuracy << '\n';
    }
    if (!dosya_akisi) {
        throw std::runtime_error("Egitim gecmisi yazilamadi: " + dosya_yolu);
    }
}

EpochReport* load_training_history(const std::string& dosya_yolu, int& rapor_sayisi) {
    rapor_sayisi = 0;
    std::ifstream dosya_akisi(dosya_yolu);
    if (!dosya_akisi) {
        throw std::runtime_error("Egitim gecmisi acilamadi: " + dosya_yolu);
    }
    std::string satir;
    std::getline(dosya_akisi, satir);
    if (satir != "epoch,train_loss,train_accuracy,validation_loss,validation_accuracy") {
        throw std::runtime_error("Egitim gecmisi CSV basligi gecersiz");
    }
    int kapasite = 16;
    EpochReport* raporlar = new EpochReport[kapasite];
    try {
        while (std::getline(dosya_akisi, satir)) {
            if (satir.empty()) {
                continue;
            }
            for (std::size_t j = 0; j < satir.size(); j++) {
                if (satir[j] == ',') {
                    satir[j] = ' ';
                }
            }
            std::istringstream satir_akisi(satir);
            EpochReport rapor{};
            if (!(satir_akisi >> rapor.epoch >> rapor.training_loss >> rapor.training_accuracy
                      >> rapor.validation_loss >> rapor.validation_accuracy)) {
                throw std::runtime_error("Egitim gecmisi CSV satiri bozuk");
            }
            if (rapor_sayisi == kapasite) {
                kapasite *= 2;
                EpochReport* yeni_dizi = new EpochReport[kapasite];
                for (int i = 0; i < rapor_sayisi; i++) {
                    yeni_dizi[i] = raporlar[i];
                }
                delete[] raporlar;
                raporlar = yeni_dizi;
            }
            raporlar[rapor_sayisi++] = rapor;
        }
    } catch (...) {
        delete[] raporlar;
        rapor_sayisi = 0;
        throw;
    }
    if (rapor_sayisi == 0) {
        delete[] raporlar;
        throw std::runtime_error("Egitim gecmisi CSV dosyasi bos");
    }
    return raporlar;
}

std::string history_path_for_model(const std::string& model_path) {
    const std::filesystem::path ag(model_path);
    return (ag.parent_path() /
            (ag.stem().string() + "_history.csv")).string();
}

}  // namespace handwriting
