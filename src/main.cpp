#include "AppConfig.h"
#include "CNN.h"
#include "DatasetLoader.h"
#include "DrawingUI.h"
#include "FeatureMapExporter.h"
#include "Trainer.h"
#include "TrainingHistory.h"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace handwriting;

namespace {

Dataset* load_sources(const DatasetSource* kaynaklar, int sayi, int classes) {
    if (!kaynaklar || sayi <= 0) {
        return nullptr;
    }
    Dataset* birlesik_veri = new Dataset(28, 28, classes);
    try {
        for (int i = 0; i < sayi; i++) {
            Dataset* parca = load_idx_dataset(kaynaklar[i], classes);
            birlesik_veri->append(*parca);
            delete parca;
        }
    } catch (...) {
        delete birlesik_veri;
        throw;
    }
    return birlesik_veri;
}

void print_epoch(const EpochReport& rapor, void*) {
    std::cout << "Epoch " << rapor.epoch
              << " train_loss=" << std::fixed << std::setprecision(6) << rapor.training_loss
              << " train_acc=" << std::setprecision(2) << rapor.training_accuracy << "%"
              << " val_loss=" << std::setprecision(6) << rapor.validation_loss
              << " val_acc=" << std::setprecision(2) << rapor.validation_accuracy << "%\n";
}

void print_metrics(const char* baslik, const Metrics& metrikler) {
    std::cout << baslik << ": loss=" << metrikler.loss
              << " accuracy=" << metrikler.accuracy << "%\n";
    std::cout << "Confusion matrix (satir=gercek, sutun=tahmin):\n";
    for (int satir = 0; satir < metrikler.class_count; satir++) {
        for (int sutun = 0; sutun < metrikler.class_count; sutun++) {
            std::cout << metrikler.confusion_matrix[
                static_cast<std::size_t>(satir) * metrikler.class_count + sutun];
            if (sutun + 1 < metrikler.class_count) {
                std::cout << ' ';
            }
        }
        std::cout << '\n';
    }
}

int train_command(const std::string& ayar_dosyasi_yolu) {
    AppConfig* ayarlar = load_config(ayar_dosyasi_yolu);
    Dataset* tum_egitim = nullptr;
    Dataset* egitim = nullptr;
    Dataset* dogrulama = nullptr;
    Dataset* test_verisi = nullptr;
    std::string* sinif_adlari = nullptr;
    CNN* ag = nullptr;
    EpochReport* raporlar = nullptr;
    try {
        if (ayarlar->training_source_count == 0) {
            throw std::runtime_error("Config en az bir train_source icermeli");
        }
        if (ayarlar->class_names_path.empty()) {
            throw std::runtime_error("Config class_names dosyasini belirtmeli");
        }
        tum_egitim = load_sources(ayarlar->training_sources,
                                    ayarlar->training_source_count,
                                    ayarlar->architecture.output_classes);
        if (ayarlar->validation_source_count > 0) {
            egitim = tum_egitim;
            tum_egitim = nullptr;
            dogrulama = load_sources(ayarlar->validation_sources,
                                      ayarlar->validation_source_count,
                                      ayarlar->architecture.output_classes);
        } else {
            split_dataset_three_way(*tum_egitim, ayarlar->validation_ratio,
                                    ayarlar->test_ratio,
                                    ayarlar->training.shuffle_seed,
                                    egitim, dogrulama, test_verisi);
            delete tum_egitim;
            tum_egitim = nullptr;
        }
        if (ayarlar->test_source_count > 0) {
            delete test_verisi;
            test_verisi = load_sources(ayarlar->test_sources, ayarlar->test_source_count,
                                ayarlar->architecture.output_classes);
        }
        sinif_adlari = load_class_names(ayarlar->class_names_path,
                                       ayarlar->architecture.output_classes);
        ag = new CNN(ayarlar->architecture, ayarlar->training.shuffle_seed);
        int rapor_sayisi = 0;
        raporlar = Trainer::train(*ag, *egitim, dogrulama,
                                 ayarlar->training, rapor_sayisi, print_epoch);
        ag->save(ayarlar->model_path, sinif_adlari,
                    ayarlar->architecture.output_classes,
                    "28x28 grayscale [0,1]; EMNIST transpose v2; mouse crop/aspect/center-of-mass");
        save_training_history(ayarlar->history_path, raporlar, rapor_sayisi);
        std::cout << "Model kaydedildi: " << ayarlar->model_path << '\n';
        std::cout << "Egitim gecmisi kaydedildi: " << ayarlar->history_path << '\n';
        if (test_verisi && !test_verisi->empty()) {
            Metrics* metrikler = Trainer::evaluate(*ag, *test_verisi);
            print_metrics("Test", *metrikler);
            delete metrikler;
        }
        delete[] raporlar;
        delete ag;
        delete[] sinif_adlari;
        delete egitim;
        delete dogrulama;
        delete test_verisi;
        delete ayarlar;
        return EXIT_SUCCESS;
    } catch (...) {
        delete[] raporlar;
        delete ag;
        delete[] sinif_adlari;
        delete tum_egitim;
        delete egitim;
        delete dogrulama;
        delete test_verisi;
        delete ayarlar;
        throw;
    }
}

int test_command(const std::string& model_path, const std::string& ayar_dosyasi_yolu) {
    AppConfig* ayarlar = load_config(ayar_dosyasi_yolu);
    Dataset* tum_veri = nullptr;
    Dataset* egitim = nullptr;
    Dataset* dogrulama = nullptr;
    Dataset* test_verisi = nullptr;
    CNN* ag = nullptr;
    std::string* sinif_adlari = nullptr;
    int class_count = 0;
    std::string on_isleme;
    try {
        ag = CNN::load(model_path, sinif_adlari, class_count, on_isleme);
        if (ayarlar->test_source_count > 0) {
            test_verisi = load_sources(ayarlar->test_sources, ayarlar->test_source_count, class_count);
        } else {
            tum_veri = load_sources(ayarlar->training_sources,
                               ayarlar->training_source_count, class_count);
            split_dataset_three_way(*tum_veri, ayarlar->validation_ratio, ayarlar->test_ratio,
                                    ayarlar->training.shuffle_seed,
                                    egitim, dogrulama, test_verisi);
            delete tum_veri;
            tum_veri = nullptr;
        }
        Metrics* metrikler = Trainer::evaluate(*ag, *test_verisi);
        print_metrics("Test", *metrikler);
        delete metrikler;
        delete test_verisi;
        delete egitim;
        delete dogrulama;
        delete ag;
        delete[] sinif_adlari;
        delete ayarlar;
        return EXIT_SUCCESS;
    } catch (...) {
        delete test_verisi;
        delete tum_veri;
        delete egitim;
        delete dogrulama;
        delete ag;
        delete[] sinif_adlari;
        delete ayarlar;
        throw;
    }
}

int feature_command(const std::string& model_path, const std::string& ayar_dosyasi_yolu,
                    std::size_t ornek_indeksi, const std::string& cikti_klasoru) {
    AppConfig* ayarlar = load_config(ayar_dosyasi_yolu);
    Dataset* tum_veri = nullptr;
    Dataset* egitim = nullptr;
    Dataset* dogrulama = nullptr;
    Dataset* test_verisi = nullptr;
    CNN* ag = nullptr;
    std::string* sinif_adlari = nullptr;
    int class_count = 0;
    std::string on_isleme;
    try {
        ag = CNN::load(model_path, sinif_adlari, class_count, on_isleme);
        tum_veri = load_sources(ayarlar->training_sources, ayarlar->training_source_count,
                           class_count);
        split_dataset_three_way(*tum_veri, ayarlar->validation_ratio, ayarlar->test_ratio,
                                ayarlar->training.shuffle_seed,
                                egitim, dogrulama, test_verisi);
        if (ornek_indeksi >= test_verisi->size()) {
            throw std::out_of_range("Feature map ornek indeksi test setinin disinda");
        }
        ag->forward(test_verisi->image(ornek_indeksi));
        const int tahmin_sinifi =
            ag->predicted_class_for_target(test_verisi->label(ornek_indeksi));
        FeatureMapExporter::export_all(*ag, cikti_klasoru, "sample_" +
                                       std::to_string(ornek_indeksi));
        std::cout << "Gercek sinif: " << sinif_adlari[test_verisi->label(ornek_indeksi)]
                  << " | Tahmin: " << sinif_adlari[tahmin_sinifi]
                  << " | Feature map klasoru: " << cikti_klasoru << '\n';
        delete tum_veri; delete egitim; delete dogrulama; delete test_verisi;
        delete ag; delete[] sinif_adlari; delete ayarlar;
        return EXIT_SUCCESS;
    } catch (...) {
        delete tum_veri; delete egitim; delete dogrulama; delete test_verisi;
        delete ag; delete[] sinif_adlari; delete ayarlar;
        throw;
    }
}

void usage() {
    std::cout << "Kullanim:\n"
              << "  handwriting_cnn train <config.ini>\n"
              << "  handwriting_cnn test <model.bin> <config.ini>\n"
              << "  handwriting_cnn train-all\n"
              << "  handwriting_cnn test-all\n"
              << "  handwriting_cnn features <model.bin> <config.ini> <sample> <klasor>\n"
              << "  handwriting_cnn gui [model.bin]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            return run_drawing_ui("");
        }
        const std::string komut = argv[1];
        if (komut == "train" && argc == 3) {
            return train_command(argv[2]);
        }
        if (komut == "test" && argc == 4) {
            return test_command(argv[2], argv[3]);
        }
        if (komut == "train-all" && argc == 2) {
            return train_command("config/mnist_emnist_shared_heads.ini");
        }
        if (komut == "test-all" && argc == 2) {
            return test_command("handwriting_shared_heads.model",
                                "config/mnist_emnist_shared_heads.ini");
        }
        if (komut == "features" && argc == 6) {
            return feature_command(argv[2], argv[3],
                                   static_cast<std::size_t>(std::stoull(argv[4])), argv[5]);
        }
        if (komut == "gui") {
            return run_drawing_ui(argc >= 3 ? argv[2] : "");
        }
        usage();
        return EXIT_FAILURE;
    } catch (const std::exception& hata) {
        std::cerr << "HATA: " << hata.what() << '\n';
        return EXIT_FAILURE;
    }
}
