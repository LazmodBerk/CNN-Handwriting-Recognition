#include "Trainer.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace handwriting {

namespace {

int automatic_thread_count() {
    const unsigned int tespit_edilen = std::thread::hardware_concurrency();
    return tespit_edilen == 0U ? 1 : static_cast<int>(tespit_edilen);
}

class ParallelModelPool {
public:
    ParallelModelPool(const Architecture& architecture, int is_parcacigi_sayisi)
        : modeller_(nullptr), is_parcaciklari_(nullptr),
          is_parcacigi_sayisi_(is_parcacigi_sayisi), duruyor_(false),
          is_surumu_(0), kalan_is_(0) {
        if (is_parcacigi_sayisi <= 0) {
            throw std::invalid_argument("CPU thread sayisi gecersiz");
        }
        try {
            modeller_ = new CNN*[is_parcacigi_sayisi_]();
            is_parcaciklari_ = new std::thread[is_parcacigi_sayisi_];
            for (int i = 0; i < is_parcacigi_sayisi_; i++) {
                modeller_[i] = new CNN(architecture,
                    0xC001U + static_cast<std::uint32_t>(i));
            }
            for (int i = 0; i < is_parcacigi_sayisi_; i++) {
                is_parcaciklari_[i] = std::thread(&ParallelModelPool::worker_loop, this, i);
            }
        } catch (...) {
            bellegi_temizle();
            throw;
        }
    }

    ~ParallelModelPool() {
        bellegi_temizle();
    }

    ParallelModelPool(const ParallelModelPool&) = delete;
    ParallelModelPool& operator=(const ParallelModelPool&) = delete;

    int size() const { return is_parcacigi_sayisi_; }
    CNN& ag(int indeks) { return *modeller_[indeks]; }

    void run(const std::function<void(int)>& gorev) {
        std::unique_lock<std::mutex> lock(kilit_);
        gorev_ = gorev;
        istisna_ = nullptr;
        kalan_is_ = is_parcacigi_sayisi_;
        ++is_surumu_;
        is_hazir_.notify_all();
        is_bitti_.wait(lock, [this] { return kalan_is_ == 0; });
        gorev_ = nullptr;
        std::exception_ptr hata = istisna_;
        lock.unlock();
        if (hata) {
            std::rethrow_exception(hata);
        }
    }

private:
    CNN** modeller_;
    std::thread* is_parcaciklari_;
    int is_parcacigi_sayisi_;
    std::mutex kilit_;
    std::condition_variable is_hazir_;
    std::condition_variable is_bitti_;
    bool duruyor_;
    std::size_t is_surumu_;
    std::size_t kalan_is_;
    std::function<void(int)> gorev_;
    std::exception_ptr istisna_;

    // Once thread'leri durdur, sonra CNN nesnelerini ve dizileri sil.
    void bellegi_temizle() {
        {
            std::lock_guard<std::mutex> lock(kilit_);
            duruyor_ = true;
            is_surumu_++;
        }
        is_hazir_.notify_all();
        if (is_parcaciklari_ != nullptr) {
            for (int i = 0; i < is_parcacigi_sayisi_; i++) {
                if (is_parcaciklari_[i].joinable()) {
                    is_parcaciklari_[i].join();
                }
            }
        }
        if (modeller_ != nullptr) {
            for (int i = 0; i < is_parcacigi_sayisi_; i++) {
                delete modeller_[i];
            }
        }
        delete[] is_parcaciklari_;
        delete[] modeller_;
    }

    void worker_loop(int indeks) {
        std::size_t gorulen_is_surumu = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(kilit_);
            is_hazir_.wait(lock, [this, gorulen_is_surumu] {
                return duruyor_ || is_surumu_ != gorulen_is_surumu;
            });
            if (duruyor_) {
                return;
            }
            gorulen_is_surumu = is_surumu_;
            const std::function<void(int)> gorev = gorev_;
            lock.unlock();
            try {
                gorev(indeks);
            } catch (...) {
                std::lock_guard<std::mutex> hata_kilidi(kilit_);
                if (!istisna_) {
                    istisna_ = std::current_exception();
                }
            }
            lock.lock();
            if (--kalan_is_ == 0) {
                is_bitti_.notify_one();
            }
        }
    }
};

struct WorkerStats {
    double loss = 0.0;
    std::size_t dogru_sayisi = 0;
    std::size_t samples = 0;
    std::uint64_t* confusion = nullptr;

    ~WorkerStats() {
        delete[] confusion;
    }
};

Metrics* evaluate_parallel(CNN& ag, const Dataset& veri_kumesi,
                           ParallelModelPool& havuz) {
    const int classes = ag.architecture().output_classes;
    const int is_parcacigi_sayisi = havuz.size();
    const std::size_t hucre_sayisi = std::size_t(classes) * classes;
    WorkerStats* istatistikler = new WorkerStats[is_parcacigi_sayisi];
    try {
        for (int i = 0; i < is_parcacigi_sayisi; i++) {
            istatistikler[i].confusion = new std::uint64_t[hucre_sayisi]();
        }
        havuz.run([&](int isci_indeksi) {
            CNN& isci = havuz.ag(isci_indeksi);
            isci.copy_parameters_from(ag);
            WorkerStats& yerel_istatistik = istatistikler[isci_indeksi];
            for (std::size_t ornek = static_cast<std::size_t>(isci_indeksi);
                 ornek < veri_kumesi.size(); ornek += static_cast<std::size_t>(havuz.size())) {
                const float* probabilities = isci.forward(veri_kumesi.image(ornek));
                const int gercek_etiket = veri_kumesi.label(ornek);
                const int tahmin = isci.predicted_class_for_target(gercek_etiket);
                yerel_istatistik.loss += -std::log(std::max(probabilities[gercek_etiket], 1.0e-12F));
                if (tahmin == gercek_etiket) {
                    ++yerel_istatistik.dogru_sayisi;
                }
                ++yerel_istatistik.samples;
                ++yerel_istatistik.confusion[static_cast<std::size_t>(gercek_etiket) * classes + tahmin];
            }
        });

        Metrics* metrikler = new Metrics(classes);
        double toplam_kayip = 0.0;
        std::size_t dogru_sayisi = 0;
        for (std::size_t isci_indeksi = 0; isci_indeksi < is_parcacigi_sayisi; isci_indeksi++) {
            const WorkerStats& yerel_istatistik = istatistikler[isci_indeksi];
            toplam_kayip += yerel_istatistik.loss;
            dogru_sayisi += yerel_istatistik.dogru_sayisi;
            for (std::size_t i = 0; i < hucre_sayisi; i++) {
                metrikler->confusion_matrix[i] += yerel_istatistik.confusion[i];
            }
        }
        metrikler->loss = static_cast<float>(toplam_kayip / (veri_kumesi.size()));
        metrikler->accuracy = 100.0F * (dogru_sayisi) /
                            (veri_kumesi.size());
        delete[] istatistikler;
        return metrikler;
    } catch (...) {
        delete[] istatistikler;
        throw;
    }
}

// Bir mini-batch egitilir: iscilere dagit, gradyanlari topla ve agirliklari guncelle.
void train_batch(CNN& ag, Dataset& egitim, const TrainingOptions& secenekler,
                 ParallelModelPool& havuz, WorkerStats* grup_istatistikleri,
                 int is_parcacigi_sayisi, std::size_t grup_baslangici, std::size_t grup_bitisi,
                 const std::atomic<bool>* iptal_istegi,
                 double& toplam_kayip, std::size_t& dogru_sayisi) {
    for (int i = 0; i < is_parcacigi_sayisi; i++) {
        grup_istatistikleri[i].loss = 0.0;
        grup_istatistikleri[i].dogru_sayisi = 0;
        grup_istatistikleri[i].samples = 0;
    }
    havuz.run([&](int isci_indeksi) {
        CNN& isci = havuz.ag(isci_indeksi);
        isci.copy_parameters_from(ag);
        isci.zero_grad();
        WorkerStats& yerel_istatistik = grup_istatistikleri[isci_indeksi];
        for (std::size_t ornek = grup_baslangici + isci_indeksi;
             ornek < grup_bitisi; ornek += is_parcacigi_sayisi) {
            if (iptal_istegi && iptal_istegi->load()) {
                return;
            }
            isci.forward(egitim.image(ornek));
            const int gercek_etiket = egitim.label(ornek);
            const int tahmin = isci.predicted_class_for_target(gercek_etiket);
            if (tahmin == gercek_etiket) {
                ++yerel_istatistik.dogru_sayisi;
            }
            yerel_istatistik.loss += isci.backward(gercek_etiket);
            ++yerel_istatistik.samples;
        }
    });
    if (iptal_istegi && iptal_istegi->load()) {
        throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
    }
    ag.zero_grad();
    int grup_ornek_sayisi = 0;
    for (int isci_indeksi = 0; isci_indeksi < is_parcacigi_sayisi; isci_indeksi++) {
        const WorkerStats& yerel_istatistik =
            grup_istatistikleri[isci_indeksi];
        if (yerel_istatistik.samples == 0) {
            continue;
        }
        ag.add_gradients_from(havuz.ag(isci_indeksi));
        toplam_kayip += yerel_istatistik.loss;
        dogru_sayisi += yerel_istatistik.dogru_sayisi;
        grup_ornek_sayisi += static_cast<int>(yerel_istatistik.samples);
    }
    ag.step(secenekler.learning_rate, grup_ornek_sayisi);
}

}  // namespace

TrainingOptions::TrainingOptions()
    : epochs(10), batch_size(16), cpu_threads(0), learning_rate(0.01F),
      shuffle_seed(2026U) {}

Metrics::Metrics(int classes)
    : loss(0.0F), accuracy(0.0F), class_count(classes),
      confusion_matrix(classes > 0 ? new std::uint64_t[static_cast<std::size_t>(classes) * classes]() : nullptr) {}

Metrics::~Metrics() { delete[] confusion_matrix; }

Metrics* Trainer::evaluate(CNN& ag, const Dataset& veri_kumesi) {
    if (veri_kumesi.empty()) {
        throw std::invalid_argument("Degerlendirme dataset'i bos");
    }
    const int threads = std::max(1, std::min(automatic_thread_count(),
        static_cast<int>(veri_kumesi.size())));
    ParallelModelPool havuz(ag.architecture(), threads);
    return evaluate_parallel(ag, veri_kumesi, havuz);
}

EpochReport* Trainer::train(CNN& ag, Dataset& egitim,
                            const Dataset* dogrulama,
                            const TrainingOptions& secenekler,
                            int& rapor_sayisi,
                            EpochCallback geri_cagirim,
                            void* geri_cagirim_baglam,
                            TrainingProgressCallback ilerleme_geri_cagrisi,
                            void* ilerleme_baglami,
                            const std::atomic<bool>* iptal_istegi) {
    if (egitim.empty()) {
        throw std::invalid_argument("Egitim dataset'i bos");
    }
    if (secenekler.epochs <= 0 || secenekler.batch_size <= 0 || secenekler.cpu_threads < 0 ||
        secenekler.learning_rate <= 0.0F) {
        throw std::invalid_argument("Egitim parametreleri gecersiz");
    }
    const int istenen_is_parcacigi = secenekler.cpu_threads == 0
        ? automatic_thread_count() : secenekler.cpu_threads;
    const int is_parcacigi_sayisi = std::max(1, std::min({istenen_is_parcacigi,
        secenekler.batch_size, static_cast<int>(egitim.size())}));
    ParallelModelPool havuz(ag.architecture(), is_parcacigi_sayisi);
    WorkerStats* grup_istatistikleri = nullptr;
    rapor_sayisi = secenekler.epochs;
    EpochReport* raporlar = nullptr;
    try {
        grup_istatistikleri = new WorkerStats[is_parcacigi_sayisi];
        raporlar = new EpochReport[rapor_sayisi];
        for (int epoch = 0; epoch < secenekler.epochs; epoch++) {
            if (iptal_istegi && iptal_istegi->load()) {
                throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
            }
            egitim.shuffle(secenekler.shuffle_seed + static_cast<std::uint32_t>(epoch));
            double toplam_kayip = 0.0;
            std::size_t dogru_sayisi = 0;
            for (std::size_t grup_baslangici = 0; grup_baslangici < egitim.size();
                 grup_baslangici += static_cast<std::size_t>(secenekler.batch_size)) {
                if (iptal_istegi && iptal_istegi->load()) {
                    throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
                }
                const std::size_t grup_bitisi = std::min(egitim.size(),
                    grup_baslangici + static_cast<std::size_t>(secenekler.batch_size));
                train_batch(ag, egitim, secenekler, havuz, grup_istatistikleri,
                            is_parcacigi_sayisi, grup_baslangici, grup_bitisi, iptal_istegi,
                            toplam_kayip, dogru_sayisi);
                if (ilerleme_geri_cagrisi) {
                    TrainingProgress ilerleme{};
                    ilerleme.epoch = epoch + 1;
                    ilerleme.total_epochs = secenekler.epochs;
                    ilerleme.processed_samples = grup_bitisi;
                    ilerleme.total_samples = egitim.size();
                    ilerleme.running_loss = static_cast<float>(
                        toplam_kayip / (grup_bitisi));
                    ilerleme.running_accuracy = 100.0F * (dogru_sayisi) /
                                                (grup_bitisi);
                    ilerleme_geri_cagrisi(ilerleme, ilerleme_baglami);
                }
            }

            EpochReport& rapor = raporlar[epoch];
            rapor.epoch = epoch + 1;
            rapor.training_loss = static_cast<float>(
                toplam_kayip / (egitim.size()));
            rapor.training_accuracy = 100.0F * (dogru_sayisi) /
                                       (egitim.size());
            rapor.validation_loss = 0.0F;
            rapor.validation_accuracy = 0.0F;
            if (dogrulama && !dogrulama->empty()) {
                Metrics* dogrulama_metrikleri = evaluate_parallel(ag, *dogrulama, havuz);
                rapor.validation_loss = dogrulama_metrikleri->loss;
                rapor.validation_accuracy = dogrulama_metrikleri->accuracy;
                delete dogrulama_metrikleri;
            }
            if (geri_cagirim) {
                geri_cagirim(rapor, geri_cagirim_baglam);
            }
        }
    } catch (...) {
        delete[] grup_istatistikleri;
        delete[] raporlar;
        throw;
    }
    delete[] grup_istatistikleri;
    return raporlar;
}

}  // namespace handwriting
