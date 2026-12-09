#include "ConvolutionLayer.h"
#include "Architecture.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace handwriting {

ConvolutionLayer::ConvolutionLayer(int girdi_kanal_sayisi, int cikti_kanal_sayisi,
                                   int filtre_boyutu, int adim, int dolgu,
                                   std::mt19937& uretec)
    : girdi_kanallari_(girdi_kanal_sayisi), cikti_kanallari_(cikti_kanal_sayisi),
      filtre_boyutu_(filtre_boyutu), adim_(adim), dolgu_(dolgu),
      girdi_yuksekligi_(0), girdi_genisligi_(0), cikti_yuksekligi_(0), cikti_genisligi_(0),
      agirliklar_(nullptr), biaslar_(nullptr), agirlik_gradyanlari_(nullptr),
      bias_gradyanlari_(nullptr), girdi_bellegi_(nullptr), ciktilar_(nullptr),
      girdi_gradyanlari_(nullptr) {
    if (girdi_kanal_sayisi <= 0 || cikti_kanal_sayisi <= 0 || filtre_boyutu <= 0 || adim <= 0) {
        throw std::invalid_argument("Gecersiz convolution boyutu");
    }
    const int agirlik_sayisi = weight_count();
    agirliklar_ = new float[agirlik_sayisi];
    biaslar_ = new float[cikti_kanallari_]();
    agirlik_gradyanlari_ = new float[agirlik_sayisi]();
    bias_gradyanlari_ = new float[cikti_kanallari_]();

    const float standart_sapma = std::sqrt(2.0F /
        (girdi_kanallari_ * filtre_boyutu_ * filtre_boyutu_));
    std::normal_distribution<float> dagilim(0.0F, standart_sapma);
    for (int i = 0; i < agirlik_sayisi; i++) {
        agirliklar_[i] = dagilim(uretec);
    }
}

ConvolutionLayer::~ConvolutionLayer() {
    delete[] agirliklar_;
    delete[] biaslar_;
    delete[] agirlik_gradyanlari_;
    delete[] bias_gradyanlari_;
    release_runtime_buffers();
}

int ConvolutionLayer::weight_count() const {
    return cikti_kanallari_ * girdi_kanallari_ * filtre_boyutu_ * filtre_boyutu_;
}

void ConvolutionLayer::release_runtime_buffers() {
    delete[] girdi_bellegi_;
    delete[] ciktilar_;
    delete[] girdi_gradyanlari_;
    girdi_bellegi_ = nullptr;
    ciktilar_ = nullptr;
    girdi_gradyanlari_ = nullptr;
}

const float* ConvolutionLayer::forward(const float* girdi, int girdi_yuksekligi, int girdi_genisligi) {
    if (!girdi || girdi_yuksekligi <= 0 || girdi_genisligi <= 0) {
        throw std::invalid_argument("Convolution girdisi gecersiz");
    }
    const int yeni_cikti_yuksekligi = (girdi_yuksekligi + 2 * dolgu_ - filtre_boyutu_) / adim_ + 1;
    const int yeni_cikti_genisligi = (girdi_genisligi + 2 * dolgu_ - filtre_boyutu_) / adim_ + 1;
    if (yeni_cikti_yuksekligi <= 0 || yeni_cikti_genisligi <= 0) {
        throw std::invalid_argument("Convolution cikis boyutu gecersiz");
    }
    if (girdi_yuksekligi_ != girdi_yuksekligi || girdi_genisligi_ != girdi_genisligi || !ciktilar_) {
        release_runtime_buffers();
        girdi_yuksekligi_ = girdi_yuksekligi;
        girdi_genisligi_ = girdi_genisligi;
        cikti_yuksekligi_ = yeni_cikti_yuksekligi;
        cikti_genisligi_ = yeni_cikti_genisligi;
        girdi_bellegi_ = new float[input_count()];
        ciktilar_ = new float[output_count()];
        girdi_gradyanlari_ = new float[input_count()];
    }
    std::memcpy(girdi_bellegi_, girdi, sizeof(float) * input_count());

    const float* girdi_verisi = girdi_bellegi_;
    const float* filtre_verisi = agirliklar_;
    const float* bias_verisi = biaslar_;
    float* cikti_verisi = ciktilar_;
    if (adim_ == 1) {
        const int cikti_kanal_alani = cikti_yuksekligi_ * cikti_genisligi_;
        const int girdi_kanal_alani = girdi_yuksekligi_ * girdi_genisligi_;
        for (int cikti_kanali = 0; cikti_kanali < cikti_kanallari_; cikti_kanali++) {
            float* cikti_kanal_verisi = cikti_verisi +
                static_cast<std::size_t>(cikti_kanali) * cikti_kanal_alani;
            std::fill(cikti_kanal_verisi, cikti_kanal_verisi + cikti_kanal_alani, bias_verisi[cikti_kanali]);
            for (int girdi_kanali = 0; girdi_kanali < girdi_kanallari_; girdi_kanali++) {
                const float* girdi_kanal_verisi = girdi_verisi +
                    static_cast<std::size_t>(girdi_kanali) * girdi_kanal_alani;
                for (int filtre_satiri = 0; filtre_satiri < filtre_boyutu_; filtre_satiri++) {
                    const int cikti_satir_baslangici = std::max(0, dolgu_ - filtre_satiri);
                    const int cikti_satir_bitisi = std::min(cikti_yuksekligi_, girdi_yuksekligi_ + dolgu_ - filtre_satiri);
                    for (int filtre_sutunu = 0; filtre_sutunu < filtre_boyutu_; filtre_sutunu++) {
                        const int cikti_sutun_baslangici = std::max(0, dolgu_ - filtre_sutunu);
                        const int cikti_sutun_bitisi = std::min(cikti_genisligi_, girdi_genisligi_ + dolgu_ - filtre_sutunu);
                        const float agirlik = filtre_verisi[kernel_index(
                            cikti_kanali, girdi_kanali, filtre_satiri, filtre_sutunu, girdi_kanallari_, filtre_boyutu_)];
                        for (int cikti_satiri = cikti_satir_baslangici; cikti_satiri < cikti_satir_bitisi; cikti_satiri++) {
                            const int girdi_y = cikti_satiri + filtre_satiri - dolgu_;
                            const float* girdi_satir_verisi = girdi_kanal_verisi +
                                static_cast<std::size_t>(girdi_y) * girdi_genisligi_ + cikti_sutun_baslangici + filtre_sutunu - dolgu_;
                            float* cikti_satir_verisi = cikti_kanal_verisi +
                                static_cast<std::size_t>(cikti_satiri) * cikti_genisligi_ + cikti_sutun_baslangici;
                            const int satir_genisligi = cikti_sutun_bitisi - cikti_sutun_baslangici;
                            for (int x = 0; x < satir_genisligi; x++) {
                                cikti_satir_verisi[x] += girdi_satir_verisi[x] * agirlik;
                            }
                        }
                    }
                }
            }
        }
        return ciktilar_;
    }
    for (int cikti_kanali = 0; cikti_kanali < cikti_kanallari_; cikti_kanali++) {
        for (int cikti_satiri = 0; cikti_satiri < cikti_yuksekligi_; cikti_satiri++) {
            for (int cikti_sutunu = 0; cikti_sutunu < cikti_genisligi_; cikti_sutunu++) {
                float toplam = bias_verisi[cikti_kanali];
                for (int girdi_kanali = 0; girdi_kanali < girdi_kanallari_; girdi_kanali++) {
                    for (int filtre_satiri = 0; filtre_satiri < filtre_boyutu_; filtre_satiri++) {
                        const int girdi_y = cikti_satiri * adim_ + filtre_satiri - dolgu_;
                        if (girdi_y < 0 || girdi_y >= girdi_yuksekligi_) {
                            continue;
                        }
                        for (int filtre_sutunu = 0; filtre_sutunu < filtre_boyutu_; filtre_sutunu++) {
                            const int girdi_x = cikti_sutunu * adim_ + filtre_sutunu - dolgu_;
                            if (girdi_x < 0 || girdi_x >= girdi_genisligi_) {
                                continue;
                            }
                            const std::size_t girdi_indeksi = chw_index(girdi_kanali, girdi_y, girdi_x, girdi_yuksekligi_, girdi_genisligi_);
                            const std::size_t agirlik_indeksi = kernel_index(
                                cikti_kanali, girdi_kanali, filtre_satiri, filtre_sutunu, girdi_kanallari_, filtre_boyutu_);
                            toplam += girdi_verisi[girdi_indeksi] * filtre_verisi[agirlik_indeksi];
                        }
                    }
                }
                const std::size_t cikti_indeksi = chw_index(
                    cikti_kanali, cikti_satiri, cikti_sutunu, cikti_yuksekligi_, cikti_genisligi_);
                cikti_verisi[cikti_indeksi] = toplam;
            }
        }
    }
    return ciktilar_;
}

float* ConvolutionLayer::backward(const float* cikti_gradyani) {
    if (!cikti_gradyani || !ciktilar_ || !girdi_bellegi_) {
        throw std::logic_error("Convolution backward icin once forward cagrilmali");
    }
    std::fill(girdi_gradyanlari_, girdi_gradyanlari_ + input_count(), 0.0F);
    const float* ust_gradyan = cikti_gradyani;
    const float* saklanan_girdi = girdi_bellegi_;
    const float* filtre_verisi = agirliklar_;
    float* filtre_gradyani = agirlik_gradyanlari_;
    float* bias_gradyani = bias_gradyanlari_;
    float* girdi_gradyani = girdi_gradyanlari_;

    if (adim_ == 1) {
        const int cikti_kanal_alani = cikti_yuksekligi_ * cikti_genisligi_;
        const int girdi_kanal_alani = girdi_yuksekligi_ * girdi_genisligi_;
        for (int cikti_kanali = 0; cikti_kanali < cikti_kanallari_; cikti_kanali++) {
            const float* ust_gradyan_kanali = ust_gradyan +
                static_cast<std::size_t>(cikti_kanali) * cikti_kanal_alani;
            float bias_toplami = 0.0F;
            for (int i = 0; i < cikti_kanal_alani; i++) {
                bias_toplami += ust_gradyan_kanali[i];
            }
            bias_gradyani[cikti_kanali] += bias_toplami;
            for (int girdi_kanali = 0; girdi_kanali < girdi_kanallari_; girdi_kanali++) {
                const float* girdi_kanal_verisi = saklanan_girdi +
                    static_cast<std::size_t>(girdi_kanali) * girdi_kanal_alani;
                float* girdi_gradyan_kanali = girdi_gradyani +
                    static_cast<std::size_t>(girdi_kanali) * girdi_kanal_alani;
                for (int filtre_satiri = 0; filtre_satiri < filtre_boyutu_; filtre_satiri++) {
                    const int cikti_satir_baslangici = std::max(0, dolgu_ - filtre_satiri);
                    const int cikti_satir_bitisi = std::min(cikti_yuksekligi_, girdi_yuksekligi_ + dolgu_ - filtre_satiri);
                    for (int filtre_sutunu = 0; filtre_sutunu < filtre_boyutu_; filtre_sutunu++) {
                        const int cikti_sutun_baslangici = std::max(0, dolgu_ - filtre_sutunu);
                        const int cikti_sutun_bitisi = std::min(cikti_genisligi_, girdi_genisligi_ + dolgu_ - filtre_sutunu);
                        const std::size_t agirlik_indeksi = kernel_index(
                            cikti_kanali, girdi_kanali, filtre_satiri, filtre_sutunu, girdi_kanallari_, filtre_boyutu_);
                        const float agirlik = filtre_verisi[agirlik_indeksi];
                        float agirlik_toplami = 0.0F;
                        for (int cikti_satiri = cikti_satir_baslangici; cikti_satiri < cikti_satir_bitisi; cikti_satiri++) {
                            const int girdi_y = cikti_satiri + filtre_satiri - dolgu_;
                            const float* ust_gradyan_satiri = ust_gradyan_kanali +
                                static_cast<std::size_t>(cikti_satiri) * cikti_genisligi_ + cikti_sutun_baslangici;
                            const float* girdi_satir_verisi = girdi_kanal_verisi +
                                static_cast<std::size_t>(girdi_y) * girdi_genisligi_ + cikti_sutun_baslangici + filtre_sutunu - dolgu_;
                            float* girdi_gradyan_satiri = girdi_gradyan_kanali +
                                static_cast<std::size_t>(girdi_y) * girdi_genisligi_ + cikti_sutun_baslangici + filtre_sutunu - dolgu_;
                            const int satir_genisligi = cikti_sutun_bitisi - cikti_sutun_baslangici;
                            for (int x = 0; x < satir_genisligi; x++) {
                                const float delta = ust_gradyan_satiri[x];
                                agirlik_toplami += delta * girdi_satir_verisi[x];
                                girdi_gradyan_satiri[x] += delta * agirlik;
                            }
                        }
                        filtre_gradyani[agirlik_indeksi] += agirlik_toplami;
                    }
                }
            }
        }
        return girdi_gradyanlari_;
    }

    for (int cikti_kanali = 0; cikti_kanali < cikti_kanallari_; cikti_kanali++) {
        for (int cikti_satiri = 0; cikti_satiri < cikti_yuksekligi_; cikti_satiri++) {
            for (int cikti_sutunu = 0; cikti_sutunu < cikti_genisligi_; cikti_sutunu++) {
                const std::size_t cikti_indeksi = chw_index(
                    cikti_kanali, cikti_satiri, cikti_sutunu, cikti_yuksekligi_, cikti_genisligi_);
                const float delta = ust_gradyan[cikti_indeksi];
                bias_gradyani[cikti_kanali] += delta;

                for (int girdi_kanali = 0; girdi_kanali < girdi_kanallari_; girdi_kanali++) {
                    for (int filtre_satiri = 0; filtre_satiri < filtre_boyutu_; filtre_satiri++) {
                        const int girdi_y = cikti_satiri * adim_ + filtre_satiri - dolgu_;
                        if (girdi_y < 0 || girdi_y >= girdi_yuksekligi_) {
                            continue;
                        }
                        for (int filtre_sutunu = 0; filtre_sutunu < filtre_boyutu_; filtre_sutunu++) {
                            const int girdi_x = cikti_sutunu * adim_ + filtre_sutunu - dolgu_;
                            if (girdi_x < 0 || girdi_x >= girdi_genisligi_) {
                                continue;
                            }
                            const std::size_t girdi_indeksi = chw_index(girdi_kanali, girdi_y, girdi_x, girdi_yuksekligi_, girdi_genisligi_);
                            const std::size_t agirlik_indeksi = kernel_index(
                                cikti_kanali, girdi_kanali, filtre_satiri, filtre_sutunu, girdi_kanallari_, filtre_boyutu_);
                            filtre_gradyani[agirlik_indeksi] +=
                                delta * saklanan_girdi[girdi_indeksi];
                            // Bu toplama, tam convolution geri yayilimini (180 derece donuk
                            // kernel etkisini) forward indekslerinin ters eslemesiyle gerceklestirir.
                            girdi_gradyani[girdi_indeksi] +=
                                delta * filtre_verisi[agirlik_indeksi];
                        }
                    }
                }
            }
        }
    }
    return girdi_gradyanlari_;
}

void ConvolutionLayer::zero_grad() {
    std::fill(agirlik_gradyanlari_, agirlik_gradyanlari_ + weight_count(), 0.0F);
    std::fill(bias_gradyanlari_, bias_gradyanlari_ + cikti_kanallari_, 0.0F);
}

void ConvolutionLayer::step(float ogrenme_orani, int grup_boyutu) {
    if (grup_boyutu <= 0) {
        throw std::invalid_argument("Batch size sifirdan buyuk olmali");
    }
    const float olcek = ogrenme_orani / (grup_boyutu);
    for (int i = 0; i < weight_count(); i++) {
        agirliklar_[i] -= olcek * agirlik_gradyanlari_[i];
    }
    for (int i = 0; i < cikti_kanallari_; i++) {
        biaslar_[i] -= olcek * bias_gradyanlari_[i];
    }
}

void ConvolutionLayer::copy_parameters_from(const ConvolutionLayer& diger) {
    if (girdi_kanallari_ != diger.girdi_kanallari_ ||
        cikti_kanallari_ != diger.cikti_kanallari_ ||
        filtre_boyutu_ != diger.filtre_boyutu_ || adim_ != diger.adim_ ||
        dolgu_ != diger.dolgu_) {
        throw std::invalid_argument("Convolution parametre boyutlari uyusmuyor");
    }
    std::copy(diger.agirliklar_, diger.agirliklar_ + weight_count(), agirliklar_);
    std::copy(diger.biaslar_, diger.biaslar_ + cikti_kanallari_, biaslar_);
}

void ConvolutionLayer::add_gradients_from(const ConvolutionLayer& diger) {
    if (girdi_kanallari_ != diger.girdi_kanallari_ ||
        cikti_kanallari_ != diger.cikti_kanallari_ ||
        filtre_boyutu_ != diger.filtre_boyutu_) {
        throw std::invalid_argument("Convolution gradient boyutlari uyusmuyor");
    }
    for (int i = 0; i < weight_count(); i++) {
        agirlik_gradyanlari_[i] += diger.agirlik_gradyanlari_[i];
    }
    for (int i = 0; i < cikti_kanallari_; i++) {
        bias_gradyanlari_[i] += diger.bias_gradyanlari_[i];
    }
}

void ConvolutionLayer::write(std::ostream& dosya_akisi) const {
    dosya_akisi.write(reinterpret_cast<const char*>(agirliklar_), sizeof(float) * weight_count());
    dosya_akisi.write(reinterpret_cast<const char*>(biaslar_), sizeof(float) * cikti_kanallari_);
}

void ConvolutionLayer::read(std::istream& dosya_akisi) {
    dosya_akisi.read(reinterpret_cast<char*>(agirliklar_), sizeof(float) * weight_count());
    dosya_akisi.read(reinterpret_cast<char*>(biaslar_), sizeof(float) * cikti_kanallari_);
    if (!dosya_akisi) {
        throw std::runtime_error("Convolution parametreleri okunamadi");
    }
}

}  // namespace handwriting
