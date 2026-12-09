#include "FullyConnectedLayer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>

namespace handwriting {

FullyConnectedLayer::FullyConnectedLayer(int girdi_sayisi, int cikti_sayisi,
                                         bool relu_kullan, std::mt19937& uretec)
    : girdi_sayisi_(girdi_sayisi), cikti_sayisi_(cikti_sayisi), relu_kullan_(relu_kullan),
      agirliklar_(nullptr), biaslar_(nullptr), agirlik_gradyanlari_(nullptr),
      bias_gradyanlari_(nullptr), girdi_bellegi_(nullptr), ciktilar_(nullptr),
      girdi_gradyanlari_(nullptr) {
    if (girdi_sayisi <= 0 || cikti_sayisi <= 0) {
        throw std::invalid_argument("FC boyutu gecersiz");
    }
    agirliklar_ = new float[weight_count()];
    biaslar_ = new float[cikti_sayisi_]();
    agirlik_gradyanlari_ = new float[weight_count()]();
    bias_gradyanlari_ = new float[cikti_sayisi_]();
    girdi_bellegi_ = new float[girdi_sayisi_];
    ciktilar_ = new float[cikti_sayisi_];
    girdi_gradyanlari_ = new float[girdi_sayisi_];

    const float standart_sapma = std::sqrt(2.0F / (girdi_sayisi_));
    std::normal_distribution<float> dagilim(0.0F, standart_sapma);
    for (int i = 0; i < weight_count(); i++) {
        agirliklar_[i] = dagilim(uretec);
    }
}

FullyConnectedLayer::~FullyConnectedLayer() {
    delete[] agirliklar_;
    delete[] biaslar_;
    delete[] agirlik_gradyanlari_;
    delete[] bias_gradyanlari_;
    delete[] girdi_bellegi_;
    delete[] ciktilar_;
    delete[] girdi_gradyanlari_;
}

const float* FullyConnectedLayer::forward(const float* girdi) {
    if (!girdi) {
        throw std::invalid_argument("FC girdisi null");
    }
    std::memcpy(girdi_bellegi_, girdi, sizeof(float) * girdi_sayisi_);
    // Her cikis noronu icin bias ile basla, tum girdileri topla.
    for (int cikti_noronu = 0; cikti_noronu < cikti_sayisi_; cikti_noronu++) {
        float toplam = biaslar_[cikti_noronu];
        const std::size_t satir_indeksi = std::size_t(cikti_noronu) * girdi_sayisi_;
        for (int i = 0; i < girdi_sayisi_; i++) {
            toplam += agirliklar_[satir_indeksi + i] * girdi_bellegi_[i];
        }
        if (relu_kullan_ && toplam < 0.0F) {
            toplam = 0.0F;
        }
        ciktilar_[cikti_noronu] = toplam;
    }
    return ciktilar_;
}

float* FullyConnectedLayer::backward(const float* cikti_gradyani) {
    if (!cikti_gradyani) {
        throw std::invalid_argument("FC gradient null");
    }
    std::fill(girdi_gradyanlari_, girdi_gradyanlari_ + girdi_sayisi_, 0.0F);
    for (int cikti_noronu = 0; cikti_noronu < cikti_sayisi_; cikti_noronu++) {
        float delta = cikti_gradyani[cikti_noronu];
        if (relu_kullan_ && ciktilar_[cikti_noronu] <= 0.0F) {
            delta = 0.0F;
        }
        bias_gradyanlari_[cikti_noronu] += delta;
        const std::size_t satir_indeksi = static_cast<std::size_t>(cikti_noronu) * girdi_sayisi_;
        for (int i = 0; i < girdi_sayisi_; i++) {
            agirlik_gradyanlari_[satir_indeksi + i] += delta * girdi_bellegi_[i];
            girdi_gradyanlari_[i] += delta * agirliklar_[satir_indeksi + i];
        }
    }
    return girdi_gradyanlari_;
}

void FullyConnectedLayer::zero_grad() {
    std::fill(agirlik_gradyanlari_, agirlik_gradyanlari_ + weight_count(), 0.0F);
    std::fill(bias_gradyanlari_, bias_gradyanlari_ + cikti_sayisi_, 0.0F);
}

void FullyConnectedLayer::step(float ogrenme_orani, int grup_boyutu) {
    if (grup_boyutu <= 0) {
        throw std::invalid_argument("Batch size sifirdan buyuk olmali");
    }
    const float olcek = ogrenme_orani / (grup_boyutu);
    for (int i = 0; i < weight_count(); i++) {
        agirliklar_[i] -= olcek * agirlik_gradyanlari_[i];
    }
    for (int i = 0; i < cikti_sayisi_; i++) {
        biaslar_[i] -= olcek * bias_gradyanlari_[i];
    }
}

void FullyConnectedLayer::copy_parameters_from(const FullyConnectedLayer& diger) {
    if (girdi_sayisi_ != diger.girdi_sayisi_ || cikti_sayisi_ != diger.cikti_sayisi_ ||
        relu_kullan_ != diger.relu_kullan_) {
        throw std::invalid_argument("FC parametre boyutlari uyusmuyor");
    }
    std::copy(diger.agirliklar_, diger.agirliklar_ + weight_count(), agirliklar_);
    std::copy(diger.biaslar_, diger.biaslar_ + cikti_sayisi_, biaslar_);
}

void FullyConnectedLayer::add_gradients_from(const FullyConnectedLayer& diger) {
    if (girdi_sayisi_ != diger.girdi_sayisi_ || cikti_sayisi_ != diger.cikti_sayisi_) {
        throw std::invalid_argument("FC gradient boyutlari uyusmuyor");
    }
    for (int i = 0; i < weight_count(); i++) {
        agirlik_gradyanlari_[i] += diger.agirlik_gradyanlari_[i];
    }
    for (int i = 0; i < cikti_sayisi_; i++) {
        bias_gradyanlari_[i] += diger.bias_gradyanlari_[i];
    }
}

void FullyConnectedLayer::write(std::ostream& dosya_akisi) const {
    dosya_akisi.write(reinterpret_cast<const char*>(agirliklar_), sizeof(float) * weight_count());
    dosya_akisi.write(reinterpret_cast<const char*>(biaslar_), sizeof(float) * cikti_sayisi_);
}

void FullyConnectedLayer::read(std::istream& dosya_akisi) {
    dosya_akisi.read(reinterpret_cast<char*>(agirliklar_), sizeof(float) * weight_count());
    dosya_akisi.read(reinterpret_cast<char*>(biaslar_), sizeof(float) * cikti_sayisi_);
    if (!dosya_akisi) {
        throw std::runtime_error("FC parametreleri okunamadi");
    }
}

}  // namespace handwriting
