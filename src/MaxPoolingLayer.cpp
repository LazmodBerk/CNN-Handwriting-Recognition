#include "MaxPoolingLayer.h"

#include <algorithm>
#include <cfloat>
#include <stdexcept>

namespace handwriting {

MaxPoolingLayer::MaxPoolingLayer(int havuz_boyutu, int adim)
    : havuz_boyutu_(havuz_boyutu), adim_(adim), ciktilar_(nullptr),
      maksimum_indeksleri_(nullptr), girdi_gradyanlari_(nullptr) {
    if (havuz_boyutu <= 0 || adim <= 0) {
        throw std::invalid_argument("Gecersiz pooling boyutu");
    }
}

MaxPoolingLayer::~MaxPoolingLayer() { release_buffers(); }

void MaxPoolingLayer::release_buffers() {
    delete[] ciktilar_;
    delete[] maksimum_indeksleri_;
    delete[] girdi_gradyanlari_;
    ciktilar_ = nullptr;
    maksimum_indeksleri_ = nullptr;
    girdi_gradyanlari_ = nullptr;
}

const float* MaxPoolingLayer::forward(const float* girdi, const TensorShape& girdi_boyutu) {
    if (!girdi || girdi_boyutu.elements() == 0) {
        throw std::invalid_argument("Pooling girdisi gecersiz");
    }
    TensorShape sonraki(girdi_boyutu.channels,
                     (girdi_boyutu.height - havuz_boyutu_) / adim_ + 1,
                     (girdi_boyutu.width - havuz_boyutu_) / adim_ + 1);
    if (sonraki.height <= 0 || sonraki.width <= 0) {
        throw std::invalid_argument("Pooling cikisi gecersiz");
    }
    if (!ciktilar_ || girdi_boyutu.channels != girdi_boyutu_.channels ||
        girdi_boyutu.height != girdi_boyutu_.height || girdi_boyutu.width != girdi_boyutu_.width) {
        release_buffers();
        girdi_boyutu_ = girdi_boyutu;
        cikti_boyutu_ = sonraki;
        ciktilar_ = new float[cikti_boyutu_.elements()];
        maksimum_indeksleri_ = new int[cikti_boyutu_.elements()];
        girdi_gradyanlari_ = new float[girdi_boyutu_.elements()];
    }

    const float* girdi_verisi = girdi;
    float* cikti_verisi = ciktilar_;
    int* maksimum_indeks_verisi = maksimum_indeksleri_;
    for (int kanal = 0; kanal < girdi_boyutu_.channels; kanal++) {
        for (int cikti_satiri = 0; cikti_satiri < cikti_boyutu_.height; cikti_satiri++) {
            for (int cikti_sutunu = 0; cikti_sutunu < cikti_boyutu_.width; cikti_sutunu++) {
                float en_buyuk = -FLT_MAX;
                int secilen_indeks = -1;
                for (int pencere_satiri = 0; pencere_satiri < havuz_boyutu_; pencere_satiri++) {
                    for (int pencere_sutunu = 0; pencere_sutunu < havuz_boyutu_; pencere_sutunu++) {
                        const int girdi_y = cikti_satiri * adim_ + pencere_satiri;
                        const int girdi_x = cikti_sutunu * adim_ + pencere_sutunu;
                        const int indeks = static_cast<int>(chw_index(
                            kanal, girdi_y, girdi_x, girdi_boyutu_.height, girdi_boyutu_.width));
                        const float deger = girdi_verisi[indeks];
                        if (deger > en_buyuk) {
                            en_buyuk = deger;
                            secilen_indeks = indeks;
                        }
                    }
                }
                const std::size_t cikti_indeksi = chw_index(
                    kanal, cikti_satiri, cikti_sutunu, cikti_boyutu_.height, cikti_boyutu_.width);
                cikti_verisi[cikti_indeksi] = en_buyuk;
                maksimum_indeks_verisi[cikti_indeksi] = secilen_indeks;
            }
        }
    }
    return ciktilar_;
}

float* MaxPoolingLayer::backward(const float* cikti_gradyani) {
    if (!cikti_gradyani || !maksimum_indeksleri_) {
        throw std::logic_error("Pooling backward once forward ister");
    }
    std::fill(girdi_gradyanlari_, girdi_gradyanlari_ + girdi_boyutu_.elements(), 0.0F);
    for (std::size_t i = 0; i < cikti_boyutu_.elements(); i++) {
        const int girdi_indeksi = maksimum_indeksleri_[i];
        if (girdi_indeksi >= 0) {
            girdi_gradyanlari_[girdi_indeksi] += cikti_gradyani[i];
        }
    }
    return girdi_gradyanlari_;
}

}  // namespace handwriting
