#include "ReLULayer.h"

#include <stdexcept>

namespace handwriting {

ReLULayer::ReLULayer()
    : eleman_sayisi_(0), ciktilar_(nullptr), girdi_gradyanlari_(nullptr) {}

ReLULayer::~ReLULayer() {
    delete[] ciktilar_;
    delete[] girdi_gradyanlari_;
}

void ReLULayer::resize(int count) {
    if (count == eleman_sayisi_ && ciktilar_ && girdi_gradyanlari_) {
        return;
    }
    float* yeni_cikti = new float[count];
    float* yeni_girdi_gradyani = nullptr;
    try {
        yeni_girdi_gradyani = new float[count];
    } catch (...) {
        delete[] yeni_cikti;
        throw;
    }
    delete[] ciktilar_;
    delete[] girdi_gradyanlari_;
    ciktilar_ = yeni_cikti;
    girdi_gradyanlari_ = yeni_girdi_gradyani;
    eleman_sayisi_ = count;
}

const float* ReLULayer::forward(const float* girdi, int count) {
    if (!girdi || count <= 0) {
        throw std::invalid_argument("ReLU girdisi gecersiz");
    }
    resize(count);
    for (int i = 0; i < eleman_sayisi_; i++) {
        if (girdi[i] > 0.0F) {
            ciktilar_[i] = girdi[i];
        } else {
            ciktilar_[i] = 0.0F;
        }
    }
    return ciktilar_;
}

float* ReLULayer::backward(const float* cikti_gradyani) {
    if (!cikti_gradyani || !ciktilar_) {
        throw std::logic_error("ReLU backward icin once forward cagrilmali");
    }
    for (int i = 0; i < eleman_sayisi_; i++) {
        if (ciktilar_[i] > 0.0F) {
            girdi_gradyanlari_[i] = cikti_gradyani[i];
        } else {
            girdi_gradyanlari_[i] = 0.0F;
        }
    }
    return girdi_gradyanlari_;
}

}  // namespace handwriting
