#pragma once

namespace handwriting {

class ReLULayer {
public:
    ReLULayer();
    ~ReLULayer();

    ReLULayer(const ReLULayer&) = delete;
    ReLULayer& operator=(const ReLULayer&) = delete;

    const float* forward(const float* girdi, int count);
    float* backward(const float* cikti_gradyani);

    int count() const { return eleman_sayisi_; }
    const float* output() const { return ciktilar_; }

private:
    int eleman_sayisi_;
    float* ciktilar_;
    float* girdi_gradyanlari_;

    void resize(int count);
};

}  // namespace handwriting
