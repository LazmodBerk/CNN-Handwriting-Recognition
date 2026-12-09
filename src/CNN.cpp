#include "CNN.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>

namespace handwriting {
namespace {

const char kModelMagicV1[8] = {'H', 'W', 'C', 'N', 'N', '0', '1', '\0'};
const char kModelMagicV2[8] = {'H', 'W', 'C', 'N', 'N', '0', '2', '\0'};

void write_int(std::ostream& dosya_akisi, int deger) {
    dosya_akisi.write(reinterpret_cast<const char*>(&deger), sizeof(deger));
}

int read_int(std::istream& dosya_akisi) {
    int deger = 0;
    dosya_akisi.read(reinterpret_cast<char*>(&deger), sizeof(deger));
    if (!dosya_akisi) {
        throw std::runtime_error("Model dosyasi eksik veya bozuk");
    }
    return deger;
}

void write_string(std::ostream& dosya_akisi, const std::string& deger) {
    write_int(dosya_akisi, static_cast<int>(deger.size()));
    dosya_akisi.write(deger.data(), static_cast<std::streamsize>(deger.size()));
}

std::string read_string(std::istream& dosya_akisi) {
    const int uzunluk = read_int(dosya_akisi);
    if (uzunluk < 0 || uzunluk > 1024 * 1024) {
        throw std::runtime_error("Model string uzunlugu gecersiz");
    }
    char* text = new char[static_cast<std::size_t>(uzunluk) + 1];
    dosya_akisi.read(text, uzunluk);
    if (!dosya_akisi) {
        delete[] text;
        throw std::runtime_error("Model string verisi eksik");
    }
    text[uzunluk] = '\0';
    std::string sonuc(text, static_cast<std::size_t>(uzunluk));
    delete[] text;
    return sonuc;
}

TensorShape convolution_shape(const TensorShape& girdi, int filtre_sayisi,
                              int filtre, int adim, int dolgu) {
    return TensorShape(filtre_sayisi,
        (girdi.height + 2 * dolgu - filtre) / adim + 1,
        (girdi.width + 2 * dolgu - filtre) / adim + 1);
}

TensorShape pooling_shape(const TensorShape& girdi, int size, int adim) {
    return TensorShape(girdi.channels,
        (girdi.height - size) / adim + 1,
        (girdi.width - size) / adim + 1);
}

}  // namespace

Prediction::Prediction(int sayi)
    : class_index(-1), probability(0.0F), probability_count(sayi),
      probabilities(sayi > 0 ? new float[sayi] : nullptr) {}

Prediction::~Prediction() { delete[] probabilities; }

CNN::CNN(const Architecture& architecture, std::uint32_t rastgelelik_tohumu)
    : mimari_(architecture), evrisim_katmanlari_(nullptr), relu_katmanlari_(nullptr), havuzlama_katmanlari_(nullptr),
      tam_baglantili_katmanlar_(nullptr), tam_baglantili_katman_sayisi_(0),
      logitler_(nullptr), olasiliklar_(nullptr), ortak_katman_sayisi_(0),
      rakam_ornek_sayisi_(0), harf_ornek_sayisi_(0) {
    validate_architecture();
    std::mt19937 uretec(rastgelelik_tohumu);

    evrisim_katmanlari_ = new ConvolutionLayer*[3];
    relu_katmanlari_ = new ReLULayer*[3];
    havuzlama_katmanlari_ = new MaxPoolingLayer*[2];
    for (int i = 0; i < 3; i++) {
        evrisim_katmanlari_[i] = nullptr;
    }
    for (int i = 0; i < 3; i++) {
        relu_katmanlari_[i] = nullptr;
    }
    for (int i = 0; i < 2; i++) {
        havuzlama_katmanlari_[i] = nullptr;
    }

    try {
        evrisim_katmanlari_[0] = new ConvolutionLayer(
            mimari_.input_channels, mimari_.conv1_filters,
            mimari_.kernel_size, mimari_.conv_stride,
            mimari_.conv_padding, uretec);
        evrisim_katmanlari_[1] = new ConvolutionLayer(
            mimari_.conv1_filters, mimari_.conv2_filters,
            mimari_.kernel_size, mimari_.conv_stride,
            mimari_.conv_padding, uretec);
        evrisim_katmanlari_[2] = new ConvolutionLayer(
            mimari_.conv2_filters, mimari_.conv3_filters,
            mimari_.kernel_size, mimari_.conv_stride,
            mimari_.conv_padding, uretec);
        for (int i = 0; i < 3; i++) {
            relu_katmanlari_[i] = new ReLULayer();
        }
        havuzlama_katmanlari_[0] = new MaxPoolingLayer(mimari_.pool_size, mimari_.pool_stride);
        havuzlama_katmanlari_[1] = new MaxPoolingLayer(mimari_.pool_size, mimari_.pool_stride);

        const TensorShape girdi_boyutu(mimari_.input_channels,
                                      mimari_.input_height,
                                      mimari_.input_width);
        evrisim_boyutlari_[0] = convolution_shape(girdi_boyutu, mimari_.conv1_filters,
            mimari_.kernel_size, mimari_.conv_stride, mimari_.conv_padding);
        havuzlama_boyutlari_[0] = pooling_shape(evrisim_boyutlari_[0], mimari_.pool_size,
                                       mimari_.pool_stride);
        evrisim_boyutlari_[1] = convolution_shape(havuzlama_boyutlari_[0], mimari_.conv2_filters,
            mimari_.kernel_size, mimari_.conv_stride, mimari_.conv_padding);
        havuzlama_boyutlari_[1] = pooling_shape(evrisim_boyutlari_[1], mimari_.pool_size,
                                       mimari_.pool_stride);
        evrisim_boyutlari_[2] = convolution_shape(havuzlama_boyutlari_[1], mimari_.conv3_filters,
            mimari_.kernel_size, mimari_.conv_stride, mimari_.conv_padding);

        ortak_katman_sayisi_ = mimari_.fully_connected_layer_count - 1;
        tam_baglantili_katman_sayisi_ = mimari_.fully_connected_layer_count +
                                 (mimari_.separate_output_heads ? 1 : 0);
        tam_baglantili_katmanlar_ = new FullyConnectedLayer*[tam_baglantili_katman_sayisi_];
        for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
            tam_baglantili_katmanlar_[i] = nullptr;
        }
        const int duzlestirilmis_boyut = evrisim_boyutlari_[2].elements();
        tam_baglantili_katmanlar_[0] = new FullyConnectedLayer(
            duzlestirilmis_boyut, mimari_.fc1_neurons, true, uretec);
        if (mimari_.separate_output_heads) {
            if (mimari_.fully_connected_layer_count == 3) {
                tam_baglantili_katmanlar_[1] = new FullyConnectedLayer(
                    mimari_.fc1_neurons, mimari_.fc2_neurons, true, uretec);
            }
            const int baslik_girdisi = mimari_.fully_connected_layer_count == 2
                ? mimari_.fc1_neurons : mimari_.fc2_neurons;
            tam_baglantili_katmanlar_[ortak_katman_sayisi_] =
                new FullyConnectedLayer(baslik_girdisi, 10, false, uretec);
            tam_baglantili_katmanlar_[ortak_katman_sayisi_ + 1] =
                new FullyConnectedLayer(baslik_girdisi, 26, false, uretec);
        } else if (tam_baglantili_katman_sayisi_ == 2) {
            tam_baglantili_katmanlar_[1] = new FullyConnectedLayer(
                mimari_.fc1_neurons, mimari_.output_classes, false, uretec);
        } else {
            tam_baglantili_katmanlar_[1] = new FullyConnectedLayer(
                mimari_.fc1_neurons, mimari_.fc2_neurons, true, uretec);
            tam_baglantili_katmanlar_[2] = new FullyConnectedLayer(
                mimari_.fc2_neurons, mimari_.output_classes, false, uretec);
        }
        logitler_ = new float[mimari_.output_classes];
        olasiliklar_ = new float[mimari_.output_classes];
    } catch (...) {
        if (evrisim_katmanlari_) {
            for (int i = 0; i < 3; i++) {
                delete evrisim_katmanlari_[i];
            }
        }
        if (havuzlama_katmanlari_) {
            for (int i = 0; i < 2; i++) {
                delete havuzlama_katmanlari_[i];
            }
        }
        if (relu_katmanlari_) {
            for (int i = 0; i < 3; i++) {
                delete relu_katmanlari_[i];
            }
        }
        if (tam_baglantili_katmanlar_) {
            for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
                delete tam_baglantili_katmanlar_[i];
            }
        }
        delete[] evrisim_katmanlari_;
        delete[] relu_katmanlari_;
        delete[] havuzlama_katmanlari_;
        delete[] tam_baglantili_katmanlar_;
        delete[] logitler_;
        delete[] olasiliklar_;
        throw;
    }
}

CNN::~CNN() {
    if (evrisim_katmanlari_) {
        for (int i = 0; i < 3; i++) {
            delete evrisim_katmanlari_[i];
        }
    }
    if (havuzlama_katmanlari_) {
        for (int i = 0; i < 2; i++) {
            delete havuzlama_katmanlari_[i];
        }
    }
    if (relu_katmanlari_) {
        for (int i = 0; i < 3; i++) {
            delete relu_katmanlari_[i];
        }
    }
    if (tam_baglantili_katmanlar_) {
        for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
            delete tam_baglantili_katmanlar_[i];
        }
    }
    delete[] evrisim_katmanlari_;
    delete[] relu_katmanlari_;
    delete[] havuzlama_katmanlari_;
    delete[] tam_baglantili_katmanlar_;
    delete[] logitler_;
    delete[] olasiliklar_;
}

void CNN::validate_architecture() const {
    if (mimari_.input_channels <= 0 || mimari_.input_height <= 0 ||
        mimari_.input_width <= 0 || mimari_.conv1_filters <= 0 ||
        mimari_.conv2_filters <= 0 || mimari_.conv3_filters <= 0 ||
        mimari_.kernel_size <= 0 || mimari_.conv_stride <= 0 ||
        mimari_.pool_size <= 0 || mimari_.pool_stride <= 0 ||
        mimari_.fc1_neurons <= 0 || mimari_.output_classes <= 1) {
        throw std::invalid_argument("CNN mimarisi gecersiz");
    }
    if (mimari_.fully_connected_layer_count != 2 &&
        mimari_.fully_connected_layer_count != 3) {
        throw std::invalid_argument("FC katman sayisi yalnizca 2 veya 3 olabilir");
    }
    if (mimari_.fully_connected_layer_count == 3 && mimari_.fc2_neurons <= 0) {
        throw std::invalid_argument("3 FC mimarisi icin FC2 noron sayisi gerekli");
    }
    if (mimari_.separate_output_heads && mimari_.output_classes != 36) {
        throw std::invalid_argument("Ayri rakam/harf basliklari 10+26=36 sinif gerektirir");
    }
}

void CNN::stable_softmax(const float* logitler, int sayi, float* probabilities) {
    float en_buyuk = *logitler;
    for (int i = 1; i < sayi; i++) {
        en_buyuk = std::max(en_buyuk, logitler[i]);
    }
    float toplam = 0.0F;
    for (int i = 0; i < sayi; i++) {
        probabilities[i] = std::exp(logitler[i] - en_buyuk);
        toplam += probabilities[i];
    }
    if (toplam <= std::numeric_limits<float>::min()) {
        throw std::runtime_error("Softmax toplami sifir");
    }
    for (int i = 0; i < sayi; i++) {
        probabilities[i] /= toplam;
    }
}

const float* CNN::forward(const float* girdi) {
    if (!girdi) {
        throw std::invalid_argument("CNN girdisi null");
    }
    const float* aktivasyon = evrisim_katmanlari_[0]->forward(
        girdi, mimari_.input_height, mimari_.input_width);
    aktivasyon = relu_katmanlari_[0]->forward(aktivasyon, evrisim_katmanlari_[0]->output_count());
    aktivasyon = havuzlama_katmanlari_[0]->forward(aktivasyon, evrisim_boyutlari_[0]);
    aktivasyon = evrisim_katmanlari_[1]->forward(
        aktivasyon, havuzlama_boyutlari_[0].height, havuzlama_boyutlari_[0].width);
    aktivasyon = relu_katmanlari_[1]->forward(aktivasyon, evrisim_katmanlari_[1]->output_count());
    aktivasyon = havuzlama_katmanlari_[1]->forward(aktivasyon, evrisim_boyutlari_[1]);
    aktivasyon = evrisim_katmanlari_[2]->forward(
        aktivasyon, havuzlama_boyutlari_[1].height, havuzlama_boyutlari_[1].width);
    aktivasyon = relu_katmanlari_[2]->forward(aktivasyon, evrisim_katmanlari_[2]->output_count());

    if (mimari_.separate_output_heads) {
        for (int i = 0; i < ortak_katman_sayisi_; i++) {
            aktivasyon = tam_baglantili_katmanlar_[i]->forward(aktivasyon);
        }
        const float* rakam_logitleri =
            tam_baglantili_katmanlar_[ortak_katman_sayisi_]->forward(aktivasyon);
        std::memcpy(logitler_, rakam_logitleri, sizeof(float) * 10);
        const float* harf_logitleri =
            tam_baglantili_katmanlar_[ortak_katman_sayisi_ + 1]->forward(aktivasyon);
        std::memcpy(logitler_ + 10, harf_logitleri, sizeof(float) * 26);
        stable_softmax(logitler_, 10, olasiliklar_);
        stable_softmax(logitler_ + 10, 26, olasiliklar_ + 10);
        return olasiliklar_;
    }
    for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
        aktivasyon = tam_baglantili_katmanlar_[i]->forward(aktivasyon);
    }
    std::memcpy(logitler_, aktivasyon, sizeof(float) * mimari_.output_classes);
    stable_softmax(logitler_, mimari_.output_classes, olasiliklar_);
    return olasiliklar_;
}

float CNN::backward(int hedef_sinif) {
    if (hedef_sinif < 0 || hedef_sinif >= mimari_.output_classes) {
        throw std::out_of_range("Hedef sinif model araligi disinda");
    }
    const float hedef_olasilik = std::max(olasiliklar_[hedef_sinif], 1.0e-12F);
    const float kayip = -std::log(hedef_olasilik);
    if (mimari_.separate_output_heads) {
        const bool rakam_mi = hedef_sinif < 10;
        const int ofset = rakam_mi ? 0 : 10;
        const int sayi = rakam_mi ? 10 : 26;
        const int yerel_hedef = hedef_sinif - ofset;
        float* cikti_gradyani = new float[sayi];
        std::memcpy(cikti_gradyani, olasiliklar_ + ofset, sizeof(float) * sayi);
        cikti_gradyani[yerel_hedef] -= 1.0F;
        const int baslik_indeksi = ortak_katman_sayisi_ + (rakam_mi ? 0 : 1);
        float* gradyan = tam_baglantili_katmanlar_[baslik_indeksi]->backward(cikti_gradyani);
        delete[] cikti_gradyani;
        if (rakam_mi) {
            rakam_ornek_sayisi_++;
        } else {
            harf_ornek_sayisi_++;
        }
        for (int i = ortak_katman_sayisi_ - 1; i >= 0; --i) {
            gradyan = tam_baglantili_katmanlar_[i]->backward(gradyan);
        }
        backward_feature_layers(gradyan);
        return kayip;
    }
    float* cikti_gradyani = new float[mimari_.output_classes];
    std::memcpy(cikti_gradyani, olasiliklar_, sizeof(float) * mimari_.output_classes);
    cikti_gradyani[hedef_sinif] -= 1.0F;

    float* gradyan = tam_baglantili_katmanlar_[tam_baglantili_katman_sayisi_ - 1]->backward(cikti_gradyani);
    delete[] cikti_gradyani;
    for (int i = tam_baglantili_katman_sayisi_ - 2; i >= 0; --i) {
        gradyan = tam_baglantili_katmanlar_[i]->backward(gradyan);
    }
    backward_feature_layers(gradyan);
    return kayip;
}

// Ortak evrisim, ReLU ve pooling katmanlarinda geriye dogru ilerle.
void CNN::backward_feature_layers(float* gradyan) {
    gradyan = relu_katmanlari_[2]->backward(gradyan);
    gradyan = evrisim_katmanlari_[2]->backward(gradyan);
    gradyan = havuzlama_katmanlari_[1]->backward(gradyan);
    gradyan = relu_katmanlari_[1]->backward(gradyan);
    gradyan = evrisim_katmanlari_[1]->backward(gradyan);
    gradyan = havuzlama_katmanlari_[0]->backward(gradyan);
    gradyan = relu_katmanlari_[0]->backward(gradyan);
    evrisim_katmanlari_[0]->backward(gradyan);
}

void CNN::zero_grad() {
    for (int i = 0; i < 3; i++) {
        evrisim_katmanlari_[i]->zero_grad();
    }
    for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
        tam_baglantili_katmanlar_[i]->zero_grad();
    }
    rakam_ornek_sayisi_ = 0;
    harf_ornek_sayisi_ = 0;
}

void CNN::step(float ogrenme_orani, int grup_boyutu) {
    for (int i = 0; i < 3; i++) {
        evrisim_katmanlari_[i]->step(ogrenme_orani, grup_boyutu);
    }
    for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
        int bolen = grup_boyutu;
        if (mimari_.separate_output_heads && i >= ortak_katman_sayisi_) {
            bolen = i == ortak_katman_sayisi_
                ? rakam_ornek_sayisi_ : harf_ornek_sayisi_;
            if (bolen == 0) {
                continue;
            }
        }
        tam_baglantili_katmanlar_[i]->step(ogrenme_orani, bolen);
    }
}

void CNN::copy_parameters_from(const CNN& diger) {
    if (tam_baglantili_katman_sayisi_ != diger.tam_baglantili_katman_sayisi_ ||
        mimari_.output_classes != diger.mimari_.output_classes ||
        mimari_.separate_output_heads != diger.mimari_.separate_output_heads) {
        throw std::invalid_argument("CNN mimarileri parametre kopyasi icin uyusmuyor");
    }
    for (int i = 0; i < 3; i++) {
        evrisim_katmanlari_[i]->copy_parameters_from(*diger.evrisim_katmanlari_[i]);
    }
    for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
        tam_baglantili_katmanlar_[i]->copy_parameters_from(*diger.tam_baglantili_katmanlar_[i]);
    }
}

void CNN::add_gradients_from(const CNN& diger) {
    if (tam_baglantili_katman_sayisi_ != diger.tam_baglantili_katman_sayisi_ ||
        mimari_.output_classes != diger.mimari_.output_classes ||
        mimari_.separate_output_heads != diger.mimari_.separate_output_heads) {
        throw std::invalid_argument("CNN mimarileri gradient birlestirme icin uyusmuyor");
    }
    for (int i = 0; i < 3; i++) {
        evrisim_katmanlari_[i]->add_gradients_from(*diger.evrisim_katmanlari_[i]);
    }
    for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
        tam_baglantili_katmanlar_[i]->add_gradients_from(*diger.tam_baglantili_katmanlar_[i]);
    }
    rakam_ornek_sayisi_ += diger.rakam_ornek_sayisi_;
    harf_ornek_sayisi_ += diger.harf_ornek_sayisi_;
}

int CNN::predicted_class_for_target(int hedef_sinif) const {
    if (hedef_sinif < 0 || hedef_sinif >= mimari_.output_classes) {
        throw std::out_of_range("Hedef sinif model araligi disinda");
    }
    const int begin = mimari_.separate_output_heads && hedef_sinif >= 10 ? 10 : 0;
    const int end = mimari_.separate_output_heads
        ? (hedef_sinif >= 10 ? 36 : 10) : mimari_.output_classes;
    int tahmin = begin;
    for (int c = begin + 1; c < end; c++) {
        if (olasiliklar_[c] > olasiliklar_[tahmin]) {
            tahmin = c;
        }
    }
    return tahmin;
}

Prediction* CNN::predict(const float* girdi) {
    const float* sonuc = forward(girdi);
    Prediction* tahmin = new Prediction(mimari_.output_classes);
    std::memcpy(tahmin->probabilities, sonuc,
                sizeof(float) * mimari_.output_classes);
    tahmin->class_index = 0;
    tahmin->probability = sonuc[0];
    for (int i = 1; i < mimari_.output_classes; i++) {
        if (sonuc[i] > tahmin->probability) {
            tahmin->class_index = i;
            tahmin->probability = sonuc[i];
        }
    }
    return tahmin;
}

ConvolutionLayer* CNN::convolution(int index) {
    if (index < 0 || index >= 3) {
        throw std::out_of_range("Convolution indeksi gecersiz");
    }
    return evrisim_katmanlari_[index];
}

const float* CNN::feature_maps(int index) const {
    if (index < 0 || index >= 3) {
        throw std::out_of_range("Feature map indeksi gecersiz");
    }
    return relu_katmanlari_[index]->output();
}

TensorShape CNN::feature_map_shape(int index) const {
    if (index < 0 || index >= 3) {
        throw std::out_of_range("Feature map indeksi gecersiz");
    }
    return evrisim_boyutlari_[index];
}

FullyConnectedLayer* CNN::fully_connected(int index) {
    if (index < 0 || index >= tam_baglantili_katman_sayisi_) {
        throw std::out_of_range("FC indeksi gecersiz");
    }
    return tam_baglantili_katmanlar_[index];
}

void CNN::save(const std::string& dosya_yolu, const std::string* sinif_adlari,
               int sinif_adi_sayisi, const std::string& on_isleme) const {
    if (!sinif_adlari || sinif_adi_sayisi != mimari_.output_classes) {
        throw std::invalid_argument("Sinif adlari model cikis sayisiyla ayni olmali");
    }
    std::ofstream dosya_akisi(dosya_yolu, std::ios::binary);
    if (!dosya_akisi) {
        throw std::runtime_error("Model dosyasi olusturulamadi: " + dosya_yolu);
    }
    dosya_akisi.write(kModelMagicV2, sizeof(kModelMagicV2));
    const int degerler[] = {
        mimari_.input_channels, mimari_.input_height, mimari_.input_width,
        mimari_.conv1_filters, mimari_.conv2_filters, mimari_.conv3_filters,
        mimari_.kernel_size, mimari_.conv_stride, mimari_.conv_padding,
        mimari_.pool_size, mimari_.pool_stride,
        mimari_.fully_connected_layer_count, mimari_.fc1_neurons,
        mimari_.fc2_neurons, mimari_.output_classes,
        mimari_.separate_output_heads ? 1 : 0
    };
    for (int i = 0; i < 16; i++) {
        write_int(dosya_akisi, degerler[i]);
    }
    write_string(dosya_akisi, on_isleme);
    write_int(dosya_akisi, sinif_adi_sayisi);
    for (int i = 0; i < sinif_adi_sayisi; i++) {
        write_string(dosya_akisi, sinif_adlari[i]);
    }
    for (int i = 0; i < 3; i++) {
        evrisim_katmanlari_[i]->write(dosya_akisi);
    }
    for (int i = 0; i < tam_baglantili_katman_sayisi_; i++) {
        tam_baglantili_katmanlar_[i]->write(dosya_akisi);
    }
    if (!dosya_akisi) {
        throw std::runtime_error("Model dosyasi yazilirken hata olustu");
    }
}

CNN* CNN::load(const std::string& dosya_yolu, std::string*& sinif_adlari,
               int& sinif_adi_sayisi, std::string& on_isleme) {
    sinif_adlari = nullptr;
    sinif_adi_sayisi = 0;
    std::ifstream dosya_akisi(dosya_yolu, std::ios::binary);
    if (!dosya_akisi) {
        throw std::runtime_error("Model dosyasi acilamadi: " + dosya_yolu);
    }
    char magic[sizeof(kModelMagicV1)]{};
    dosya_akisi.read(magic, sizeof(magic));
    const bool surum1 = std::memcmp(magic, kModelMagicV1, sizeof(magic)) == 0;
    const bool surum2 = std::memcmp(magic, kModelMagicV2, sizeof(magic)) == 0;
    if (!surum1 && !surum2) {
        throw std::runtime_error("Taninmayan model dosyasi");
    }
    Architecture architecture;
    int* alanlar[] = {
        &architecture.input_channels, &architecture.input_height, &architecture.input_width,
        &architecture.conv1_filters, &architecture.conv2_filters, &architecture.conv3_filters,
        &architecture.kernel_size, &architecture.conv_stride, &architecture.conv_padding,
        &architecture.pool_size, &architecture.pool_stride,
        &architecture.fully_connected_layer_count, &architecture.fc1_neurons,
        &architecture.fc2_neurons, &architecture.output_classes
    };
    for (int i = 0; i < 15; i++) {
        *alanlar[i] = read_int(dosya_akisi);
    }
    architecture.separate_output_heads = surum2 ? read_int(dosya_akisi) != 0 : false;
    on_isleme = read_string(dosya_akisi);
    sinif_adi_sayisi = read_int(dosya_akisi);
    if (sinif_adi_sayisi != architecture.output_classes) {
        throw std::runtime_error("Model sinif eslemesi bozuk");
    }
    sinif_adlari = new std::string[sinif_adi_sayisi];
    try {
        for (int i = 0; i < sinif_adi_sayisi; i++) {
            sinif_adlari[i] = read_string(dosya_akisi);
        }
        CNN* ag = new CNN(architecture, 1U);
        try {
            for (int i = 0; i < 3; i++) {
                ag->evrisim_katmanlari_[i]->read(dosya_akisi);
            }
            for (int i = 0; i < ag->tam_baglantili_katman_sayisi_; i++) {
                ag->tam_baglantili_katmanlar_[i]->read(dosya_akisi);
            }
        } catch (...) {
            delete ag;
            throw;
        }
        return ag;
    } catch (...) {
        delete[] sinif_adlari;
        sinif_adlari = nullptr;
        sinif_adi_sayisi = 0;
        throw;
    }
}

}  // namespace handwriting
