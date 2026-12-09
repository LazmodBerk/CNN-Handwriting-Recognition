#include "Preprocessing.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace handwriting {

float* preprocess_canvas(const std::uint8_t* pikseller, int genislik, int yukseklik,
                         int cikti_boyutu, int icerik_boyutu) {
    if (!pikseller || genislik <= 0 || yukseklik <= 0 || cikti_boyutu <= 0 ||
        icerik_boyutu <= 0 || icerik_boyutu > cikti_boyutu) {
        throw std::invalid_argument("Canvas on isleme boyutlari gecersiz");
    }
    int sol = genislik;
    int sag = -1;
    int ust = yukseklik;
    int alt = -1;
    for (int y = 0; y < yukseklik; y++) {
        for (int x = 0; x < genislik; x++) {
            if (pikseller[y * genislik + x] > 8U) {
                sol = std::min(sol, x);
                sag = std::max(sag, x);
                ust = std::min(ust, y);
                alt = std::max(alt, y);
            }
        }
    }
    float* cikti = new float[static_cast<std::size_t>(cikti_boyutu) * cikti_boyutu]();
    if (sag < sol || alt < ust) {
        return cikti;
    }

    const int kirpilan_genislik = sag - sol + 1;
    const int kirpilan_yukseklik = alt - ust + 1;
    const float olcek = static_cast<float>(icerik_boyutu) /
                        static_cast<float>(std::max(kirpilan_genislik, kirpilan_yukseklik));
    const int yeni_genislik = std::max(1, static_cast<int>(std::round(kirpilan_genislik * olcek)));
    const int yeni_yukseklik = std::max(1, static_cast<int>(std::round(kirpilan_yukseklik * olcek)));
    float* boyutlandirilmis = new float[static_cast<std::size_t>(yeni_genislik) * yeni_yukseklik];

    for (int y = 0; y < yeni_yukseklik; y++) {
        const float kaynak_y = (static_cast<float>(y) + 0.5F) / olcek - 0.5F;
        int y0 = static_cast<int>(std::floor(kaynak_y));
        int y1 = y0 + 1;
        const float fy = kaynak_y - y0;
        y0 = std::clamp(y0, 0, kirpilan_yukseklik - 1);
        y1 = std::clamp(y1, 0, kirpilan_yukseklik - 1);
        for (int x = 0; x < yeni_genislik; x++) {
            const float kaynak_x = (static_cast<float>(x) + 0.5F) / olcek - 0.5F;
            int x0 = static_cast<int>(std::floor(kaynak_x));
            int x1 = x0 + 1;
            const float fx = kaynak_x - x0;
            x0 = std::clamp(x0, 0, kirpilan_genislik - 1);
            x1 = std::clamp(x1, 0, kirpilan_genislik - 1);
            const float p00 = pikseller[(ust + y0) * genislik + sol + x0] / 255.0F;
            const float p01 = pikseller[(ust + y0) * genislik + sol + x1] / 255.0F;
            const float p10 = pikseller[(ust + y1) * genislik + sol + x0] / 255.0F;
            const float p11 = pikseller[(ust + y1) * genislik + sol + x1] / 255.0F;
            boyutlandirilmis[y * yeni_genislik + x] =
                (1.0F - fy) * ((1.0F - fx) * p00 + fx * p01) +
                fy * ((1.0F - fx) * p10 + fx * p11);
        }
    }

    const int baslangic_x = (cikti_boyutu - yeni_genislik) / 2;
    const int baslangic_y = (cikti_boyutu - yeni_yukseklik) / 2;
    for (int y = 0; y < yeni_yukseklik; y++) {
        std::memcpy(cikti + (baslangic_y + y) * cikti_boyutu + baslangic_x,
                    boyutlandirilmis + y * yeni_genislik, sizeof(float) * yeni_genislik);
    }
    delete[] boyutlandirilmis;

    float kutle = 0.0F;
    float agirlikli_x = 0.0F;
    float agirlikli_y = 0.0F;
    for (int y = 0; y < cikti_boyutu; y++) {
        for (int x = 0; x < cikti_boyutu; x++) {
            const float deger = cikti[y * cikti_boyutu + x];
            kutle += deger;
            agirlikli_x += deger * x;
            agirlikli_y += deger * y;
        }
    }
    if (kutle > 1.0e-6F) {
        const int kaydirma_x = std::round((cikti_boyutu - 1) * 0.5F - agirlikli_x / kutle);
        const int kaydirma_y = std::round((cikti_boyutu - 1) * 0.5F - agirlikli_y / kutle);
        float* merkezlenmis = new float[static_cast<std::size_t>(cikti_boyutu) * cikti_boyutu]();
        for (int y = 0; y < cikti_boyutu; y++) {
            for (int x = 0; x < cikti_boyutu; x++) {
                const int hedef_x = x + kaydirma_x;
                const int hedef_y = y + kaydirma_y;
                if (hedef_x >= 0 && hedef_x < cikti_boyutu &&
                    hedef_y >= 0 && hedef_y < cikti_boyutu) {
                    merkezlenmis[hedef_y * cikti_boyutu + hedef_x] = cikti[y * cikti_boyutu + x];
                }
            }
        }
        delete[] cikti;
        cikti = merkezlenmis;
    }
    return cikti;
}

}  // namespace handwriting
