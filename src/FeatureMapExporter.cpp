#include "FeatureMapExporter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace handwriting {
namespace {

void write_u16(std::ostream& dosya_akisi, std::uint16_t deger) {
    dosya_akisi.write(reinterpret_cast<const char*>(&deger), sizeof(deger));
}

void write_u32(std::ostream& dosya_akisi, std::uint32_t deger) {
    dosya_akisi.write(reinterpret_cast<const char*>(&deger), sizeof(deger));
}

void write_grid_bmp(const std::string& path, const float* haritalar,
                    const TensorShape& boyut) {
    if (!haritalar || boyut.channels <= 0 || boyut.height <= 0 || boyut.width <= 0) {
        throw std::invalid_argument("Feature map verisi gecersiz");
    }
    const int sutunlar = std::ceil(std::sqrt(boyut.channels));
    const int rows = (boyut.channels + sutunlar - 1) / sutunlar;
    constexpr int bosluk = 2;
    const int width = sutunlar * boyut.width + (sutunlar + 1) * bosluk;
    const int height = rows * boyut.height + (rows + 1) * bosluk;
    const int satir_adimi = (width * 3 + 3) & ~3;
    const std::uint32_t piksel_bayt_sayisi = satir_adimi * height;

    std::ofstream dosya_akisi(path, std::ios::binary);
    if (!dosya_akisi) {
        throw std::runtime_error("Feature map BMP olusturulamadi: " + path);
    }
    dosya_akisi.put('B'); dosya_akisi.put('M');
    write_u32(dosya_akisi, 54U + piksel_bayt_sayisi);
    write_u16(dosya_akisi, 0); write_u16(dosya_akisi, 0); write_u32(dosya_akisi, 54);
    write_u32(dosya_akisi, 40); write_u32(dosya_akisi, static_cast<std::uint32_t>(width));
    write_u32(dosya_akisi, static_cast<std::uint32_t>(height));
    write_u16(dosya_akisi, 1); write_u16(dosya_akisi, 24); write_u32(dosya_akisi, 0);
    write_u32(dosya_akisi, piksel_bayt_sayisi); write_u32(dosya_akisi, 2835); write_u32(dosya_akisi, 2835);
    write_u32(dosya_akisi, 0); write_u32(dosya_akisi, 0);

    unsigned char* row = new unsigned char[satir_adimi]();
    for (int bitmap_satiri = 0; bitmap_satiri < height; bitmap_satiri++) {
        std::fill(row, row + satir_adimi, static_cast<unsigned char>(24));
        const int y = height - 1 - bitmap_satiri;
        for (int x = 0; x < width; x++) {
            const int karo_sutunu = (x - bosluk) / (boyut.width + bosluk);
            const int karo_satiri = (y - bosluk) / (boyut.height + bosluk);
            const int yerel_x = (x - bosluk) % (boyut.width + bosluk);
            const int yerel_y = (y - bosluk) % (boyut.height + bosluk);
            if (x < bosluk || y < bosluk || karo_sutunu < 0 || karo_satiri < 0 ||
                yerel_x < 0 || yerel_y < 0 || yerel_x >= boyut.width ||
                yerel_y >= boyut.height) continue;
            const int kanal = karo_satiri * sutunlar + karo_sutunu;
            if (kanal >= boyut.channels) {
                continue;
            }
            const float* map = haritalar + static_cast<std::size_t>(kanal) *
                                      boyut.height * boyut.width;
            float en_buyuk = 0.0F;
            for (int p = 0; p < boyut.height * boyut.width; p++) {
                en_buyuk = std::max(en_buyuk, map[p]);
            }
            const float normalize_deger = en_buyuk > 1.0e-12F
                ? std::clamp(map[yerel_y * boyut.width + yerel_x] / en_buyuk, 0.0F, 1.0F)
                : 0.0F;
            const unsigned char deger = normalize_deger * 255.0F + 0.5F;
            row[x * 3] = deger;
            row[x * 3 + 1] = deger;
            row[x * 3 + 2] = deger;
        }
        dosya_akisi.write(reinterpret_cast<const char*>(row), satir_adimi);
    }
    delete[] row;
}

}  // namespace

void FeatureMapExporter::export_all(const CNN& ag,
                                    const std::string& cikti_klasoru,
                                    const std::string& onek) {
    std::filesystem::create_directories(cikti_klasoru);
    for (int katman = 0; katman < 3; katman++) {
        const std::filesystem::path path = std::filesystem::path(cikti_klasoru) /
            (onek + "_conv" + std::to_string(katman + 1) + ".bmp");
        write_grid_bmp(path.string(), ag.feature_maps(katman),
                       ag.feature_map_shape(katman));
    }
}

}  // namespace handwriting
