#include "FeatureMapExporter.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace handwriting {

using namespace std;
namespace {

void write_u16(ostream& stream, uint16_t value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_u32(ostream& stream, uint32_t value) {
    stream.write(reinterpret_cast<const char*>(&value), sizeof(value));
}

void write_grid_bmp(const string& path, const float* maps,
                    const TensorShape& shape) {
    if (!maps || shape.channels <= 0 || shape.height <= 0 || shape.width <= 0) {
        throw invalid_argument("Feature map verisi gecersiz");
    }
    const int columns = ceil(sqrt(shape.channels));
    const int rows = (shape.channels + columns - 1) / columns;
    constexpr int gap = 2;
    const int width = columns * shape.width + (columns + 1) * gap;
    const int height = rows * shape.height + (rows + 1) * gap;
    const int stride = (width * 3 + 3) & ~3;
    const uint32_t pixel_bytes = stride * height;

    ofstream stream(path, ios::binary);
    if (!stream) {
        throw runtime_error("Feature map BMP olusturulamadi: " + path);
    }
    stream.put('B'); stream.put('M');
    write_u32(stream, 54U + pixel_bytes);
    write_u16(stream, 0); write_u16(stream, 0); write_u32(stream, 54);
    write_u32(stream, 40); write_u32(stream, static_cast<uint32_t>(width));
    write_u32(stream, static_cast<uint32_t>(height));
    write_u16(stream, 1); write_u16(stream, 24); write_u32(stream, 0);
    write_u32(stream, pixel_bytes); write_u32(stream, 2835); write_u32(stream, 2835);
    write_u32(stream, 0); write_u32(stream, 0);

    unsigned char* row = new unsigned char[stride]();
    for (int bitmap_y = 0; bitmap_y < height; bitmap_y++) {
        fill(row, row + stride, static_cast<unsigned char>(24));
        const int y = height - 1 - bitmap_y;
        for (int x = 0; x < width; x++) {
            const int tile_col = (x - gap) / (shape.width + gap);
            const int tile_row = (y - gap) / (shape.height + gap);
            const int local_x = (x - gap) % (shape.width + gap);
            const int local_y = (y - gap) % (shape.height + gap);
            if (x < gap || y < gap || tile_col < 0 || tile_row < 0 ||
                local_x < 0 || local_y < 0 || local_x >= shape.width ||
                local_y >= shape.height) continue;
            const int channel = tile_row * columns + tile_col;
            if (channel >= shape.channels) {
                continue;
            }
            const float* map = maps + static_cast<size_t>(channel) *
                                      shape.height * shape.width;
            float maximum = 0.0F;
            for (int p = 0; p < shape.height * shape.width; p++) {
                maximum = max(maximum, map[p]);
            }
            const float normalized = maximum > 1.0e-12F
                ? clamp(map[local_y * shape.width + local_x] / maximum, 0.0F, 1.0F)
                : 0.0F;
            const unsigned char value = normalized * 255.0F + 0.5F;
            row[x * 3] = value;
            row[x * 3 + 1] = value;
            row[x * 3 + 2] = value;
        }
        stream.write(reinterpret_cast<const char*>(row), stride);
    }
    delete[] row;
}

}  // namespace

unsigned char* FeatureMapExporter::normalize_to_gray(const float* maps,
                                                     const TensorShape& shape) {
    if (!maps || shape.channels <= 0 || shape.height <= 0 || shape.width <= 0) {
        throw invalid_argument("Feature map verisi gecersiz");
    }
    const int plane = shape.height * shape.width;
    unsigned char* gray = new unsigned char[shape.elements()];
    for (int c = 0; c < shape.channels; c++) {
        const float* map = maps + static_cast<size_t>(c) * plane;
        unsigned char* out = gray + static_cast<size_t>(c) * plane;
        float lo = map[0], hi = map[0];
        for (int p = 1; p < plane; p++) {
            lo = min(lo, map[p]);
            hi = max(hi, map[p]);
        }
        const float range = hi - lo;
        for (int p = 0; p < plane; p++) {
            out[p] = range > 1.0e-12F
                ? static_cast<unsigned char>(clamp((map[p] - lo) / range, 0.0F, 1.0F) * 255.0F + 0.5F)
                : 0;
        }
    }
    return gray;
}

void FeatureMapExporter::export_all(const CNN& model,
                                    const string& output_directory,
                                    const string& prefix) {
    filesystem::create_directories(output_directory);
    for (int layer = 0; layer < 3; layer++) {
        const filesystem::path path = filesystem::path(output_directory) /
            (prefix + "_conv" + to_string(layer + 1) + ".bmp");
        write_grid_bmp(path.string(), model.feature_maps(layer),
                       model.feature_map_shape(layer));
    }
}

}  // namespace handwriting
