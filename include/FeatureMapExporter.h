#pragma once

#include "CNN.h"

#include <string>

namespace handwriting {

using std::string;

class FeatureMapExporter {
public:
    // forward() cagrildiktan sonra uc convolution/ReLU aktivasyonunu BMP izgara olarak yazar.
    // Her feature map'i kendi min-max araligina gore 0-255'e normalize eder
    // (yalnizca gosterim; kaynak float verisi degismez). Cikti new[] ile
    // ayrilir, cagiran delete[] etmelidir. Duz (sabit) harita 0 olur.
    static unsigned char* normalize_to_gray(const float* maps, const TensorShape& shape);

    static void export_all(const CNN& model, const string& output_directory,
                           const string& prefix);
};

}  // namespace handwriting
