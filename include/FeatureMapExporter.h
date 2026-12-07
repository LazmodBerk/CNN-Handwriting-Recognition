#pragma once

#include "CNN.h"

#include <string>

namespace handwriting {

class FeatureMapExporter {
public:
    // forward() cagrildiktan sonra uc convolution/ReLU aktivasyonunu BMP izgara olarak yazar.
    static void export_all(const CNN& model, const std::string& output_directory,
                           const std::string& prefix);
};

}  // namespace handwriting
