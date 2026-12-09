#pragma once

#include "CNN.h"

#include <string>

namespace handwriting {

class FeatureMapExporter {
public:
    // forward() cagrildiktan sonra uc convolution/ReLU aktivasyonunu BMP izgara olarak yazar.
    static void export_all(const CNN& ag, const std::string& cikti_klasoru,
                           const std::string& onek);
};

}  // namespace handwriting
