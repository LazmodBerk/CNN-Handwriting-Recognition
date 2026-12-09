#pragma once

#include "CNN.h"

#include <string>

namespace handwriting {

using std::string;

class FeatureMapExporter {
public:
    // forward() cagrildiktan sonra uc convolution/ReLU aktivasyonunu BMP izgara olarak yazar.
    static void export_all(const CNN& model, const string& output_directory,
                           const string& prefix);
};

}  // namespace handwriting
