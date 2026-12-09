#include "CudaTrainer.h"

#include <stdexcept>

namespace handwriting {

using namespace std;

bool CudaTrainer::is_available(string& device_name, string& reason) {
    device_name.clear();
    reason = "Proje CUDA destegi olmadan derlenmis. NVIDIA CUDA Toolkit'i kurup "
             "CMake build klasorunu yeniden olusturun.";
    return false;
}

EpochReport* CudaTrainer::train(CNN&, Dataset&, const Dataset*,
                                const TrainingOptions&, int&,
                                EpochCallback, void*,
                                TrainingProgressCallback, void*,
                                const atomic<bool>*) {
    throw runtime_error(
        "CUDA backend bu derlemede yok. NVIDIA CUDA Toolkit kurulup proje yeniden derlenmeli.");
}

}  // namespace handwriting
