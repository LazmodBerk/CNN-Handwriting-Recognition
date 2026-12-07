#include "CudaTrainer.h"

#include <stdexcept>

namespace handwriting {

bool CudaTrainer::is_available(std::string& device_name, std::string& reason) {
    device_name.clear();
    reason = "Proje CUDA destegi olmadan derlenmis. NVIDIA CUDA Toolkit'i kurup "
             "CMake build klasorunu yeniden olusturun.";
    return false;
}

EpochReport* CudaTrainer::train(CNN&, Dataset&, const Dataset*,
                                const TrainingOptions&, int&,
                                EpochCallback, void*,
                                TrainingProgressCallback, void*,
                                const std::atomic<bool>*) {
    throw std::runtime_error(
        "CUDA backend bu derlemede yok. NVIDIA CUDA Toolkit kurulup proje yeniden derlenmeli.");
}

}  // namespace handwriting
