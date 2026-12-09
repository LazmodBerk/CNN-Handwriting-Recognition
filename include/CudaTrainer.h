#pragma once

#include "Trainer.h"

#include <atomic>
#include <string>

namespace handwriting {

class CudaTrainer {
public:
    static bool is_available(std::string& device_name, std::string& reason);

    static EpochReport* train(CNN& model, Dataset& training,
                              const Dataset* validation,
                              const TrainingOptions& options,
                              int& report_count,
                              EpochCallback epoch_callback = nullptr,
                              void* epoch_context = nullptr,
                              TrainingProgressCallback progress_callback = nullptr,
                              void* progress_context = nullptr,
                              const std::atomic<bool>* cancel_requested = nullptr);
};

}  // namespace handwriting
