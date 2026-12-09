#pragma once

#include "Trainer.h"

#include <atomic>
#include <string>

namespace handwriting {

using std::atomic;
using std::string;

class CudaTrainer {
public:
    static bool is_available(string& device_name, string& reason);

    static EpochReport* train(CNN& model, Dataset& training,
                              const Dataset* validation,
                              const TrainingOptions& options,
                              int& report_count,
                              EpochCallback epoch_callback = nullptr,
                              void* epoch_context = nullptr,
                              TrainingProgressCallback progress_callback = nullptr,
                              void* progress_context = nullptr,
                              const atomic<bool>* cancel_requested = nullptr);
};

}  // namespace handwriting
