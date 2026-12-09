#pragma once

#include "Trainer.h"

#include <atomic>
#include <string>

namespace handwriting {

class CudaTrainer {
public:
    static bool is_available(std::string& aygit_adi, std::string& neden);

    static EpochReport* train(CNN& ag, Dataset& training,
                              const Dataset* validation,
                              const TrainingOptions& secenekler,
                              int& rapor_sayisi,
                              EpochCallback epoch_callback = nullptr,
                              void* epoch_context = nullptr,
                              TrainingProgressCallback ilerleme_geri_cagrisi = nullptr,
                              void* ilerleme_baglami = nullptr,
                              const std::atomic<bool>* iptal_istegi = nullptr);
};

}  // namespace handwriting
