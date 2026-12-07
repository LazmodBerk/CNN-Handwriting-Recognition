#pragma once

#include "CNN.h"
#include "DatasetLoader.h"

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace handwriting {

struct TrainingOptions {
    int epochs;
    int batch_size;
    int cpu_threads;
    float learning_rate;
    std::uint32_t shuffle_seed;
    TrainingOptions();
};

struct Metrics {
    float loss;
    float accuracy;
    int class_count;
    std::uint64_t* confusion_matrix;

    explicit Metrics(int classes = 0);
    ~Metrics();
    Metrics(const Metrics&) = delete;
    Metrics& operator=(const Metrics&) = delete;
};

struct EpochReport {
    int epoch;
    float training_loss;
    float training_accuracy;
    float validation_loss;
    float validation_accuracy;
};

struct TrainingProgress {
    int epoch;
    int total_epochs;
    std::size_t processed_samples;
    std::size_t total_samples;
    float running_loss;
    float running_accuracy;
};

typedef void (*EpochCallback)(const EpochReport& report, void* context);
typedef void (*TrainingProgressCallback)(const TrainingProgress& progress, void* context);

class Trainer {
public:
    static EpochReport* train(CNN& model, Dataset& training,
                              const Dataset* validation,
                              const TrainingOptions& options,
                              int& report_count,
                              EpochCallback callback = nullptr,
                              void* callback_context = nullptr,
                              TrainingProgressCallback progress_callback = nullptr,
                              void* progress_context = nullptr,
                              const std::atomic<bool>* cancel_requested = nullptr);
    static Metrics* evaluate(CNN& model, const Dataset& dataset);
};

}  // namespace handwriting
