#include "Trainer.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace handwriting {

namespace {

int automatic_thread_count() {
    const unsigned int detected = std::thread::hardware_concurrency();
    return detected == 0U ? 1 : static_cast<int>(detected);
}

class ParallelModelPool {
public:
    ParallelModelPool(const Architecture& architecture, int thread_count)
        : stopping_(false), generation_(0), remaining_(0) {
        if (thread_count <= 0) throw std::invalid_argument("CPU thread sayisi gecersiz");
        models_.reserve(static_cast<std::size_t>(thread_count));
        for (int i = 0; i < thread_count; ++i) {
            models_.push_back(std::make_unique<CNN>(architecture,
                0xC001U + static_cast<std::uint32_t>(i)));
        }
        threads_.reserve(static_cast<std::size_t>(thread_count));
        for (int i = 0; i < thread_count; ++i) {
            threads_.emplace_back(&ParallelModelPool::worker_loop, this, i);
        }
    }

    ~ParallelModelPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_ready_.notify_all();
        for (std::thread& thread : threads_) {
            if (thread.joinable()) thread.join();
        }
    }

    ParallelModelPool(const ParallelModelPool&) = delete;
    ParallelModelPool& operator=(const ParallelModelPool&) = delete;

    int size() const { return static_cast<int>(models_.size()); }
    CNN& model(int index) { return *models_[static_cast<std::size_t>(index)]; }

    void run(const std::function<void(int)>& task) {
        std::unique_lock<std::mutex> lock(mutex_);
        task_ = task;
        exception_ = nullptr;
        remaining_ = models_.size();
        ++generation_;
        work_ready_.notify_all();
        work_done_.wait(lock, [this] { return remaining_ == 0; });
        task_ = nullptr;
        std::exception_ptr failure = exception_;
        lock.unlock();
        if (failure) std::rethrow_exception(failure);
    }

private:
    std::vector<std::unique_ptr<CNN>> models_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_done_;
    bool stopping_;
    std::size_t generation_;
    std::size_t remaining_;
    std::function<void(int)> task_;
    std::exception_ptr exception_;

    void worker_loop(int index) {
        std::size_t observed_generation = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            work_ready_.wait(lock, [this, observed_generation] {
                return stopping_ || generation_ != observed_generation;
            });
            if (stopping_) return;
            observed_generation = generation_;
            const std::function<void(int)> task = task_;
            lock.unlock();
            try {
                task(index);
            } catch (...) {
                std::lock_guard<std::mutex> failure_lock(mutex_);
                if (!exception_) exception_ = std::current_exception();
            }
            lock.lock();
            if (--remaining_ == 0) work_done_.notify_one();
        }
    }
};

struct WorkerStats {
    double loss = 0.0;
    std::size_t correct = 0;
    std::size_t samples = 0;
    std::vector<std::uint64_t> confusion;
};

Metrics* evaluate_parallel(CNN& model, const Dataset& dataset,
                           ParallelModelPool& pool) {
    const int classes = model.architecture().output_classes;
    std::vector<WorkerStats> stats(static_cast<std::size_t>(pool.size()));
    for (WorkerStats& item : stats) {
        item.confusion.assign(static_cast<std::size_t>(classes) * classes, 0U);
    }
    pool.run([&](int worker_index) {
        CNN& worker = pool.model(worker_index);
        worker.copy_parameters_from(model);
        WorkerStats& local = stats[static_cast<std::size_t>(worker_index)];
        for (std::size_t sample = static_cast<std::size_t>(worker_index);
             sample < dataset.size(); sample += static_cast<std::size_t>(pool.size())) {
            const float* probabilities = worker.forward(dataset.image(sample));
            const int truth = dataset.label(sample);
            const int prediction = worker.predicted_class_for_target(truth);
            local.loss += -std::log(std::max(probabilities[truth], 1.0e-12F));
            if (prediction == truth) ++local.correct;
            ++local.samples;
            ++local.confusion[static_cast<std::size_t>(truth) * classes + prediction];
        }
    });

    Metrics* metrics = new Metrics(classes);
    double total_loss = 0.0;
    std::size_t correct = 0;
    for (const WorkerStats& local : stats) {
        total_loss += local.loss;
        correct += local.correct;
        for (std::size_t i = 0; i < local.confusion.size(); ++i) {
            metrics->confusion_matrix[i] += local.confusion[i];
        }
    }
    metrics->loss = static_cast<float>(total_loss / static_cast<double>(dataset.size()));
    metrics->accuracy = 100.0F * static_cast<float>(correct) /
                        static_cast<float>(dataset.size());
    return metrics;
}

}  // namespace

TrainingOptions::TrainingOptions()
    : epochs(10), batch_size(16), cpu_threads(0), learning_rate(0.01F),
      shuffle_seed(2026U) {}

Metrics::Metrics(int classes)
    : loss(0.0F), accuracy(0.0F), class_count(classes),
      confusion_matrix(classes > 0 ? new std::uint64_t[static_cast<std::size_t>(classes) * classes]() : nullptr) {}

Metrics::~Metrics() { delete[] confusion_matrix; }

Metrics* Trainer::evaluate(CNN& model, const Dataset& dataset) {
    if (dataset.empty()) throw std::invalid_argument("Degerlendirme dataset'i bos");
    const int threads = std::max(1, std::min(automatic_thread_count(),
        static_cast<int>(dataset.size())));
    ParallelModelPool pool(model.architecture(), threads);
    return evaluate_parallel(model, dataset, pool);
}

EpochReport* Trainer::train(CNN& model, Dataset& training,
                            const Dataset* validation,
                            const TrainingOptions& options,
                            int& report_count,
                            EpochCallback callback,
                            void* callback_context,
                            TrainingProgressCallback progress_callback,
                            void* progress_context,
                            const std::atomic<bool>* cancel_requested) {
    if (training.empty()) throw std::invalid_argument("Egitim dataset'i bos");
    if (options.epochs <= 0 || options.batch_size <= 0 || options.cpu_threads < 0 ||
        options.learning_rate <= 0.0F) {
        throw std::invalid_argument("Egitim parametreleri gecersiz");
    }
    const int requested_threads = options.cpu_threads == 0
        ? automatic_thread_count() : options.cpu_threads;
    const int thread_count = std::max(1, std::min({requested_threads,
        options.batch_size, static_cast<int>(training.size())}));
    ParallelModelPool pool(model.architecture(), thread_count);
    std::vector<WorkerStats> batch_stats(static_cast<std::size_t>(thread_count));
    report_count = options.epochs;
    EpochReport* reports = new EpochReport[report_count];
    try {
        for (int epoch = 0; epoch < options.epochs; ++epoch) {
            if (cancel_requested && cancel_requested->load()) {
                throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
            }
            training.shuffle(options.shuffle_seed + static_cast<std::uint32_t>(epoch));
            double total_loss = 0.0;
            std::size_t correct = 0;
            for (std::size_t batch_begin = 0; batch_begin < training.size();
                 batch_begin += static_cast<std::size_t>(options.batch_size)) {
                if (cancel_requested && cancel_requested->load()) {
                    throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
                }
                const std::size_t batch_end = std::min(training.size(),
                    batch_begin + static_cast<std::size_t>(options.batch_size));
                for (WorkerStats& item : batch_stats) item = WorkerStats{};
                pool.run([&](int worker_index) {
                    CNN& worker = pool.model(worker_index);
                    worker.copy_parameters_from(model);
                    worker.zero_grad();
                    WorkerStats& local = batch_stats[static_cast<std::size_t>(worker_index)];
                    for (std::size_t sample = batch_begin + static_cast<std::size_t>(worker_index);
                         sample < batch_end; sample += static_cast<std::size_t>(thread_count)) {
                        if (cancel_requested && cancel_requested->load()) return;
                        worker.forward(training.image(sample));
                        const int truth = training.label(sample);
                        const int prediction = worker.predicted_class_for_target(truth);
                        if (prediction == truth) ++local.correct;
                        local.loss += worker.backward(truth);
                        ++local.samples;
                    }
                });
                if (cancel_requested && cancel_requested->load()) {
                    throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
                }
                model.zero_grad();
                int batch_samples = 0;
                for (int worker_index = 0; worker_index < thread_count; ++worker_index) {
                    const WorkerStats& local =
                        batch_stats[static_cast<std::size_t>(worker_index)];
                    if (local.samples == 0) continue;
                    model.add_gradients_from(pool.model(worker_index));
                    total_loss += local.loss;
                    correct += local.correct;
                    batch_samples += static_cast<int>(local.samples);
                }
                model.step(options.learning_rate, batch_samples);
                if (progress_callback) {
                    TrainingProgress progress{};
                    progress.epoch = epoch + 1;
                    progress.total_epochs = options.epochs;
                    progress.processed_samples = batch_end;
                    progress.total_samples = training.size();
                    progress.running_loss = static_cast<float>(
                        total_loss / static_cast<double>(batch_end));
                    progress.running_accuracy = 100.0F * static_cast<float>(correct) /
                                                static_cast<float>(batch_end);
                    progress_callback(progress, progress_context);
                }
            }

            EpochReport& report = reports[epoch];
            report.epoch = epoch + 1;
            report.training_loss = static_cast<float>(
                total_loss / static_cast<double>(training.size()));
            report.training_accuracy = 100.0F * static_cast<float>(correct) /
                                       static_cast<float>(training.size());
            report.validation_loss = 0.0F;
            report.validation_accuracy = 0.0F;
            if (validation && !validation->empty()) {
                Metrics* validation_metrics = evaluate_parallel(model, *validation, pool);
                report.validation_loss = validation_metrics->loss;
                report.validation_accuracy = validation_metrics->accuracy;
                delete validation_metrics;
            }
            if (callback) callback(report, callback_context);
        }
    } catch (...) {
        delete[] reports;
        throw;
    }
    return reports;
}

}  // namespace handwriting
