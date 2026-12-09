#include "Trainer.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace handwriting {

namespace {

int automatic_thread_count() {
    const unsigned int detected = std::thread::hardware_concurrency();
    return detected == 0U ? 1 : static_cast<int>(detected);
}

class ParallelModelPool {
public:
    ParallelModelPool(const Architecture& architecture, int thread_count)
        : models_(nullptr), threads_(nullptr),
          thread_count_(thread_count), stopping_(false),
          generation_(0), remaining_(0) {
        if (thread_count <= 0) {
            throw std::invalid_argument("CPU thread sayisi gecersiz");
        }
        try {
            models_ = new CNN*[thread_count_]();
            threads_ = new std::thread[thread_count_];
            for (int i = 0; i < thread_count_; i++) {
                models_[i] = new CNN(architecture,
                    0xC001U + static_cast<std::uint32_t>(i));
            }
            for (int i = 0; i < thread_count_; i++) {
                threads_[i] = std::thread(&ParallelModelPool::worker_loop, this, i);
            }
        } catch (...) {
            release_resources();
            throw;
        }
    }

    ~ParallelModelPool() {
        release_resources();
    }

    ParallelModelPool(const ParallelModelPool&) = delete;
    ParallelModelPool& operator=(const ParallelModelPool&) = delete;

    int size() const { return thread_count_; }
    CNN& model(int index) { return *models_[index]; }

    void run(const std::function<void(int)>& task) {
        std::unique_lock<std::mutex> lock(mutex_);
        task_ = task;
        exception_ = nullptr;
        remaining_ = thread_count_;
        ++generation_;
        work_ready_.notify_all();
        work_done_.wait(lock, [this] { return remaining_ == 0; });
        task_ = nullptr;
        std::exception_ptr failure = exception_;
        lock.unlock();
        if (failure) {
            std::rethrow_exception(failure);
        }
    }

private:
    CNN** models_;
    std::thread* threads_;
    int thread_count_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable work_done_;
    bool stopping_;
    std::size_t generation_;
    std::size_t remaining_;
    std::function<void(int)> task_;
    std::exception_ptr exception_;

    // Once thread'leri durdur, sonra CNN nesnelerini ve dizileri sil.
    void release_resources() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            generation_++;
        }
        work_ready_.notify_all();
        if (threads_ != nullptr) {
            for (int i = 0; i < thread_count_; i++) {
                if (threads_[i].joinable()) {
                    threads_[i].join();
                }
            }
        }
        if (models_ != nullptr) {
            for (int i = 0; i < thread_count_; i++) {
                delete models_[i];
            }
        }
        delete[] threads_;
        delete[] models_;
    }

    void worker_loop(int index) {
        std::size_t observed_generation = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            work_ready_.wait(lock, [this, observed_generation] {
                return stopping_ || generation_ != observed_generation;
            });
            if (stopping_) {
                return;
            }
            observed_generation = generation_;
            const std::function<void(int)> task = task_;
            lock.unlock();
            try {
                task(index);
            } catch (...) {
                std::lock_guard<std::mutex> failure_lock(mutex_);
                if (!exception_) {
                    exception_ = std::current_exception();
                }
            }
            lock.lock();
            if (--remaining_ == 0) {
                work_done_.notify_one();
            }
        }
    }
};

struct WorkerStats {
    double loss = 0.0;
    std::size_t correct = 0;
    std::size_t samples = 0;
    std::uint64_t* confusion = nullptr;

    ~WorkerStats() {
        delete[] confusion;
    }
};

Metrics* evaluate_parallel(CNN& model, const Dataset& dataset,
                           ParallelModelPool& pool) {
    const int classes = model.architecture().output_classes;
    const int thread_count = pool.size();
    const std::size_t cell_count = std::size_t(classes) * classes;
    WorkerStats* stats = new WorkerStats[thread_count];
    try {
        for (int i = 0; i < thread_count; i++) {
            stats[i].confusion = new std::uint64_t[cell_count]();
        }
        pool.run([&](int worker_index) {
            CNN& worker = pool.model(worker_index);
            worker.copy_parameters_from(model);
            WorkerStats& local = stats[worker_index];
            for (std::size_t sample = static_cast<std::size_t>(worker_index);
                 sample < dataset.size(); sample += static_cast<std::size_t>(pool.size())) {
                const float* probabilities = worker.forward(dataset.image(sample));
                const int truth = dataset.label(sample);
                const int prediction = worker.predicted_class_for_target(truth);
                local.loss += -std::log(std::max(probabilities[truth], 1.0e-12F));
                if (prediction == truth) {
                    ++local.correct;
                }
                ++local.samples;
                ++local.confusion[static_cast<std::size_t>(truth) * classes + prediction];
            }
        });

        Metrics* metrics = new Metrics(classes);
        double total_loss = 0.0;
        std::size_t correct = 0;
        for (std::size_t worker_index = 0; worker_index < thread_count; worker_index++) {
            const WorkerStats& local = stats[worker_index];
            total_loss += local.loss;
            correct += local.correct;
            for (std::size_t i = 0; i < cell_count; i++) {
                metrics->confusion_matrix[i] += local.confusion[i];
            }
        }
        metrics->loss = static_cast<float>(total_loss / (dataset.size()));
        metrics->accuracy = 100.0F * (correct) /
                            (dataset.size());
        delete[] stats;
        return metrics;
    } catch (...) {
        delete[] stats;
        throw;
    }
}

// Bir mini-batch egitilir: iscilere dagit, gradyanlari topla ve agirliklari guncelle.
void train_batch(CNN& model, Dataset& training, const TrainingOptions& options,
                 ParallelModelPool& pool, WorkerStats* batch_stats,
                 int thread_count, std::size_t batch_begin, std::size_t batch_end,
                 const std::atomic<bool>* cancel_requested,
                 double& total_loss, std::size_t& correct) {
    for (int i = 0; i < thread_count; i++) {
        batch_stats[i].loss = 0.0;
        batch_stats[i].correct = 0;
        batch_stats[i].samples = 0;
    }
    pool.run([&](int worker_index) {
        CNN& worker = pool.model(worker_index);
        worker.copy_parameters_from(model);
        worker.zero_grad();
        WorkerStats& local = batch_stats[worker_index];
        for (std::size_t sample = batch_begin + worker_index;
             sample < batch_end; sample += thread_count) {
            if (cancel_requested && cancel_requested->load()) {
                return;
            }
            worker.forward(training.image(sample));
            const int truth = training.label(sample);
            const int prediction = worker.predicted_class_for_target(truth);
            if (prediction == truth) {
                ++local.correct;
            }
            local.loss += worker.backward(truth);
            ++local.samples;
        }
    });
    if (cancel_requested && cancel_requested->load()) {
        throw std::runtime_error("Egitim kullanici tarafindan durduruldu");
    }
    model.zero_grad();
    int batch_samples = 0;
    for (int worker_index = 0; worker_index < thread_count; worker_index++) {
        const WorkerStats& local =
            batch_stats[worker_index];
        if (local.samples == 0) {
            continue;
        }
        model.add_gradients_from(pool.model(worker_index));
        total_loss += local.loss;
        correct += local.correct;
        batch_samples += static_cast<int>(local.samples);
    }
    model.step(options.learning_rate, batch_samples);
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
    if (dataset.empty()) {
        throw std::invalid_argument("Degerlendirme dataset'i bos");
    }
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
    if (training.empty()) {
        throw std::invalid_argument("Egitim dataset'i bos");
    }
    if (options.epochs <= 0 || options.batch_size <= 0 || options.cpu_threads < 0 ||
        options.learning_rate <= 0.0F) {
        throw std::invalid_argument("Egitim parametreleri gecersiz");
    }
    const int requested_threads = options.cpu_threads == 0
        ? automatic_thread_count() : options.cpu_threads;
    const int thread_count = std::max(1, std::min({requested_threads,
        options.batch_size, static_cast<int>(training.size())}));
    ParallelModelPool pool(model.architecture(), thread_count);
    WorkerStats* batch_stats = nullptr;
    report_count = options.epochs;
    EpochReport* reports = nullptr;
    try {
        batch_stats = new WorkerStats[thread_count];
        reports = new EpochReport[report_count];
        for (int epoch = 0; epoch < options.epochs; epoch++) {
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
                train_batch(model, training, options, pool, batch_stats,
                            thread_count, batch_begin, batch_end, cancel_requested,
                            total_loss, correct);
                if (progress_callback) {
                    TrainingProgress progress{};
                    progress.epoch = epoch + 1;
                    progress.total_epochs = options.epochs;
                    progress.processed_samples = batch_end;
                    progress.total_samples = training.size();
                    progress.running_loss = static_cast<float>(
                        total_loss / (batch_end));
                    progress.running_accuracy = 100.0F * (correct) /
                                                (batch_end);
                    progress_callback(progress, progress_context);
                }
            }

            EpochReport& report = reports[epoch];
            report.epoch = epoch + 1;
            report.training_loss = static_cast<float>(
                total_loss / (training.size()));
            report.training_accuracy = 100.0F * (correct) /
                                       (training.size());
            report.validation_loss = 0.0F;
            report.validation_accuracy = 0.0F;
            if (validation && !validation->empty()) {
                Metrics* validation_metrics = evaluate_parallel(model, *validation, pool);
                report.validation_loss = validation_metrics->loss;
                report.validation_accuracy = validation_metrics->accuracy;
                delete validation_metrics;
            }
            if (callback) {
                callback(report, callback_context);
            }
        }
    } catch (...) {
        delete[] batch_stats;
        delete[] reports;
        throw;
    }
    delete[] batch_stats;
    return reports;
}

}  // namespace handwriting
