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

using namespace std;

namespace {

int automatic_thread_count() {
    const unsigned int detected = thread::hardware_concurrency();
    return detected == 0U ? 1 : static_cast<int>(detected);
}

class ParallelModelPool {
public:
    ParallelModelPool(const Architecture& architecture, int thread_count)
        : models_(nullptr), threads_(nullptr),
          thread_count_(thread_count), stopping_(false),
          generation_(0), remaining_(0) {
        if (thread_count <= 0) {
            throw invalid_argument("CPU thread sayisi gecersiz");
        }
        try {
            models_ = new CNN*[thread_count_]();
            threads_ = new thread[thread_count_];
            for (int i = 0; i < thread_count_; i++) {
                models_[i] = new CNN(architecture,
                    0xC001U + static_cast<uint32_t>(i));
            }
            for (int i = 0; i < thread_count_; i++) {
                threads_[i] = thread(&ParallelModelPool::worker_loop, this, i);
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

    void run(const function<void(int)>& task) {
        unique_lock<mutex> lock(mutex_);
        task_ = task;
        exception_ = nullptr;
        remaining_ = thread_count_;
        ++generation_;
        work_ready_.notify_all();
        work_done_.wait(lock, [this] { return remaining_ == 0; });
        task_ = nullptr;
        exception_ptr failure = exception_;
        lock.unlock();
        if (failure) {
            rethrow_exception(failure);
        }
    }

private:
    CNN** models_;
    thread* threads_;
    int thread_count_;
    mutex mutex_;
    condition_variable work_ready_;
    condition_variable work_done_;
    bool stopping_;
    size_t generation_;
    size_t remaining_;
    function<void(int)> task_;
    exception_ptr exception_;

    // Once thread'leri durdur, sonra CNN nesnelerini ve dizileri sil.
    void release_resources() {
        {
            lock_guard<mutex> lock(mutex_);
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
        size_t observed_generation = 0;
        for (;;) {
            unique_lock<mutex> lock(mutex_);
            work_ready_.wait(lock, [this, observed_generation] {
                return stopping_ || generation_ != observed_generation;
            });
            if (stopping_) {
                return;
            }
            observed_generation = generation_;
            const function<void(int)> task = task_;
            lock.unlock();
            try {
                task(index);
            } catch (...) {
                lock_guard<mutex> failure_lock(mutex_);
                if (!exception_) {
                    exception_ = current_exception();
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
    size_t correct = 0;
    size_t samples = 0;
    uint64_t* confusion = nullptr;

    ~WorkerStats() {
        delete[] confusion;
    }
};

Metrics* evaluate_parallel(CNN& model, const Dataset& dataset,
                           ParallelModelPool& pool) {
    const int classes = model.architecture().output_classes;
    const int thread_count = pool.size();
    const size_t cell_count = size_t(classes) * classes;
    WorkerStats* stats = new WorkerStats[thread_count];
    try {
        for (int i = 0; i < thread_count; i++) {
            stats[i].confusion = new uint64_t[cell_count]();
        }
        pool.run([&](int worker_index) {
            CNN& worker = pool.model(worker_index);
            worker.copy_parameters_from(model);
            WorkerStats& local = stats[worker_index];
            for (size_t sample = static_cast<size_t>(worker_index);
                 sample < dataset.size(); sample += static_cast<size_t>(pool.size())) {
                worker.forward(dataset.image(sample));
                const int truth = dataset.label(sample);
                const int prediction = worker.predicted_class_for_target(truth);
                local.loss += worker.loss_for_target(truth);
                if (prediction == truth) {
                    ++local.correct;
                }
                ++local.samples;
                ++local.confusion[static_cast<size_t>(truth) * classes + prediction];
            }
        });

        Metrics* metrics = new Metrics(classes);
        double total_loss = 0.0;
        size_t correct = 0;
        for (size_t worker_index = 0; worker_index < thread_count; worker_index++) {
            const WorkerStats& local = stats[worker_index];
            total_loss += local.loss;
            correct += local.correct;
            for (size_t i = 0; i < cell_count; i++) {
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

// Arayuz bildirimi egitim algoritmasindan ayridir; frekans degismez.
void report_sample_progress(int epoch, int epochs, size_t processed,
                            size_t total, double total_loss, size_t correct,
                            TrainingProgressCallback callback, void* context) {
    const size_t progress_interval = max(size_t(1), total / 1000);
    if (callback && (processed % progress_interval == 0 || processed == total)) {
        TrainingProgress progress{};
        progress.epoch = epoch + 1;
        progress.total_epochs = epochs;
        progress.processed_samples = processed;
        progress.total_samples = total;
        progress.running_loss = static_cast<float>(total_loss / processed);
        progress.running_accuracy = 100.0F * correct / processed;
        callback(progress, context);
    }
}

// Tek ornekte SGD: ileri yayilim, hata/geri yayilim, agirlik guncelleme.
float train_sample(CNN& model, const Dataset& training, size_t sample,
                   float learning_rate, size_t& correct) {
    model.zero_grad();
    model.forward(training.image(sample));
    const int truth = training.label(sample);
    const int prediction = model.predicted_class_for_target(truth);
    if (prediction == truth) {
        ++correct;
    }
    const float loss = model.backward(truth);
    model.step(learning_rate, truth);
    return loss;
}

}  // namespace

TrainingOptions::TrainingOptions()
    : epochs(10), cpu_threads(0), learning_rate(0.01F),
      shuffle_seed(2026U) {}

Metrics::Metrics(int classes)
    : loss(0.0F), accuracy(0.0F), class_count(classes),
      confusion_matrix(classes > 0 ? new uint64_t[static_cast<size_t>(classes) * classes]() : nullptr) {}

Metrics::~Metrics() { delete[] confusion_matrix; }

Metrics* Trainer::evaluate(CNN& model, const Dataset& dataset) {
    if (dataset.empty()) {
        throw invalid_argument("Degerlendirme dataset'i bos");
    }
    const int threads = max(1, min(automatic_thread_count(),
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
                            const atomic<bool>* cancel_requested) {
    if (training.empty()) {
        throw invalid_argument("Egitim dataset'i bos");
    }
    if (options.epochs <= 0 || options.cpu_threads < 0 ||
        options.learning_rate <= 0.0F) {
        throw invalid_argument("Egitim parametreleri gecersiz");
    }
    const int requested_threads = options.cpu_threads == 0
        ? automatic_thread_count() : options.cpu_threads;
    // Only evaluation uses independent model copies.
    const int thread_count = validation && !validation->empty()
        ? max(1, min(requested_threads, static_cast<int>(validation->size()))) : 1;
    ParallelModelPool* pool = nullptr;
    report_count = options.epochs;
    EpochReport* reports = nullptr;
    try {
        if (validation && !validation->empty()) {
            pool = new ParallelModelPool(model.architecture(), thread_count);
        }
        reports = new EpochReport[report_count];
        for (int epoch = 0; epoch < options.epochs; epoch++) {
            if (cancel_requested && cancel_requested->load()) {
                throw runtime_error("Egitim kullanici tarafindan durduruldu");
            }
            training.shuffle(options.shuffle_seed + static_cast<uint32_t>(epoch));
            double total_loss = 0.0;
            size_t correct = 0;
            for (size_t sample = 0; sample < training.size(); sample++) {
                if (cancel_requested && cancel_requested->load()) {
                    throw runtime_error("Egitim kullanici tarafindan durduruldu");
                }
                total_loss += train_sample(model, training, sample,
                                           options.learning_rate, correct);

                report_sample_progress(epoch, options.epochs, sample + 1,
                                       training.size(), total_loss, correct,
                                       progress_callback, progress_context);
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
                Metrics* validation_metrics = evaluate_parallel(model, *validation, *pool);
                report.validation_loss = validation_metrics->loss;
                report.validation_accuracy = validation_metrics->accuracy;
                delete validation_metrics;
            }
            if (callback) {
                callback(report, callback_context);
            }
        }
    } catch (...) {
        delete pool;
        delete[] reports;
        throw;
    }
    delete pool;
    return reports;
}

}  // namespace handwriting
