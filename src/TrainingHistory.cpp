#include "TrainingHistory.h"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace handwriting {

void save_training_history(const std::string& path,
                           const EpochReport* reports, int report_count) {
    if (!reports || report_count <= 0) {
        throw std::invalid_argument("Kaydedilecek egitim gecmisi bos");
    }
    const std::filesystem::path file(path);
    if (file.has_parent_path()) {
        std::filesystem::create_directories(file.parent_path());
    }
    std::ofstream stream(path);
    if (!stream) {
        throw std::runtime_error("Egitim gecmisi olusturulamadi: " + path);
    }
    stream << "epoch,train_loss,train_accuracy,validation_loss,validation_accuracy\n";
    stream << std::setprecision(9);
    for (int i = 0; i < report_count; i++) {
        const EpochReport& report = reports[i];
        stream << report.epoch << ',' << report.training_loss << ','
               << report.training_accuracy << ',' << report.validation_loss << ','
               << report.validation_accuracy << '\n';
    }
    if (!stream) {
        throw std::runtime_error("Egitim gecmisi yazilamadi: " + path);
    }
}

EpochReport* load_training_history(const std::string& path, int& report_count) {
    report_count = 0;
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("Egitim gecmisi acilamadi: " + path);
    }
    std::string line;
    std::getline(stream, line);
    if (line != "epoch,train_loss,train_accuracy,validation_loss,validation_accuracy") {
        throw std::runtime_error("Egitim gecmisi CSV basligi gecersiz");
    }
    int capacity = 16;
    EpochReport* reports = new EpochReport[capacity];
    try {
        while (std::getline(stream, line)) {
            if (line.empty()) {
                continue;
            }
            for (std::size_t j = 0; j < line.size(); j++) {
                if (line[j] == ',') {
                    line[j] = ' ';
                }
            }
            std::istringstream row(line);
            EpochReport report{};
            if (!(row >> report.epoch >> report.training_loss >> report.training_accuracy
                      >> report.validation_loss >> report.validation_accuracy)) {
                throw std::runtime_error("Egitim gecmisi CSV satiri bozuk");
            }
            if (report_count == capacity) {
                capacity *= 2;
                EpochReport* replacement = new EpochReport[capacity];
                for (int i = 0; i < report_count; i++) {
                    replacement[i] = reports[i];
                }
                delete[] reports;
                reports = replacement;
            }
            reports[report_count++] = report;
        }
    } catch (...) {
        delete[] reports;
        report_count = 0;
        throw;
    }
    if (report_count == 0) {
        delete[] reports;
        throw std::runtime_error("Egitim gecmisi CSV dosyasi bos");
    }
    return reports;
}

std::string history_path_for_model(const std::string& model_path) {
    const std::filesystem::path model(model_path);
    return (model.parent_path() /
            (model.stem().string() + "_history.csv")).string();
}

}  // namespace handwriting
