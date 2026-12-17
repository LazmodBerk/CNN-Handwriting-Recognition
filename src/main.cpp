#include "AppConfig.h"
#include "CNN.h"
#include "DatasetLoader.h"
#include "DrawingUI.h"
#include "FeatureMapExporter.h"
#include "Trainer.h"
#include "TrainingHistory.h"

#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace handwriting;

using namespace std;

namespace {

Dataset* load_sources(const DatasetSource* sources, int count, int classes) {
    if (!sources || count <= 0) {
        return nullptr;
    }
    Dataset* combined = new Dataset(28, 28, classes);
    try {
        for (int i = 0; i < count; i++) {
            Dataset* part = load_idx_dataset(sources[i], classes);
            combined->append(*part);
            delete part;
        }
    } catch (...) {
        delete combined;
        throw;
    }
    return combined;
}

void print_epoch(const EpochReport& report, void*) {
    cout << "Epoch " << report.epoch
              << " train_loss=" << fixed << setprecision(6) << report.training_loss
              << " train_acc=" << setprecision(2) << report.training_accuracy << "%"
              << " val_loss=" << setprecision(6) << report.validation_loss
              << " val_acc=" << setprecision(2) << report.validation_accuracy << "%\n";
}

void print_metrics(const char* title, const Metrics& metrics) {
    cout << title << ": loss=" << metrics.loss
              << " accuracy=" << metrics.accuracy << "%\n";
    cout << "Confusion matrix (satir=gercek, sutun=tahmin):\n";
    for (int row = 0; row < metrics.class_count; row++) {
        for (int col = 0; col < metrics.class_count; col++) {
            cout << metrics.confusion_matrix[
                static_cast<size_t>(row) * metrics.class_count + col];
            if (col + 1 < metrics.class_count) {
                cout << ' ';
            }
        }
        cout << '\n';
    }
}

int train_command(const string& config_path) {
    AppConfig* config = load_config(config_path);
    Dataset* all_training = nullptr;
    Dataset* training = nullptr;
    Dataset* validation = nullptr;
    Dataset* test = nullptr;
    string* class_names = nullptr;
    CNN* model = nullptr;
    EpochReport* reports = nullptr;
    try {
        if (config->training_source_count == 0) {
            throw runtime_error("Config en az bir train_source icermeli");
        }
        if (config->class_names_path.empty()) {
            throw runtime_error("Config class_names dosyasini belirtmeli");
        }
        all_training = load_sources(config->training_sources,
                                    config->training_source_count,
                                    config->architecture.output_classes);
        if (config->validation_source_count > 0) {
            training = all_training;
            all_training = nullptr;
            validation = load_sources(config->validation_sources,
                                      config->validation_source_count,
                                      config->architecture.output_classes);
        } else {
            split_dataset_three_way(*all_training, config->validation_ratio,
                                    config->test_ratio,
                                    config->training.shuffle_seed,
                                    training, validation, test);
            delete all_training;
            all_training = nullptr;
        }
        if (config->test_source_count > 0) {
            delete test;
            test = load_sources(config->test_sources, config->test_source_count,
                                config->architecture.output_classes);
        }
        class_names = load_class_names(config->class_names_path,
                                       config->architecture.output_classes);
        model = new CNN(config->architecture, config->training.shuffle_seed);
        int report_count = 0;
        reports = Trainer::train(*model, *training, validation,
                                 config->training, report_count, print_epoch);
        model->save(config->model_path, class_names,
                    config->architecture.output_classes,
                    "28x28 grayscale [0,1]; bagimsiz CNN+FCN; EMNIST transpose v2; mouse crop/aspect/center-of-mass");
        save_training_history(config->history_path, reports, report_count);
        cout << "Model kaydedildi: " << config->model_path << '\n';
        cout << "Egitim gecmisi kaydedildi: " << config->history_path << '\n';
        if (test && !test->empty()) {
            Metrics* metrics = Trainer::evaluate(*model, *test);
            print_metrics("Test", *metrics);
            delete metrics;
        }
        delete[] reports;
        delete model;
        delete[] class_names;
        delete training;
        delete validation;
        delete test;
        delete config;
        return EXIT_SUCCESS;
    } catch (...) {
        delete[] reports;
        delete model;
        delete[] class_names;
        delete all_training;
        delete training;
        delete validation;
        delete test;
        delete config;
        throw;
    }
}

int test_command(const string& model_path, const string& config_path) {
    AppConfig* config = load_config(config_path);
    Dataset* all = nullptr;
    Dataset* training = nullptr;
    Dataset* validation = nullptr;
    Dataset* test = nullptr;
    CNN* model = nullptr;
    string* class_names = nullptr;
    int class_count = 0;
    string preprocessing;
    try {
        model = CNN::load(model_path, class_names, class_count, preprocessing);
        if (config->test_source_count > 0) {
            test = load_sources(config->test_sources, config->test_source_count, class_count);
        } else {
            all = load_sources(config->training_sources,
                               config->training_source_count, class_count);
            split_dataset_three_way(*all, config->validation_ratio, config->test_ratio,
                                    config->training.shuffle_seed,
                                    training, validation, test);
            delete all;
            all = nullptr;
        }
        Metrics* metrics = Trainer::evaluate(*model, *test);
        print_metrics("Test", *metrics);
        delete metrics;
        delete test;
        delete training;
        delete validation;
        delete model;
        delete[] class_names;
        delete config;
        return EXIT_SUCCESS;
    } catch (...) {
        delete test;
        delete all;
        delete training;
        delete validation;
        delete model;
        delete[] class_names;
        delete config;
        throw;
    }
}

int feature_command(const string& model_path, const string& config_path,
                    size_t sample_index, const string& output_directory) {
    AppConfig* config = load_config(config_path);
    Dataset* all = nullptr;
    Dataset* training = nullptr;
    Dataset* validation = nullptr;
    Dataset* test = nullptr;
    CNN* model = nullptr;
    string* class_names = nullptr;
    int class_count = 0;
    string preprocessing;
    try {
        model = CNN::load(model_path, class_names, class_count, preprocessing);
        all = load_sources(config->training_sources, config->training_source_count,
                           class_count);
        split_dataset_three_way(*all, config->validation_ratio, config->test_ratio,
                                config->training.shuffle_seed,
                                training, validation, test);
        if (sample_index >= test->size()) {
            throw out_of_range("Feature map ornek indeksi test setinin disinda");
        }
        model->forward(test->image(sample_index));
        const int predicted_class =
            model->predicted_class();
        FeatureMapExporter::export_all(*model, output_directory, "sample_" +
                                       to_string(sample_index));
        cout << "Gercek sinif: " << class_names[test->label(sample_index)]
                  << " | Tahmin: " << class_names[predicted_class]
                  << " | Feature map klasoru: " << output_directory << '\n';
        delete all; delete training; delete validation; delete test;
        delete model; delete[] class_names; delete config;
        return EXIT_SUCCESS;
    } catch (...) {
        delete all; delete training; delete validation; delete test;
        delete model; delete[] class_names; delete config;
        throw;
    }
}

void usage() {
    cout << "Kullanim:\n"
              << "  handwriting_cnn train <config.ini>\n"
              << "  handwriting_cnn test <model.bin> <config.ini>\n"
              << "  handwriting_cnn train-all   (rakam CNN+FCN, sonra harf CNN+FCN)\n"
              << "  handwriting_cnn test-all\n"
              << "  handwriting_cnn features <model.bin> <config.ini> <sample> <klasor>\n"
              << "  handwriting_cnn gui [rakam_model [harf_model]]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) {
            return run_drawing_ui("", "");
        }
        const string command = argv[1];
        if (command == "train" && argc == 3) {
            return train_command(argv[2]);
        }
        if (command == "test" && argc == 4) {
            return test_command(argv[2], argv[3]);
        }
        if (command == "train-all" && argc == 2) {
            cout << "=== Rakam agi ===\n";
            const int digit_status = train_command("config/digit.ini");
            cout << "=== Harf agi ===\n";
            const int letter_status = train_command("config/letter.ini");
            return digit_status == EXIT_SUCCESS ? letter_status : digit_status;
        }
        if (command == "test-all" && argc == 2) {
            cout << "=== Rakam agi ===\n";
            const int digit_status = test_command("handwriting_digit.model",
                                                  "config/digit.ini");
            cout << "=== Harf agi ===\n";
            const int letter_status = test_command("handwriting_letter.model",
                                                   "config/letter.ini");
            return digit_status == EXIT_SUCCESS ? letter_status : digit_status;
        }
        if (command == "features" && argc == 6) {
            return feature_command(argv[2], argv[3],
                                   static_cast<size_t>(stoull(argv[4])), argv[5]);
        }
        if (command == "gui") {
            return run_drawing_ui(argc >= 3 ? argv[2] : "", argc >= 4 ? argv[3] : "");
        }
        usage();
        return EXIT_FAILURE;
    } catch (const exception& error) {
        cerr << "HATA: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
