#pragma once

#include "Architecture.h"
#include "DatasetLoader.h"
#include "Trainer.h"

#include <string>

namespace handwriting {

class AppConfig {
public:
    AppConfig();
    ~AppConfig();
    AppConfig(const AppConfig&) = delete;
    AppConfig& operator=(const AppConfig&) = delete;

    Architecture architecture;
    TrainingOptions training;
    DatasetSource* training_sources;
    int training_source_count;
    DatasetSource* validation_sources;
    int validation_source_count;
    DatasetSource* test_sources;
    int test_source_count;
    float validation_ratio;
    float test_ratio;
    std::string class_names_path;
    std::string model_path;
    std::string history_path;

    void add_training_source(const DatasetSource& source);
    void add_validation_source(const DatasetSource& source);
    void add_test_source(const DatasetSource& source);
};

AppConfig* load_config(const std::string& path);

}  // namespace handwriting
