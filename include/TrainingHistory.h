#pragma once

#include "Trainer.h"

#include <string>

namespace handwriting {

void save_training_history(const std::string& path,
                           const EpochReport* reports, int report_count);
EpochReport* load_training_history(const std::string& path, int& report_count);
std::string history_path_for_model(const std::string& model_path);

}  // namespace handwriting
