#pragma once

#include "Trainer.h"

#include <string>

namespace handwriting {

using std::string;

void save_training_history(const string& path,
                           const EpochReport* reports, int report_count);
EpochReport* load_training_history(const string& path, int& report_count);
string history_path_for_model(const string& model_path);

}  // namespace handwriting
