#pragma once

#include <string>

namespace handwriting {

using std::string;

int run_drawing_ui(const string& initial_digit_model_path,
                   const string& initial_letter_model_path);

}  // namespace handwriting
