#include "AppConfig.h"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace handwriting {
namespace {

std::string trim(const std::string& text) {
    std::size_t first = 0;
    while (first < text.size() && std::isspace(static_cast<unsigned char>(text[first]))) {
        ++first;
    }
    std::size_t last = text.size();
    while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1]))) {
        --last;
    }
    return text.substr(first, last - first);
}

std::string resolve_path(const std::filesystem::path& base, const std::string& value) {
    if (value.empty()) {
        return value;
    }
    const std::filesystem::path path(value);
    return (path.is_absolute() ? path : base / path).lexically_normal().string();
}

DatasetSource parse_source(const std::string& value, const std::filesystem::path& base) {
    std::string fields[6];
    int field_count = 0;
    std::size_t start = 0;
    while (start <= value.size() && field_count < 6) {
        const std::size_t separator = value.find(';', start);
        fields[field_count++] = trim(value.substr(start,
            separator == std::string::npos ? std::string::npos : separator - start));
        if (separator == std::string::npos) {
            break;
        }
        start = separator + 1;
    }
    if (field_count < 2) {
        throw std::runtime_error("Dataset source: images;labels;base;offset;orientation;limit olmali");
    }
    DatasetSource source;
    source.images_path = resolve_path(base, fields[0]);
    source.labels_path = resolve_path(base, fields[1]);
    if (field_count > 2 && !fields[2].empty()) {
        source.label_base = std::stoi(fields[2]);
    }
    if (field_count > 3 && !fields[3].empty()) {
        source.class_offset = std::stoi(fields[3]);
    }
    if (field_count > 4 && !fields[4].empty()) {
        source.orientation = parse_orientation(fields[4]);
    }
    if (field_count > 5 && !fields[5].empty()) {
        source.limit = static_cast<std::size_t>(std::stoull(fields[5]));
    }
    return source;
}

void append_source(DatasetSource*& sources, int& count, const DatasetSource& source) {
    DatasetSource* replacement = new DatasetSource[count + 1];
    for (int i = 0; i < count; i++) {
        replacement[i] = sources[i];
    }
    replacement[count] = source;
    delete[] sources;
    sources = replacement;
    ++count;
}

}  // namespace

AppConfig::AppConfig()
    : training_sources(nullptr), training_source_count(0),
      validation_sources(nullptr), validation_source_count(0),
      test_sources(nullptr), test_source_count(0), validation_ratio(0.1F),
      test_ratio(0.1F),
      model_path("handwriting_shared_heads.model"),
      history_path("handwriting_shared_heads_history.csv") {}

AppConfig::~AppConfig() {
    delete[] training_sources;
    delete[] validation_sources;
    delete[] test_sources;
}

void AppConfig::add_training_source(const DatasetSource& source) {
    append_source(training_sources, training_source_count, source);
}

void AppConfig::add_validation_source(const DatasetSource& source) {
    append_source(validation_sources, validation_source_count, source);
}

void AppConfig::add_test_source(const DatasetSource& source) {
    append_source(test_sources, test_source_count, source);
}

AppConfig* load_config(const std::string& path) {
    std::ifstream stream(path);
    if (!stream) {
        throw std::runtime_error("Yapilandirma dosyasi acilamadi: " + path);
    }
    const std::filesystem::path base = std::filesystem::absolute(path).parent_path();
    AppConfig* config = new AppConfig();
    std::string line;
    int line_number = 0;
    try {
        while (std::getline(stream, line)) {
            ++line_number;
            line = trim(line);
            if (line.empty() || line[0] == '#' || line[0] == ';') {
                continue;
            }
            const std::size_t equals = line.find('=');
            if (equals == std::string::npos) {
                throw std::runtime_error("Config satirinda '=' yok: " + std::to_string(line_number));
            }
            const std::string key = trim(line.substr(0, equals));
            const std::string value = trim(line.substr(equals + 1));
            Architecture& a = config->architecture;
            TrainingOptions& t = config->training;
            if (key == "conv1_filters") {
                a.conv1_filters = std::stoi(value);
            }
            else if (key == "conv2_filters") {
                a.conv2_filters = std::stoi(value);
            }
            else if (key == "conv3_filters") {
                a.conv3_filters = std::stoi(value);
            }
            else if (key == "kernel_size") {
                a.kernel_size = std::stoi(value);
            }
            else if (key == "conv_stride") {
                a.conv_stride = std::stoi(value);
            }
            else if (key == "conv_padding") {
                a.conv_padding = std::stoi(value);
            }
            else if (key == "pool_size") {
                a.pool_size = std::stoi(value);
            }
            else if (key == "pool_stride") {
                a.pool_stride = std::stoi(value);
            }
            else if (key == "fully_connected_layers") {
                a.fully_connected_layer_count = std::stoi(value);
            }
            else if (key == "fc1_neurons") {
                a.fc1_neurons = std::stoi(value);
            }
            else if (key == "fc2_neurons") {
                a.fc2_neurons = std::stoi(value);
            }
            else if (key == "output_classes") {
                a.output_classes = std::stoi(value);
            }
            else if (key == "separate_output_heads") {
                a.separate_output_heads = value == "1" || value == "true" || value == "yes";
            }
            else if (key == "epochs") {
                t.epochs = std::stoi(value);
            }
            else if (key == "batch_size") {
                t.batch_size = std::stoi(value);
            }
            else if (key == "cpu_threads") {
                t.cpu_threads = std::stoi(value);
            }
            else if (key == "learning_rate") {
                t.learning_rate = std::stof(value);
            }
            else if (key == "shuffle_seed") {
                t.shuffle_seed = static_cast<std::uint32_t>(std::stoul(value));
            }
            else if (key == "validation_ratio") {
                config->validation_ratio = std::stof(value);
            }
            else if (key == "test_ratio") {
                config->test_ratio = std::stof(value);
            }
            else if (key == "class_names") {
                config->class_names_path = resolve_path(base, value);
            }
            else if (key == "model_path") {
                config->model_path = resolve_path(base, value);
            }
            else if (key == "history_path") {
                config->history_path = resolve_path(base, value);
            }
            else if (key == "train_source") {
                config->add_training_source(parse_source(value, base));
            }
            else if (key == "validation_source") {
                config->add_validation_source(parse_source(value, base));
            }
            else if (key == "test_source") {
                config->add_test_source(parse_source(value, base));
            }
            else throw std::runtime_error("Bilinmeyen config anahtari: " + key);
        }
    } catch (...) {
        delete config;
        throw;
    }
    return config;
}

}  // namespace handwriting
