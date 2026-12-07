#include "Architecture.h"

namespace handwriting {

Architecture::Architecture()
    : input_channels(1), input_height(28), input_width(28),
      conv1_filters(16), conv2_filters(32), conv3_filters(64),
      kernel_size(3), conv_stride(1), conv_padding(1),
      pool_size(2), pool_stride(2), fully_connected_layer_count(2),
      fc1_neurons(128), fc2_neurons(64), output_classes(36),
      separate_output_heads(false) {}

}  // namespace handwriting
