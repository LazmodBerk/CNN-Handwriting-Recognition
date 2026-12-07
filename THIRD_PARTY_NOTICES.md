# Third-party reference notice

The implementation is original C++17 code and does not compile, link, or copy
Darknet source files. The following local Darknet files were read as algorithmic
references for flat pointer memory, forward/backward sequencing, convolution
gradient accumulation, and max-pooling argmax routing:

- `src/convolutional_layer.c`
- `src/connected_layer.c`
- `src/maxpool_layer.c`
- `src/activations.c`
- `src/network.c`

The inspected `darknet-master/LICENSE` states that Darknet is public domain.
