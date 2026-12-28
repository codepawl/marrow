# Run a Marrow classifier on a phone or microcontroller

The export embeds the model weights and inference code in one C99 header. Each prediction uses caller-owned buffers. The generated function needs no heap, file access or model runtime.

## Export a trained model

1. [Train the digits example](../digits/README.md) and keep the resulting `data/digits.safetensors`.
2. Run `blood run --release marrow_digits.main -- export-c` in the generated project. This replaces `data/marrow_edge.h`.
3. Copy `marrow_edge.h` to your application alongside [predict.c](predict.c) and [predict.h](predict.h).
4. Rebuild the application after every export. Weights are part of the binary.

For a custom `GraphBuilder`, move the model to CPU and use the same graph that produced its checkpoint.

```blood
m.eval()
let header = marrow_nn.export_edge_c(m, g, [1u64, 1u64, 8u64, 8u64])?
save_file("data/marrow_edge.h", header.view_of())?
```

The example supplies `save_file`. The exporter returns bytes and uses no filesystem capabilities.

## Call the generated function

The digits input contains 64 pixels in row order. Each pixel is an integer from 0 to 16. The ten outputs are class logits.

```c
#include "marrow_edge.h"

int predict_digit(const unsigned char *pixels, float *logits, float *workspace) {
    float input[MARROW_EDGE_INPUT];
    for (unsigned i = 0; i < MARROW_EDGE_INPUT; ++i) {
        input[i] = pixels[i] / 16.0f;
    }
    return marrow_edge_predict(input, MARROW_EDGE_INPUT, logits, MARROW_EDGE_OUTPUT,
                               workspace, MARROW_EDGE_SCRATCH);
}
```

Allocate separate input, output and scratch buffers with the exported counts. Each count measures floats. Give concurrent requests separate scratch buffers. The function returns zero on success and `-1` for null pointers or invalid sizes.

For C++17 or Swift, compile `predict.c` once and import `predict.h` through the C interface. The wrapper exposes the same prediction function as `marrow_predict`. Call `marrow_input_count()`, `marrow_output_count()` and `marrow_scratch_count()` to size buffers.

## Android

1. Add [MarrowEdge.java](android/MarrowEdge.java) to the `com.codepawl.marrow` package.
2. Copy [marrow_jni.c](android/marrow_jni.c) to an `android` directory next to `predict.c`.
3. Build both C sources as one NDK library. In CMake use `add_library(marrow_edge SHARED predict.c android/marrow_jni.c)`.
4. Keep the class and native method names when shrinking the application. The [JNI adapter](https://developer.android.com/ndk/guides/jni-tips) resolves symbols by name.

```java
MarrowEdge model = new MarrowEdge();
float[] scores = new float[MarrowEdge.outputCount()];
model.predict(normalizedPixels, scores);
```

Each instance reuses its direct buffers and serializes calls. Pass normalized pixel values in `normalizedPixels`.

## Supported graphs

Inputs have shape `[1,F]` or `[1,C,H,W]`. Export requires finite F32 weights, positive dimensions and evaluation mode. The C target requires IEEE binary32 floats and an unsigned integer type of at least 32 bits.

| Operation | Constraint |
| --- | --- |
| Conv2d | One group, dilation one |
| Linear | Rank two |
| ReLU | Elementwise |
| MaxPool2d | Every window overlaps the input |
| Flatten | Dimensions one through the last |
| Add, multiply | Equal shapes |

The exporter rejects other operators. `marrow_nn.edge_plan(m, g, input)` reports each node's output shape and scratch offset. Buffers become reusable after the final consumer.

## Verify

From the repository root, run `uv run --no-project python tests/edge_deploy.py` with Blood, Clang and uv on PATH. It trains the classifier, exports it and compares logits against native Marrow. It also checks residual branches and invalid buffer sizes.

For the ARM and JNI checks, use LLVM with LLD and set `JAVA_HOME` to a JDK 17 or newer.

```sh
uv run --no-project --with unicorn==2.1.4 python tests/edge_deploy.py --arm --jni
```

The ARM check links and emulates Android AArch64 and Cortex-M4F instructions. It also checks that the iOS ARM64 object has no undefined symbols. The JNI check runs on the host JVM. Verify the packaged app and timing separately on your target hardware.
