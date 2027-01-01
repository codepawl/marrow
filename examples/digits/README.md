# Train a handwritten digit classifier

Use Blood 0.0.30, Clang and uv. From the marrow checkout, create a standalone project.

```sh
uv run --no-project python scripts/new_project.py ../my-digits --example digits
```

Run the following commands inside `../my-digits`. The Python scripts use uv to install their dependencies. Only the last step needs PyTorch.

```sh
uv run --no-project --script prepare.py
blood run --release marrow_digits.main
blood run --release marrow_digits.main -- reload
uv run --no-project --script verify.py
```

The first command splits the scikit-learn digits dataset into 1,440 training images and 357 test images using seed 17. Each record in `data/train.bin` and `data/test.bin` contains 64 grayscale bytes followed by one label.

Edit `app/main.blood` to change the model. The example trains a convolution and a linear classifier for five epochs on CPU and saves the weights to `data/digits.safetensors`. The `reload` command starts with a different seed and loads those weights. Run it again after each training run.

The verifier checks that test accuracy improves and reaches at least 90%. It also checks that reloading preserves the logits exactly and that PyTorch predicts the same digits with the saved weights. If you change the architecture, update the PyTorch forward pass in `verify.py` too.

Run `blood run --release marrow_digits.main -- export-c` to [export the trained classifier for mobile or embedded inference](../edge/README.md). This writes `data/marrow_edge.h`.
