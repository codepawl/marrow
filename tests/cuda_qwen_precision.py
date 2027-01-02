"""Check the compiled Torch peers' FP16 rounding on a real CUDA device."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen_prefill_torch import compile_fp16, rms_norm


@torch.inference_mode()
def main():
    compiled = compile_fp16(rms_norm)
    for width in (128, 1024):
        # Exact sums of squares separate cast elision from reduction order.
        x = torch.tensor([1, 2, 3, 4], device="cuda", dtype=torch.float16).repeat(512, width // 4)
        weight = torch.linspace(0.5, 1.5, width, device="cuda", dtype=torch.float16)
        expected = rms_norm(x, weight, 1e-6)
        late = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6) * weight).half()
        if torch.equal(expected, late):
            raise AssertionError("Fixture failed to distinguish the two rounding orders.")
        torch.testing.assert_close(compiled(x, weight, 1e-6), expected, rtol=0, atol=0)
    print("Compiled FP16 RMSNorm matches eager at head and hidden widths.")


if __name__ == "__main__":
    main()
