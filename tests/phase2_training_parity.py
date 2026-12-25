"""Differential training parity oracle: marrow_py.dll vs torch 2.16.0+cpu."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
DLL_PATH = REPO_ROOT / "build" / "marrow_py.dll"
RECEIPT_PATH = REPO_ROOT / "results" / "phase2-training-parity.json"


def bind_dll(path: Path) -> ctypes.CDLL:
    dll = ctypes.CDLL(str(path))
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)

    dll.blood_thread_enter.argtypes = []
    dll.blood_thread_enter.restype = ctypes.c_int32
    dll.blood_thread_leave.argtypes = []
    dll.blood_thread_leave.restype = None
    dll.blood_last_trap_code.argtypes = []
    dll.blood_last_trap_code.restype = ctypes.c_int32
    dll.blood_last_trap_msg.argtypes = []
    dll.blood_last_trap_msg.restype = ctypes.c_char_p

    dll.marrow_train_mlp_adamw_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_i64_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_float, ctypes.c_float,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
    ]
    dll.marrow_train_mlp_adamw_f32.restype = ctypes.c_int32

    dll.marrow_muon_polar_f32.argtypes = [
        c_f32_p, ctypes.c_size_t,
        c_f32_p, ctypes.c_size_t,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    dll.marrow_muon_polar_f32.restype = ctypes.c_int32
    return dll


def f32_ptr(tensor: torch.Tensor):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_float))


def i64_ptr(tensor: torch.Tensor):
    return ctypes.cast(tensor.data_ptr(), ctypes.POINTER(ctypes.c_int64))


def check_trap(dll: ctypes.CDLL, rc: int, label: str) -> None:
    trap = dll.blood_last_trap_code()
    if trap != 0:
        message = dll.blood_last_trap_msg()
        raise RuntimeError(f"{label} trapped with code={trap} msg={message}")
    if rc != 0:
        raise RuntimeError(f"{label} returned rc={rc}")


def reference_newton_schulz_polar(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a_coef, b_coef, c_coef = 3.4445, -4.7750, 2.0315
    work = grad.clone()
    transposed = work.size(0) > work.size(1)
    if transposed:
        work = work.T.contiguous()
    work = work / (work.norm() + 1e-7)
    for _ in range(steps):
        gram = work @ work.T
        poly = b_coef * gram + c_coef * (gram @ gram)
        work = a_coef * work + poly @ work
    if transposed:
        work = work.T.contiguous()
    return work


def main() -> int:
    torch.manual_seed(20261225)
    dll = bind_dll(DLL_PATH)
    if dll.blood_thread_enter() != 0:
        raise RuntimeError("blood_thread_enter failed")

    cases: list[dict] = []
    try:
        batch, in_dim, hidden_dim, out_dim, steps = 6, 4, 8, 3, 5
        lr, weight_decay = 0.05, 0.01

        init_w1 = torch.randn(hidden_dim, in_dim, dtype=torch.float32).contiguous()
        init_b1 = torch.randn(hidden_dim, dtype=torch.float32).contiguous()
        init_w2 = torch.randn(out_dim, hidden_dim, dtype=torch.float32).contiguous()
        init_b2 = torch.randn(out_dim, dtype=torch.float32).contiguous()
        inputs = torch.randn(batch, in_dim, dtype=torch.float32).contiguous()
        targets = torch.randint(0, out_dim, (batch,), dtype=torch.int64).contiguous()

        # PyTorch reference run
        pt_w1 = init_w1.clone().requires_grad_(True)
        pt_b1 = init_b1.clone().requires_grad_(True)
        pt_w2 = init_w2.clone().requires_grad_(True)
        pt_b2 = init_b2.clone().requires_grad_(True)
        opt = torch.optim.AdamW([pt_w1, pt_b1, pt_w2, pt_b2], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
        step0_grads: dict[str, torch.Tensor] = {}
        losses_pt: list[float] = []
        for step_index in range(steps):
            opt.zero_grad()
            hidden = F.relu(F.linear(inputs, pt_w1, pt_b1))
            logits = F.linear(hidden, pt_w2, pt_b2)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            losses_pt.append(float(loss.item()))
            if step_index == 0:
                step0_grads["dw1"] = pt_w1.grad.detach().clone()
                step0_grads["db1"] = pt_b1.grad.detach().clone()
                step0_grads["dw2"] = pt_w2.grad.detach().clone()
                step0_grads["db2"] = pt_b2.grad.detach().clone()
            opt.step()

        # marrow run (zero-copy mutated in-place copies)
        m_w1 = init_w1.clone().contiguous()
        m_b1 = init_b1.clone().contiguous()
        m_w2 = init_w2.clone().contiguous()
        m_b2 = init_b2.clone().contiguous()
        m_dw1 = torch.empty_like(m_w1)
        m_db1 = torch.empty_like(m_b1)
        m_dw2 = torch.empty_like(m_w2)
        m_db2 = torch.empty_like(m_b2)
        m_losses = torch.empty(2, dtype=torch.float32)

        rc = dll.marrow_train_mlp_adamw_f32(
            f32_ptr(m_w1), m_w1.numel(),
            f32_ptr(m_b1), m_b1.numel(),
            f32_ptr(m_w2), m_w2.numel(),
            f32_ptr(m_b2), m_b2.numel(),
            f32_ptr(inputs), inputs.numel(),
            i64_ptr(targets), targets.numel(),
            batch, in_dim, hidden_dim, out_dim,
            steps, lr, weight_decay,
            f32_ptr(m_dw1), m_dw1.numel(),
            f32_ptr(m_db1), m_db1.numel(),
            f32_ptr(m_dw2), m_dw2.numel(),
            f32_ptr(m_db2), m_db2.numel(),
            f32_ptr(m_losses), m_losses.numel(),
        )
        check_trap(dll, rc, "train_mlp_adamw_f32")

        checks = [
            ("mlp_step0_loss", m_losses[0:1], torch.tensor([losses_pt[0]], dtype=torch.float32), 1e-5, 1e-5),
            ("mlp_final_loss", m_losses[1:2], torch.tensor([losses_pt[-1]], dtype=torch.float32), 1e-4, 1e-4),
            ("mlp_step0_dw1", m_dw1, step0_grads["dw1"], 1e-4, 1e-4),
            ("mlp_step0_db1", m_db1, step0_grads["db1"], 1e-4, 1e-4),
            ("mlp_step0_dw2", m_dw2, step0_grads["dw2"], 1e-4, 1e-4),
            ("mlp_step0_db2", m_db2, step0_grads["db2"], 1e-4, 1e-4),
            ("mlp_5step_w1", m_w1, pt_w1.detach(), 1e-4, 1e-4),
            ("mlp_5step_b1", m_b1, pt_b1.detach(), 1e-4, 1e-4),
            ("mlp_5step_w2", m_w2, pt_w2.detach(), 1e-4, 1e-4),
            ("mlp_5step_b2", m_b2, pt_b2.detach(), 1e-4, 1e-4),
        ]
        for label, actual, expected, rtol, atol in checks:
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            cases.append({
                "case": label,
                "max_abs_diff": float((actual - expected).abs().max().item()),
                "pass": True,
            })

        # Muon 5-step Newton-Schulz polar parity (both wide and tall shapes)
        for rows, cols in ((4, 8), (8, 4)):
            grad = torch.randn(rows, cols, dtype=torch.float32).contiguous()
            out = torch.empty_like(grad)
            rc = dll.marrow_muon_polar_f32(f32_ptr(grad), grad.numel(), f32_ptr(out), out.numel(), rows, cols, 5)
            check_trap(dll, rc, f"muon_polar_{rows}x{cols}")
            expected = reference_newton_schulz_polar(grad, steps=5)
            torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)
            cases.append({
                "case": f"muon_polar_{rows}x{cols}",
                "max_abs_diff": float((out - expected).abs().max().item()),
                "pass": True,
            })
    finally:
        dll.blood_thread_leave()

    receipt = {
        "schema": "marrow-phase2a-training-parity/v1",
        "torch_version": torch.__version__,
        "dll_path": "build/marrow_py.dll",
        "total_cases": len(cases),
        "all_pass": True,
        "cases": cases,
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PHASE 2A TRAINING PARITY PASS: {len(cases)}/{len(cases)} cases green (torch {torch.__version__})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
