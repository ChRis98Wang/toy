"""Optional low-precision GEMMs scoped to the four training MLPs.

Never change process-wide matmul settings. The shared command, geometry,
normalization, activation, contact and reward code keeps its original dtype.
"""

import os

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only installation
    triton = None


if triton is not None:
    @triton.jit
    def _gemm(a, b, bias, out, m, n, k, ai, aj, bi, bj, BM: tl.constexpr, BN: tl.constexpr):
        # Fixed tiles, no autotuning or host reads inside a CUDA graph.
        i = tl.program_id(0) * BM + tl.arange(0, BM)
        j = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        for step in range(tl.cdiv(k, 32)):
            p = step * 32 + tl.arange(0, 32)
            left = tl.load(a + i[:, None] * ai + p[None, :] * aj,
                           (i[:, None] < m) & (p[None, :] < k), 0.)
            right = tl.load(b + p[:, None] * bi + j[None, :] * bj,
                            (p[:, None] < k) & (j[None, :] < n), 0.)
            acc = tl.dot(left, right, acc, input_precision="tf32")
        if bias is not None:
            acc += tl.load(bias + j, j < n, 0.)[None, :]
        tl.store(out + i[:, None] * n + j[None, :], acc, (i[:, None] < m) & (j[None, :] < n))


def _tf32_mm(a, b, bias=None):
    m, k = a.shape
    n = b.size(1)
    bm, bn = (16 if m <= 16 else 64), (16 if n <= 16 else 64)
    out = a.new_empty(m, n)
    with torch.cuda.device(a.device):
        _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            a, b, bias, out, m, n, k, *a.stride(), *b.stride(), bm, bn,
        )
    return out


class _TF32Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, b):
        ctx.save_for_backward(x, w)
        return _tf32_mm(x, w.t(), b)

    @staticmethod
    def backward(ctx, dy):
        # Frozen WM and Critic parameters still need a derivative with respect to x.
        x, w = ctx.saved_tensors
        dx = _tf32_mm(dy, w) if ctx.needs_input_grad[0] else None
        dw = _tf32_mm(dy.t(), x) if ctx.needs_input_grad[1] else None
        db = dy.sum(0) if ctx.needs_input_grad[2] else None
        return dx, dw, db


class MLPLinear(nn.Linear):
    precision = "fp32"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.jit.is_scripting():
            return F.linear(x, self.weight, self.bias)
        if self.training and x.dtype == torch.float32 and self.precision != "fp32" and x.numel():
            if self.precision == "bf16":
                bias = None if self.bias is None else self.bias.bfloat16()
                return F.linear(x.bfloat16(), self.weight.bfloat16(), bias).float()
            if x.is_cuda:
                flat = x.reshape(-1, self.in_features)
                y = _TF32Linear.apply(flat, self.weight, self.bias)
                return y.reshape(*x.shape[:-1], self.out_features)
        return F.linear(x, self.weight, self.bias)


def configure(models, device):
    """Set training precision once, before warm-up, optimizer steps or graph capture."""
    mode = os.environ.get("TOY_NET_PRECISION", "fp32").lower()
    if mode not in ("fp32", "tf32", "bf16"):
        raise ValueError("TOY_NET_PRECISION must be fp32, tf32 or bf16")
    device = torch.device(device)
    if mode == "tf32" and (triton is None or device.type != "cuda"):
        raise ValueError("TOY_NET_PRECISION=tf32 requires CUDA with Triton")
    if mode != "fp32" and device.type == "cuda":
        if torch.version.hip or torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("TOY_NET_PRECISION=tf32 or bf16 requires an Ampere or newer CUDA GPU")
    for name in ("wm", "policy", "critic", "fpm"):
        if name in models:
            for layer in models[name].modules():
                if isinstance(layer, MLPLinear):
                    layer.precision = mode
    return mode
