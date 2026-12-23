"""First-order temporal VCReg for short, contiguous (B, T, D) sequences."""

import torch
import triton
import triton.language as tl


@triton.jit
def _temporal(
    X,
    Y,
    DX,
    T: tl.constexpr,
    D: tl.constexpr,
    NT: tl.constexpr,
    ND: tl.constexpr,
):
    b = tl.program_id(0)
    t = tl.arange(0, NT)
    d = tl.arange(0, ND)
    offset = b * T * D + d
    x = tl.load(
        X + offset[None, :] + t[:, None] * D,
        (t[:, None] < T) & (d[None, :] < D),
        other=0.0,
    ).to(tl.float32)
    diag = tl.sum(x * x, axis=0)
    total = -tl.sum(diag * diag, axis=0)
    # G = X X^T, dL/dX = 4 (G X - X diag(X^T X)) / denom.
    scale = 1.0 / ((T - 1) * (T - 1) * D * (D - 1))
    for i in tl.static_range(T):
        row = tl.load(X + offset + i * D, d < D, other=0.0).to(tl.float32)
        g = tl.sum(x * row[None, :], axis=1)
        total += tl.sum(g * g, axis=0)
        dx = tl.sum(x * g[:, None], axis=0) - row * diag
        tl.store(DX + offset + i * D, dx * (4.0 * scale), d < D)
    tl.store(Y + b, total * scale)


class _TemporalCovariance(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        b, t, d = x.shape
        y = x.new_empty((b,), dtype=torch.float32)
        dx = torch.empty_like(x, dtype=torch.float32)
        with torch.cuda.device(x.device):
            _temporal[(b,)](
                x,
                y,
                dx,
                t,
                d,
                triton.next_power_of_2(t),
                triton.next_power_of_2(d),
            )
        ctx.save_for_backward(dx)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (dx,) = ctx.saved_tensors
        return dx * grad[:, None, None]
