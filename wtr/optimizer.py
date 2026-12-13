"""Pure-PyTorch ReparamVectorAdam (Laplacian-preconditioned VectorAdam).

Adapted mathematically from fab3dwire / wiregrad (Tojo et al., SIGGRAPH 2024, MIT License)
and Large Steps in Inverse Rendering (Nicolet et al., SIGGRAPH Asia 2021).
Uses dense Cholesky on the small control-point chain(s) so it runs on CPU, MPS, and CUDA
with zero external C++ solver dependencies.
"""
from __future__ import annotations

import torch


def build_reparam_matrix(num_points: int, edges: list[tuple[int, int]], lam: float,
                         device: torch.device) -> torch.Tensor:
    """Build SPD preconditioning matrix M = lam * I + (1 - lam) * L."""
    m = torch.eye(num_points, device=device, dtype=torch.float32) * lam
    w = 1.0 - lam
    for i, j in edges:
        m[i, i] += w
        m[j, j] += w
        m[i, j] -= w
        m[j, i] -= w
    return m


class ReparamVectorAdam:
    """Laplacian-preconditioned VectorAdam for curve control points [..., D].

    Optimizes in smoothed coordinates u = M x so high-frequency jitter is suppressed naturally
    by the descent geometry rather than fighting SDS with heavy penalty weights.
    """

    def __init__(self, param: torch.Tensor, edges: list[tuple[int, int]], lr: float = 0.005,
                 lam: float = 0.1, betas: tuple[float, float] = (0.9, 0.99), eps: float = 1e-8):
        self.param = param
        self.shape = param.shape
        self.n = param.numel() // param.shape[-1]
        self.d = param.shape[-1]
        self.lr = lr
        self.lam = lam
        self.beta1, self.beta2 = betas
        self.eps = eps

        M = build_reparam_matrix(self.n, edges, lam, param.device)
        self.M = M
        self.L_chol = torch.linalg.cholesky(M)
        self.u = (M @ param.detach().reshape(self.n, self.d)).clone()
        self.m1 = torch.zeros_like(self.u)
        self.m2 = torch.zeros(self.n, 1, device=param.device, dtype=torch.float32)
        self.t = 0

    def zero_grad(self) -> None:
        if self.param.grad is not None:
            self.param.grad.zero_()

    @torch.no_grad()
    def sync_u(self) -> None:
        """Re-sync latent u = M x after external clamping or rollback of param."""
        self.u.copy_(self.M @ self.param.detach().reshape(self.n, self.d))

    @torch.no_grad()
    def reset_state(self) -> None:
        self.m1.zero_()
        self.m2.zero_()
        self.t = 0
        self.sync_u()

    @torch.no_grad()
    def step(self) -> None:
        if self.param.grad is None:
            return
        self.t += 1
        g = self.param.grad.detach().reshape(self.n, self.d).float()
        g_u = torch.cholesky_solve(g, self.L_chol)

        self.m1.mul_(self.beta1).add_(g_u, alpha=1.0 - self.beta1)
        self.m2.mul_(self.beta2).add_((g_u * g_u).sum(dim=-1, keepdim=True), alpha=1.0 - self.beta2)

        m1_hat = self.m1 / (1.0 - self.beta1 ** self.t)
        m2_hat = self.m2 / (1.0 - self.beta2 ** self.t)
        upd = m1_hat / (m2_hat.sqrt() + self.eps)

        self.u.sub_(upd, alpha=self.lr)
        x_new = torch.cholesky_solve(self.u, self.L_chol)
        self.param.copy_(x_new.view(self.shape).to(self.param.dtype))
