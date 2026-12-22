"""SIGReg: Epps-Pulley test on random 1-D projections, pooled or averaged per stratum.

target "gaussian" is LeJEPA's N(0, I), which leaves each session's rotation free. "laplace" uses independent
unit-variance Laplace marginals: same covariance, but only invariant to signed permutations of the axes.
Dense random directions of it look nearly Gaussian, so axis_frac of the slices are coordinate axes.
"""

import torch
import torch.nn as nn

TARGETS = ("gaussian", "laplace")


class SIGReg(nn.Module):
    def __init__(
        self,
        num_slices=256,
        knots=17,
        t_max=3.0,
        scale_by_n=True,
        m_min=64,
        max_tokens=1024,
        target="gaussian",
        axis_frac=0.5,
    ):
        super().__init__()
        if target not in TARGETS:
            raise ValueError(f"SIGReg target must be one of {TARGETS}, got {target!r}")
        self.num_slices, self.scale_by_n = num_slices, scale_by_n
        self.m_min, self.max_tokens = m_min, max_tokens
        self.target, self.axis_frac = target, float(axis_frac)
        self.last_active, self.last_present = 0, 0  # strata in the last call
        t = torch.linspace(0, t_max, knots)
        dt = t_max / (knots - 1)
        w = torch.full((knots,), dt)
        w[[0, -1]] = dt / 2
        phi = torch.exp(-0.5 * t.square())  # CF of N(0, 1), also the window
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("w", w * phi, persistent=False)

    def directions(self, K, device):
        """Unit directions [K, S] and the target's characteristic function on them."""
        A = torch.randn(K, self.num_slices, device=device)
        A = A / A.norm(dim=0, keepdim=True)  # shared by all strata
        if self.target == "gaussian":
            return A, self.phi
        n_ax = min(K, int(round(self.axis_frac * self.num_slices)))
        if n_ax > 0:
            axes = torch.randperm(K, device=device)[:n_ax]
            A = torch.cat([A[:, : self.num_slices - n_ax], torch.eye(K, device=device)[:, axes]], dim=1)
        return A, self.target_cf(A)

    def target_cf(self, A):
        """Characteristic function along unit directions A: [T] for the Gaussian, [S, T] for Laplace."""
        if self.target == "gaussian":
            return self.phi
        # prod_k 1 / (1 + (t a_k)^2 / 2), in logs
        return torch.exp(-torch.log1p(0.5 * A.t().square()[:, :, None] * self.t.square()).sum(1))  # [S, T]

    def _one(self, e, A, phi=None):
        """phi=None uses the target's CF on A."""
        if phi is None:
            phi = self.target_cf(A)
        M = e.size(0)
        if M > self.max_tokens:
            e = e[torch.randperm(M, device=e.device)[: self.max_tokens]]
            M = self.max_tokens
        x = (e @ A).unsqueeze(-1) * self.t
        err = (x.cos().mean(0) - phi).square() + x.sin().mean(0).square()
        stat = err @ self.w
        if self.scale_by_n:
            stat = stat * M
        return stat.mean()

    def forward(self, e, strata=None):
        """e: [M, K] projected tokens; strata: [M] or None."""
        with torch.autocast(device_type=e.device.type, enabled=False):  # cos/sin in fp32
            e = e.float()
            A, phi = self.directions(e.size(1), e.device)
            if strata is None:
                self.last_active = self.last_present = 1
                return self._one(e, A, phi)
            losses, present = [], 0
            for g in strata.unique():
                eg = e[strata == g]
                present += 1
                if eg.size(0) >= self.m_min:  # skip strata with too few tokens
                    losses.append(self._one(eg, A, phi))
            self.last_active, self.last_present = len(losses), present
            if not losses:
                return e.sum() * 0.0
            return torch.stack(losses).mean()
