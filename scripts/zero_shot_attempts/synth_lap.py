#!/usr/bin/env python
"""Synthetic check of the Laplace SIGReg target.

A new day's embedding is the reference (independent Laplace or Gaussian marginals in K dimensions) rotated by Q0.
A rotation R is fitted from the identity by minimising SIGReg alone.
Prints the residual |Q0 R - I| / |Q0 - I|: 1 = nothing undone, 0 = all undone.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.jepa.sigreg import SIGReg


def rot(K, ang, g):
    S = torch.randn(K, K, generator=g) * ang / K**0.5
    return torch.linalg.matrix_exp(S - S.t())


def run(world, target, axis_frac, K, ang, steps=400, n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    s = torch.distributions.Laplace(0.0, 2**-0.5).sample((n, K)) if world == "laplace" else torch.randn(n, K)
    Q0 = rot(K, ang, g)
    y = s @ Q0
    S = torch.zeros(K, K, requires_grad=True)
    sig = SIGReg(target=target, axis_frac=axis_frac)
    opt = torch.optim.Adam([S], lr=0.01)
    torch.manual_seed(seed)
    for _ in range(steps):
        R = torch.linalg.matrix_exp(S - S.t())
        loss = sig(y @ R)
        opt.zero_grad()
        loss.backward()
        opt.step()
    R = torch.linalg.matrix_exp(S - S.t()).detach()
    I = torch.eye(K)
    return float((Q0 @ R - I).norm() / (Q0 - I).norm())


if __name__ == "__main__":
    torch.set_num_threads(4)
    rows = []
    for K in (16, 128):
        for ang in (0.3, 1.0):
            for world, target, af in (
                ("gaussian", "gaussian", 0.5),
                ("laplace", "gaussian", 0.5),
                ("laplace", "laplace", 0.0),
                ("laplace", "laplace", 0.5),
            ):
                r = [run(world, target, af, K, ang, seed=sd) for sd in (0, 1, 2)]
                rows.append(dict(K=K, angle=ang, world=world, target=target, axis_frac=af, residual=r))
                print(
                    f"K {K:3d} angle {ang:.1f} | {world:8s} embedding, {target:8s} target, axis slices {af:.1f} | "
                    f"residual {sum(r) / 3:.3f} ({', '.join(f'{v:.3f}' for v in r)})",
                    flush=True,
                )
    json.dump(rows, open("logs/lap/synth_lap.json", "w"), indent=1)
