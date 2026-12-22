#!/usr/bin/env python
"""synth_lap.py at the real projector width (K = 128), with more tokens and more steps."""

import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.models.jepa.sigreg import SIGReg
from synth_lap import rot

torch.set_num_threads(6)
rows = []
for world, target in (("gaussian", "gaussian"), ("laplace", "laplace")):
    for lr, steps in ((0.003, 1500), (0.01, 1500)):
        res = []
        for seed in (0, 1):
            g = torch.Generator().manual_seed(seed)
            K, n = 128, 20000
            s = torch.distributions.Laplace(0.0, 2**-0.5).sample((n, K)) if world == "laplace" else torch.randn(n, K)
            Q0 = rot(K, 0.3, g)
            y = s @ Q0
            S = torch.zeros(K, K, requires_grad=True)
            sig = SIGReg(target=target, axis_frac=0.5, max_tokens=4096)
            opt = torch.optim.Adam([S], lr=lr)
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: 0.5 * (1 + math.cos(math.pi * i / steps)))
            torch.manual_seed(seed)
            for i in range(steps):
                loss = sig(y @ torch.linalg.matrix_exp(S - S.t()))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sch.step()
            R = torch.linalg.matrix_exp(S - S.t()).detach()
            res.append(float((Q0 @ R - torch.eye(K)).norm() / (Q0 - torch.eye(K)).norm()))
        rows.append(dict(world=world, target=target, lr=lr, steps=steps, residual=res))
        print(
            f"{world:8s} embedding, {target:8s} target | lr {lr} cosine, {steps} steps, 4096 tokens/step | "
            f"residual {sum(res) / len(res):.3f} ({', '.join(f'{v:.3f}' for v in res)})",
            flush=True,
        )
json.dump(rows, open(Path(__file__).resolve().parents[2] / "logs/lap/synth_lap_long.json", "w"), indent=1)
