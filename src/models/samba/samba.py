import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class SambaConfig:
    d_model: int = 256
    n_enc_layers: int = 2
    n_dec_layers: int = 2
    d_state: int = 16
    n_heads: int = 4
    window: int = 32
    dropout: float = 0.15
    causal_attn: bool = False
    use_mamba_ssm: bool = False
    mlp_ratio: int = 4
    frame_len: int = 8
    frame_hop: int = 4
    grad_checkpoint: bool = True  # recompute blocks in the backward pass
    scan_chunk: int = 64  # smaller = less memory


class FrameEmbed(nn.Module):
    def __init__(self, n_channels, frame_len, hop, d_model, dropout):
        super().__init__()
        self.frame_len, self.hop = frame_len, hop
        self.linear = nn.Linear(n_channels * frame_len, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        frames = x.unfold(-1, self.frame_len, self.hop)
        B, C, N, Fl = frames.shape
        frames = frames.permute(0, 2, 1, 3).reshape(B, N, C * Fl)
        return self.drop(self.linear(frames))


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaSSM(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, scan_chunk=64):
        super().__init__()
        d_inner = expand * d_model
        self.d_inner, self.d_state = d_inner, d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.scan_chunk = scan_chunk

        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, self.dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)

        dt = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(1e-3)) + math.log(1e-3)).clamp(min=1e-4)
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def _scan_y(self, dt, A, Bm, Cm, x_in, mask, chunk=64):
        """Selective scan in chunks -> y (B, L, d_inner). Masked frames keep the previous state.
        C is applied here so autograd never stores the states.
        """
        B, L, di = x_in.shape
        ds = A.shape[-1]

        log_dA = dt.unsqueeze(-1) * A
        if mask is not None:
            log_dA = log_dA * mask[..., None, None]  # masked: dA = 1
        dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x_in.unsqueeze(-1)

        pad = (-L) % chunk
        if pad:
            log_dA = F.pad(log_dA, (0, 0, 0, 0, 0, pad))
            dBx = F.pad(dBx, (0, 0, 0, 0, 0, pad))
            Cm = F.pad(Cm, (0, 0, 0, pad))
        nc = (L + pad) // chunk
        log_dA = log_dA.view(B, nc, chunk, di, ds)
        dBx = dBx.view(B, nc, chunk, di, ds)
        Cc = Cm.view(B, nc, chunk, ds)

        # sequential within a chunk, parallel over chunks
        a_cum = torch.exp(torch.cumsum(log_dA, dim=2))  # [B, nc, chunk, di, ds]
        dA = torch.exp(log_dA)
        h = dBx.new_zeros(B, nc, di, ds)
        hs = []
        for t in range(chunk):
            h = dA[:, :, t] * h + dBx[:, :, t]
            hs.append(h)
        h_local = torch.stack(hs, dim=2)
        del hs, dA, dBx, log_dA

        # then carry the state across chunks
        a_end, h_end = a_cum[:, :, -1], h_local[:, :, -1]
        carries = [torch.zeros_like(h_end[:, 0])]
        for c in range(1, nc):
            carries.append(a_end[:, c - 1] * carries[-1] + h_end[:, c - 1])
        carry = torch.stack(carries, dim=1)

        h_full = h_local + a_cum * carry.unsqueeze(2)
        y = torch.einsum("bncds,bncs->bncd", h_full, Cc)  # apply C
        return y.reshape(B, nc * chunk, di)[:, :L]

    def forward(self, x, mask=None):
        """x (B, L, d_model), mask (B, L) with True = valid.
        Masked frames are zeroed, skipped by the recurrence and zeroed in the output.
        """
        B, L, _ = x.shape
        x_in, z = self.in_proj(x).chunk(2, dim=-1)

        if mask is not None:
            mask = mask.to(device=x.device, dtype=torch.bool)
            if mask.shape != (B, L):
                raise ValueError(f"MambaSSM mask shape {tuple(mask.shape)} != (B, L) = ({B}, {L})")
            x_in = x_in * mask[..., None].to(x_in.dtype)

        x_in = self.conv1d(x_in.transpose(1, 2))[..., :L].transpose(1, 2)
        x_in = F.silu(x_in)

        if mask is not None:
            x_in = x_in * mask[..., None].to(x_in.dtype)

        dt, Bm, Cm = self.x_proj(x_in).split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))
        A = -torch.exp(self.A_log.float())

        if self.training and torch.is_grad_enabled():
            y = checkpoint(self._scan_y, dt, A, Bm, Cm, x_in, mask, self.scan_chunk, use_reentrant=False)
        else:
            y = self._scan_y(dt, A, Bm, Cm, x_in, mask, self.scan_chunk)

        y = y + x_in * self.D
        if mask is not None:
            y = y.masked_fill(~mask[..., None], 0.0)
        return self.out_proj(y * F.silu(z))


class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model, n_heads=4, window=32, dropout=0.1, causal=False):
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.window, self.causal = n_heads, window, causal
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, pad_mask=None):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        idx = torch.arange(N, device=x.device)
        diff = idx[None, :] - idx[:, None]
        if self.causal:
            band = (diff <= 0) & (diff > -self.window)
        else:
            band = diff.abs() <= self.window // 2
        mask = band[None, None]
        if pad_mask is not None:
            mask = mask & pad_mask[:, None, None, :]
        mask = mask | torch.eye(N, dtype=torch.bool, device=x.device)[None, None]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class SwiGLU(nn.Module):
    def __init__(self, d, ratio=4):
        super().__init__()
        h = d * ratio
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class SambaBlock(nn.Module):
    def __init__(self, cfg: SambaConfig):
        super().__init__()
        d = cfg.d_model
        self.n1, self.n2, self.n3 = RMSNorm(d), RMSNorm(d), RMSNorm(d)
        if cfg.use_mamba_ssm:
            try:
                from mamba_ssm import Mamba as FastMamba
            except Exception as exc:
                raise ImportError(f"use_mamba_ssm=True but mamba_ssm failed to import: {exc}") from exc
            self.mamba = FastMamba(d_model=d, d_state=cfg.d_state)
        else:
            self.mamba = MambaSSM(d, d_state=cfg.d_state, scan_chunk=cfg.scan_chunk)
        self.attn = SlidingWindowAttention(d, cfg.n_heads, cfg.window, cfg.dropout, cfg.causal_attn)
        self.mlp = SwiGLU(d, cfg.mlp_ratio)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, pad_mask=None):
        if isinstance(self.mamba, MambaSSM):
            x = x + self.drop(self.mamba(self.n1(x), mask=pad_mask))
        else:
            if pad_mask is not None and not bool(pad_mask.all()):
                raise RuntimeError(
                    "use_mamba_ssm=True (FastMamba) does not support strict key "
                    "masking. Set SambaConfig(use_mamba_ssm=False) for JEPA "
                    "pretraining, or pad every batch to equal length so that "
                    "pad_mask is all-True."
                )
            x = x + self.drop(self.mamba(self.n1(x)))
        x = x + self.drop(self.attn(self.n2(x), pad_mask))
        x = x + self.drop(self.mlp(self.n3(x)))
        return x


class SambaEncoder(nn.Module):
    def __init__(self, n_channels, cfg: SambaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = FrameEmbed(n_channels, cfg.frame_len, cfg.frame_hop, cfg.d_model, cfg.dropout)
        self.enc = nn.ModuleList(SambaBlock(cfg) for _ in range(cfg.n_enc_layers))
        self.dec = nn.ModuleList(SambaBlock(cfg) for _ in range(cfg.n_dec_layers))
        self.out_norm = RMSNorm(cfg.d_model)

        # replaces hidden frames in stage 1
        self.mask_token = nn.Parameter(torch.zeros(cfg.d_model))
        nn.init.normal_(self.mask_token, std=0.02)

    def _run_block(self, blk, h, key_valid):
        if self.training and self.cfg.grad_checkpoint:
            return checkpoint(blk, h, key_valid, use_reentrant=False)
        return blk(h, key_valid)

    def forward(self, x, lengths=None, token_mask=None, return_intermediate=False):
        """x (B, C, T); token_mask (B, N), True = hide. Returns h, flen, pad_mask (True = padding)
        and the block outputs if return_intermediate is set.
        """
        B, _, T = x.shape
        if lengths is None:
            lengths = torch.full((B,), T, dtype=torch.long, device=x.device)
        lengths = lengths.to(x.device).long()

        h = self.embed(x)
        N = h.size(1)
        flen = ((lengths - self.cfg.frame_len) // self.cfg.frame_hop + 1).clamp(1, N)

        # blocks expect True = valid, callers get True = padding
        valid = torch.arange(N, device=x.device)[None] < flen[:, None]
        pad_mask = ~valid

        key_valid = valid
        if token_mask is not None:
            token_mask = token_mask.to(device=x.device, dtype=torch.bool)
            if token_mask.shape != valid.shape:
                raise ValueError(
                    f"token_mask shape {tuple(token_mask.shape)} does not match " f"frame shape {tuple(valid.shape)}"
                )
            h = torch.where(token_mask[..., None], self.mask_token.to(h.dtype).expand_as(h), h)
            key_valid = valid & ~token_mask

        intermediates = [] if return_intermediate else None
        for blk in self.enc:
            h = self._run_block(blk, h, key_valid)
            if return_intermediate:
                intermediates.append(h)
        for blk in self.dec:
            h = self._run_block(blk, h, key_valid)
            if return_intermediate:
                intermediates.append(h)

        h = self.out_norm(h)
        h = h.masked_fill(pad_mask[..., None], 0.0)

        if return_intermediate:
            return h, flen, pad_mask, intermediates
        return h, flen, pad_mask
