import logging
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..samba.samba import SambaConfig
from ..samba.session_samba import SessionSambaEncoder
from .sigreg import SIGReg

logger = logging.getLogger(__name__)

SPAN_SCALES = ((1, 3), (4, 7), (8, 15))  # in frames
SPAN_PROBS = (0.3, 0.4, 0.3)
DEPTH_TARGETS = ("ln_sg", "std")
RECON_SOURCES = ("predictor", "encoder")
CTC_VIEWS = ("masked", "full")
MV_ALIGNS = ("segments", "ctc")


@dataclass
class JEPAConfig:
    lamb: float = 0.05
    recon_weight: float = 0.5
    mask_ratio: float = 0.5
    structured_mask: bool = True
    pred_space: str = "proj"  # projector space ("ln" collapses)
    mask_bins: bool = True  # frames overlap, so also hide the shared bins
    pred_depths: tuple = (2, 3)  # 1-indexed block outputs
    depth_target: str = "ln_sg"  # detached and layer-normed; "std" is the old loss and collapses
    pred_layers: int = 2
    depth_pred_layers: int = 1
    pred_heads: int = 4
    pred_dropout: float = 0.1
    max_frames: int = 1024
    stop_grad: bool = False
    stratified_sigreg: bool = True
    d_proj: int = 128
    proj_hidden: int = 512
    num_slices: int = 256
    knots: int = 17
    m_min: int = 64
    max_tokens_per_stratum: int = 1024
    sigreg_scale_by_n: bool = True
    sigreg_target: str = "gaussian"  # or "laplace"
    sigreg_axis_frac: float = 0.5  # laplace: fraction of slices on coordinate axes
    pred_weight: float = 1.0
    recon_source: str = "predictor"  # "encoder": reconstruct from the masked encoder output
    ctc_weight: float = 0.0  # CTC on labelled trials
    ctc_classes: int = 41  # 39 phonemes + SIL + blank
    ctc_blank: int = 0
    ctc_view: str = "masked"
    # multi-view term: pull trials with the same text together
    mv_weight: float = 0.0
    mv_segments: int = 4
    mv_align: str = "segments"  # "ctc": compare phoneme by phoneme after forced alignment
    mv_align_warmup: int = 500  # steps before switching to "ctc"
    input_layer: str = "linear"  # "day": identity-init layer per session + shared projection
    # temporal tie: SIGReg's per-token marginal is rotation-invariant, the time structure is not.
    # Pulls each day's mean and lagged covariances towards the mean of its stratum. The gradient
    # only reaches the per-session input layers and is rescaled in pretrain_jepa.py to
    # tie_ratio x the main loss's gradient norm. 0 = off.
    tie_ratio: float = 0.0
    tie_lags: tuple = (0, 1, 2, 4, 8)  # in tokens of 80 ms
    tie_momentum: float = 0.95  # EMA of each day's statistics
    tie_warmup: int = 250  # steps of EMA only
    tie_min_tokens: int = 64  # per day and batch


def sample_token_mask(frame_lengths, n_frames, ratio, structured=True, rng=None):
    """[B, N] bool, True = hide. Draws spans of 1-3 / 4-7 / 8-15 frames until about `ratio` of the valid
    frames are hidden; one frame always stays visible. structured=False hides single frames instead.
    """
    rng = rng or np.random.default_rng()
    lens = frame_lengths.detach().cpu().tolist()
    mask = np.zeros((len(lens), n_frames), dtype=bool)

    for i, L in enumerate(lens):
        L = int(min(L, n_frames))
        if L < 2:
            continue
        cap = max(1, L // 4)
        target = int(np.clip(round(ratio * L), 1, L - 1))
        if not structured:
            mask[i, rng.choice(L, target, replace=False)] = True
            continue
        count, guard = 0, 0
        while count < target and guard < 200:
            lo, hi = SPAN_SCALES[rng.choice(len(SPAN_SCALES), p=SPAN_PROBS)]
            w = int(min(rng.integers(lo, hi + 1), cap, L - 1))
            s = int(rng.integers(0, L - w + 1))
            mask[i, s : s + w] = True
            count, guard = int(mask[i, :L].sum()), guard + 1
        if mask[i, :L].all():
            mask[i, int(rng.integers(0, L))] = False
    return torch.from_numpy(mask)


@torch.no_grad()
def ctc_viterbi_align(logp, flen, targets, tlen, blank=0):
    """Forced alignment: most likely CTC path of each trial.
    logp [B, N, C], flen [B], targets [B, U] padded, tlen [B].
    Returns [B, N]: index of the target token each frame emits, -1 for blank, padding or infeasible trials.
    """
    B, N, _ = logp.shape
    dev = logp.device
    U = max(1, targets.size(1))
    S = 2 * U + 1
    ext = torch.full((B, S), blank, dtype=torch.long, device=dev)
    if targets.size(1):
        ext[:, 1::2] = targets
    slen = 2 * tlen + 1
    sidx = torch.arange(S, device=dev)[None]
    s_ok = sidx < slen[:, None]
    ext_m2 = torch.cat([torch.full((B, 2), -1, dtype=torch.long, device=dev), ext[:, :-2]], 1)
    skip_ok = (ext != blank) & (ext != ext_m2)  # label differs from the one two back
    NEG = -1e30
    emit = logp.float().gather(2, ext[:, None, :].expand(B, N, S))
    alpha = torch.full((B, S), NEG, device=dev)
    alpha[:, 0] = emit[:, 0, 0]
    alpha[:, 1] = torch.where(tlen > 0, emit[:, 0, 1], torch.full_like(emit[:, 0, 1], NEG))
    alpha = alpha.masked_fill(~s_ok, NEG)
    pad1 = torch.full((B, 1), NEG, device=dev)
    pad2 = torch.full((B, 2), NEG, device=dev)
    bp = torch.zeros((B, N, S), dtype=torch.uint8, device=dev)
    for t in range(1, N):
        a1 = torch.cat([pad1, alpha[:, :-1]], 1)
        a2 = torch.cat([pad2, alpha[:, :-2]], 1).masked_fill(~skip_ok, NEG)
        best, arg = torch.stack([alpha, a1, a2], -1).max(-1)
        live = (t < flen)[:, None]
        alpha = torch.where(live, (best + emit[:, t]).masked_fill(~s_ok, NEG), alpha)
        bp[:, t] = torch.where(live, arg, torch.zeros_like(arg)).to(torch.uint8)
    last = slen - 1
    end_a = alpha.gather(1, last[:, None]).squeeze(1)
    end_b = alpha.gather(1, (last - 1).clamp(min=0)[:, None]).squeeze(1)
    s = torch.where((end_b > end_a) & (tlen > 0), last - 1, last)
    feasible = torch.maximum(end_a, end_b) > NEG / 2
    tok = torch.full((B, N), -1, dtype=torch.long, device=dev)
    for t in range(N - 1, -1, -1):
        live = (t < flen) & feasible
        tok[:, t] = torch.where(live & (s % 2 == 1), (s - 1) // 2, torch.full_like(s, -1))
        if t > 0:
            step = bp[:, t].long().gather(1, s[:, None]).squeeze(1)
            s = torch.where(t < flen, s - step, s)
    return tok


class Predictor(nn.Module):
    """Small transformer from visible states + mask tokens to the states at masked frames."""

    def __init__(self, d, n_layers, n_heads, max_len, dropout):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(d))
        nn.init.normal_(self.mask_token, std=0.02)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(
            d, n_heads, 4 * d, dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.tr = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, h, token_mask, pad_mask):
        N = h.size(1)
        if N > self.pos.num_embeddings:
            raise ValueError(f"{N} frames > predictor max_frames={self.pos.num_embeddings}")
        x = torch.where(token_mask[..., None], self.mask_token.to(h.dtype).expand_as(h), h)
        x = x + self.pos(torch.arange(N, device=h.device))[None]
        return self.norm(self.tr(x, src_key_padding_mask=pad_mask))  # True = padding


def make_projector(d_in, d_hidden, d_out):
    return nn.Sequential(
        nn.Linear(d_in, d_hidden),
        nn.LayerNorm(d_hidden),
        nn.GELU(),
        nn.Linear(d_hidden, d_hidden),
        nn.LayerNorm(d_hidden),
        nn.GELU(),
        nn.Linear(d_hidden, d_out),
    )


def hidden_bins(token_mask, T, frame_len, hop):
    """[B, N] token mask -> [B, T] bins covered by a masked frame."""
    k = torch.ones(1, 1, frame_len, device=token_mask.device)
    h = F.conv_transpose1d(token_mask.float().unsqueeze(1), k, stride=hop).squeeze(1) > 0
    return F.pad(h, (0, T - h.size(1)))[:, :T]


def _ln_mse(pred, tgt, sel):
    p = F.layer_norm(pred.float(), pred.shape[-1:])
    t = F.layer_norm(tgt.float(), tgt.shape[-1:])
    return (p - t).square().mean(-1)[sel].sum() / sel.sum().clamp(min=1)


def _std_mse(pred, tgt, sel, valid):
    """Old depth loss (depth_target="std"). It collapses, only kept to reproduce early runs."""
    t, p = tgt.float(), pred.float()
    with torch.no_grad():
        sd = t[valid].std(0).clamp(min=1e-4)
    return ((p - t) / sd).square().mean(-1)[sel].sum() / sel.sum().clamp(min=1)


class RegionJEPA(nn.Module):

    def __init__(self, region, channel_counts, cfg: SambaConfig, jcfg: JEPAConfig | None = None):
        """channel_counts[s] is the input width of session s (0 = region absent)."""
        super().__init__()
        self.region, self.cfg = region, cfg
        self.jcfg = j = jcfg or JEPAConfig()
        n_blocks = cfg.n_enc_layers + cfg.n_dec_layers
        if any(not 1 <= k < n_blocks for k in j.pred_depths):
            raise ValueError(f"pred_depths must be intermediate depths in [1, {n_blocks - 1}]")
        if j.depth_target not in DEPTH_TARGETS:
            raise ValueError(f"depth_target must be one of {DEPTH_TARGETS}, got {j.depth_target!r}")
        if j.recon_source not in RECON_SOURCES:
            raise ValueError(f"recon_source must be one of {RECON_SOURCES}, got {j.recon_source!r}")
        if j.ctc_view not in CTC_VIEWS:
            raise ValueError(f"ctc_view must be one of {CTC_VIEWS}, got {j.ctc_view!r}")
        if j.mv_align not in MV_ALIGNS:
            raise ValueError(f"mv_align must be one of {MV_ALIGNS}, got {j.mv_align!r}")
        if j.mv_weight > 0 and j.mv_align == "ctc" and j.ctc_weight <= 0:
            raise ValueError("mv_align='ctc' aligns views with the CTC head: needs ctc_weight > 0")
        self._mv_steps = 0  # for the alignment warm-up
        d = cfg.d_model
        self.channel_counts = list(channel_counts)
        self.encoder = SessionSambaEncoder(self.channel_counts, cfg, j.input_layer)
        self.predictor = Predictor(d, j.pred_layers, j.pred_heads, j.max_frames, j.pred_dropout)
        self.depth_predictors = nn.ModuleDict(
            {
                str(k): Predictor(d, j.depth_pred_layers, j.pred_heads, j.max_frames, j.pred_dropout)
                for k in j.pred_depths
            }
        )
        self.projector = make_projector(d, j.proj_hidden, j.d_proj)
        self.recon_heads = nn.ModuleDict(  # per session, because the channel count varies
            {str(s): nn.Linear(d, c * cfg.frame_len) for s, c in enumerate(self.channel_counts) if c > 0}
        )
        # phoneme head, not part of encoder_state_dict()
        self.ctc_head = nn.Linear(d, j.ctc_classes) if j.ctc_weight > 0 else None
        self.sigreg = SIGReg(
            j.num_slices,
            j.knots,
            3.0,
            j.sigreg_scale_by_n,
            j.m_min,
            j.max_tokens_per_stratum,
            j.sigreg_target,
            j.sigreg_axis_frac,
        )
        self._tie_ema, self._tie_group, self._tie_steps = {}, {}, 0  # per day: [mean, C_lag...] and stratum
        total = sum(p.numel() for p in self.parameters())
        keep = sum(p.numel() for p in self.encoder.parameters())
        logger.info("RegionJEPA[%s] parameters - total %s, kept encoder %s", region, f"{total:,}", f"{keep:,}")
        if j.pred_depths:
            logger.info(
                "RegionJEPA[%s] depth predictors at %s, depth_target=%s", region, tuple(j.pred_depths), j.depth_target
            )
        logger.info(
            "RegionJEPA[%s] objective: (1-%.2f)*(%.2f*pred + depth + %.2f*recon[%s]) + %.2f*SIGReg"
            " + %.2f*CTC[attempted speech, %s view]",
            region,
            j.lamb,
            j.pred_weight,
            j.recon_weight,
            j.recon_source,
            j.lamb,
            j.ctc_weight,
            j.ctc_view,
        )

    def encoder_state_dict(self):
        """The only weights stage 2 uses."""
        return {k: v.detach().cpu() for k, v in self.encoder.state_dict().items()}

    def tie_stats(self, e_all, valid, keys):
        """Per day: [mean (K,), lagged covariances (K, K) for tau in tie_lags]."""
        j, out = self.jcfg, {}
        for k in keys.unique().tolist():
            rows = (keys == k).nonzero(as_tuple=True)[0]
            v = valid[rows]
            n0 = int(v.sum())
            if n0 < j.tie_min_tokens:
                continue
            e = e_all[rows].float()
            vf = v[..., None].float()
            mu = (e * vf).sum((0, 1)) / n0
            ec = (e - mu) * vf
            st = [mu]
            for tau in j.tie_lags:
                if tau == 0:
                    X = Y = ec[v]
                else:
                    m = v[:, :-tau] & v[:, tau:]
                    if int(m.sum()) < 16:
                        st = None
                        break
                    X, Y = ec[:, :-tau][m], ec[:, tau:][m]
                st.append(X.t() @ Y / X.size(0))
            if st is not None:
                out[k] = st
        return out

    def tie_term(self, e_all, valid, session_ids, strata):
        """(surrogate, detached statistic for logging). The surrogate has the gradient of
        mean((S_day - T_stratum)^2) at this batch's estimate, with the deviation taken from the EMA.
        """
        j = self.jcfg
        keys = session_ids.long() * 4 + strata.long() % 4  # day x behaviour
        st = self.tie_stats(e_all, valid, keys)
        groups = {}
        with torch.no_grad():
            for k, v in st.items():
                g = int(strata[(keys == k).nonzero(as_tuple=True)[0][0]])
                self._tie_group[k] = g
                if k not in self._tie_ema:
                    self._tie_ema[k] = [t.detach().clone() for t in v]
                else:
                    for a, t in zip(self._tie_ema[k], v):
                        a.mul_(j.tie_momentum).add_(t.detach(), alpha=1 - j.tie_momentum)
            for k, g in self._tie_group.items():
                groups.setdefault(g, []).append(k)
            tgt = {
                g: [torch.stack([self._tie_ema[k][i] for k in ks]).mean(0) for i in range(len(self._tie_ema[ks[0]]))]
                for g, ks in groups.items()
                if len(ks) > 1
            }
        sur = torch.zeros((), device=e_all.device, dtype=torch.float32)
        stat, n = 0.0, 0
        for k, v in st.items():
            g = self._tie_group[k]
            if g not in tgt:
                continue
            for t, a, T in zip(v, self._tie_ema[k], tgt[g]):
                dv = (a - T).detach()
                sur = sur + 2.0 * (t * dv).sum() / dv.numel()
                stat += float(dv.square().mean())
            n += 1
        if n:
            sur, stat = sur / (n * (len(j.tie_lags) + 1)), stat / (n * (len(j.tie_lags) + 1))
        self._tie_steps += 1
        return sur, (stat if n else float("nan")), n

    @staticmethod
    def segment_means(e, valid, K):
        """Mean of the valid tokens in K equal time segments, e [B, N, D] -> [B, K, D]."""
        B, N, _ = e.shape
        n = valid.sum(1, keepdim=True).clamp(min=1).float()
        pos = torch.arange(N, device=e.device)[None].float()
        seg = (pos * K / n).floor().long().clamp(max=K - 1)
        w = F.one_hot(seg, K).float() * valid[..., None].float()
        return torch.einsum("bnk,bnd->bkd", w, e.float()) / w.sum(1)[..., None].clamp(min=1)

    @staticmethod
    def token_means(e, tok, U):
        """Mean embedding of the frames aligned to each token."""
        w = F.one_hot(tok.clamp(min=0), U).float() * (tok >= 0)[..., None].float()
        n = w.sum(1)
        return torch.einsum("bnu,bnd->bud", w, e.float()) / n[..., None].clamp(min=1), n > 0

    def multiview_loss(self, e_all, valid, groups, tok=None, n_tok=None):
        """Mean squared distance of each view to its group centroid (groups: -1 = none).
        Views are compared per time segment, or per phoneme token if `tok` is given.
        skill: 0 = no better than random pairing, 1 = identical views.
        """
        zero = torch.zeros((), device=e_all.device, dtype=torch.float32)
        if groups is None or not bool((groups >= 0).any()):
            return zero, zero, zero
        if tok is None:
            s = self.segment_means(e_all, valid, self.jcfg.mv_segments)
            m = torch.ones(s.shape[:2], dtype=torch.bool, device=s.device)
        else:
            s, m = self.token_means(e_all, tok, max(1, int(n_tok.max())))
        num, cnt, used, factor = zero.clone(), 0, [], 0.0
        for g in groups[groups >= 0].unique():
            idx = (groups == g).nonzero(as_tuple=True)[0]
            if tok is not None:
                idx = idx[n_tok[idx] == n_tok[idx].max()]  # same token sequence only
            if idx.numel() < 2:
                continue
            mm = m[idx].all(0)  # tokens every view has
            if not bool(mm.any()):
                continue
            sg = s[idx][:, mm]
            num = num + (sg - sg.mean(0, keepdim=True)).square().mean((-1, -2)).sum()  # summed over views
            cnt += idx.numel()
            used.append((idx, mm))
            factor += (idx.numel() - 1) / (2 * idx.numel()) * idx.numel()
        if not cnt:
            return zero, zero, zero
        loss = num / cnt
        with torch.no_grad():
            pooled = torch.cat([s[i][:, mm].reshape(-1, s.size(-1)) for i, mm in used]).detach()
            base = factor / cnt * 2.0 * pooled.var(0, unbiased=False).mean()
            skill = 1.0 - loss.detach() / base.clamp(min=1e-8)
        return loss, skill, torch.tensor(float(len(used)), device=e_all.device)

    def forward(
        self,
        x,
        lengths,
        session_ids,
        strata,
        phonemes=None,
        phoneme_lengths=None,
        ctc_ok=None,
        mv_groups=None,
        target_session_ids=None,
    ):
        """x [B, C, T]. ctc_ok marks trials with a usable label, mv_groups the multi-view group (-1 = none).
        target_session_ids is the input layer of the unmasked view for --xday-swap; the masked view and the
        CTC term always use session_ids.
        """
        j = self.jcfg
        h_full, flen, pad, inter_full = self.encoder(
            x,
            lengths,
            session_ids=session_ids if target_session_ids is None else target_session_ids,
            return_intermediate=True,
        )
        B, N, _ = h_full.shape
        valid = ~pad

        seed = int(torch.randint(0, 2**31 - 1, (1,)).item())  # follows the torch RNG
        token_mask = (
            sample_token_mask(flen, N, j.mask_ratio, j.structured_mask, np.random.default_rng(seed)).to(x.device)
            & valid
        )
        x_m = x
        if j.mask_bins:  # frames overlap by half, so hide the shared bins too
            hid = hidden_bins(token_mask, x.size(-1), self.cfg.frame_len, self.cfg.frame_hop)
            x_m = x.masked_fill(hid[:, None, :], 0.0)  # zero = the standardised mean
        h_mask, _, _, inter_mask = self.encoder(
            x_m, lengths, token_mask=token_mask, session_ids=session_ids, return_intermediate=True
        )

        sel = token_mask
        tgt = (lambda t: t.detach()) if j.stop_grad else (lambda t: t)

        pred = self.predictor(h_mask, token_mask, pad)
        e_all = self.projector(h_full)

        # baselines for the skill monitors
        st_tok = strata[:, None].expand(B, N)

        def _stratum_mean(t):
            out = torch.zeros_like(t)
            for g in strata.unique():
                m = valid & (st_tok == g)
                if m.any():
                    out[m] = t[m].mean(0)
            return out

        vis = (valid & ~sel).float()[..., None]

        def _trial_base(t):
            m = (t * vis).sum(1, keepdim=True) / vis.sum(1, keepdim=True).clamp(min=1)
            return (t[sel] - m.expand_as(t)[sel]).square().mean()

        if j.pred_space == "proj":
            e_pred = self.projector(pred)
            l_pred = (e_pred.float() - tgt(e_all).float()).square().mean(-1)[sel].sum() / sel.sum().clamp(min=1)
            with torch.no_grad():
                et = e_all.detach().float()
                pred_base_pool = (et[sel] - et[valid].mean(0)).square().mean()  # old baseline
                pred_base = (et[sel] - _stratum_mean(et)[sel]).square().mean()  # per stratum
                pred_base_trial = _trial_base(et)  # per trial
        else:
            l_pred = _ln_mse(pred, tgt(h_full), sel)
            with torch.no_grad():
                tn = F.layer_norm(h_full.detach().float(), h_full.shape[-1:])
                pred_base_pool = (tn[sel] - tn[valid].mean(0)).square().mean()
                pred_base = (tn[sel] - _stratum_mean(tn)[sel]).square().mean()
                pred_base_trial = _trial_base(tn)
        pred_skill = 1.0 - l_pred.detach() / pred_base.clamp(min=1e-8)
        pred_skill_pool = 1.0 - l_pred.detach() / pred_base_pool.clamp(min=1e-8)
        pred_skill_trial = 1.0 - l_pred.detach() / pred_base_trial.clamp(min=1e-8)

        # fp32, bf16 reductions underflow
        l_depth = torch.zeros((), device=h_full.device, dtype=torch.float32)
        for k in j.pred_depths:
            pk = self.depth_predictors[str(k)](inter_mask[k - 1], token_mask, pad)
            if j.depth_target == "ln_sg":
                l_depth = l_depth + _ln_mse(pk, inter_full[k - 1].detach(), sel)
            else:  # "std": old, collapses
                l_depth = l_depth + _std_mse(pk, tgt(inter_full[k - 1]), sel, valid)
        if j.pred_depths:
            l_depth = l_depth / len(j.pred_depths)

        l_recon = torch.zeros((), device=h_full.device, dtype=torch.float32)
        if j.recon_weight > 0:
            frames = self.encoder.embed.frames(x)
            sq = torch.zeros((), device=h_full.device, dtype=torch.float32)
            cnt = 0
            for s in session_ids.unique().tolist():
                c = self.channel_counts[s]
                if c == 0:
                    continue
                idx = (session_ids == s).nonzero(as_tuple=True)[0]
                m = sel[idx]
                if not m.any():
                    continue
                rtarget = frames[idx, :, :c, :].reshape(idx.numel(), N, -1)[m]
                src = pred if j.recon_source == "predictor" else h_mask
                rec = self.recon_heads[str(s)](src[idx][m])
                sq = sq + (rec.float() - rtarget.float()).square().sum()
                cnt += rtarget.numel()
            if cnt:
                l_recon = sq / cnt

        tok_strata = strata[:, None].expand(B, N)[valid]
        e = e_all[valid]
        l_sig = self.sigreg(e, tok_strata if j.stratified_sigreg else None)
        l_ctc = torch.zeros((), device=h_full.device, dtype=torch.float32)
        ctc_frac = torch.zeros((), device=h_full.device, dtype=torch.float32)
        if self.ctc_head is not None and ctc_ok is not None and phonemes is not None and bool(ctc_ok.any()):
            rows = ctc_ok.nonzero(as_tuple=True)[0]
            hc = (h_mask if j.ctc_view == "masked" else h_full)[rows]
            logp = F.log_softmax(self.ctc_head(hc).float(), dim=-1).transpose(0, 1)
            l_ctc = F.ctc_loss(
                logp,
                phonemes[rows].long(),
                flen[rows].long().cpu(),
                phoneme_lengths[rows].long().cpu(),
                blank=j.ctc_blank,
                reduction="mean",
                zero_infinity=True,
            )
            ctc_frac = ctc_frac + rows.numel() / B

        l_mv = mv_skill = mv_n = torch.zeros((), device=h_full.device, dtype=torch.float32)
        mv_aligned = torch.zeros((), device=h_full.device, dtype=torch.float32)
        if j.mv_weight > 0 and mv_groups is not None:
            if self.training:
                self._mv_steps += 1
            use_ctc = (
                j.mv_align == "ctc"
                and self._mv_steps > j.mv_align_warmup
                and self.ctc_head is not None
                and phonemes is not None
                and ctc_ok is not None
            )
            if use_ctc:
                g = mv_groups.masked_fill(~ctc_ok, -1)  # only labelled, uncropped views can be aligned
                rows = (g >= 0).nonzero(as_tuple=True)[0]
                tok = torch.full(valid.shape, -1, dtype=torch.long, device=x.device)
                n_tok = torch.zeros(B, dtype=torch.long, device=x.device)
                if rows.numel():
                    with torch.no_grad():
                        lp = F.log_softmax(self.ctc_head(h_full[rows].detach()).float(), dim=-1)
                        tl = phoneme_lengths[rows].long()
                        tok[rows] = ctc_viterbi_align(lp, flen[rows].long(), phonemes[rows].long(), tl, j.ctc_blank)
                        n_tok[rows] = tl
                    g = g.masked_fill((tok >= 0).sum(1) == 0, -1)  # drop infeasible alignments
                l_mv, mv_skill, mv_n = self.multiview_loss(e_all, valid, g, tok, n_tok)
                mv_aligned = mv_aligned + 1.0
            else:
                l_mv, mv_skill, mv_n = self.multiview_loss(e_all, valid, mv_groups)

        loss = (
            (1 - j.lamb) * (j.pred_weight * l_pred + l_depth + j.recon_weight * l_recon + j.mv_weight * l_mv)
            + j.lamb * l_sig
            + j.ctc_weight * l_ctc
        )
        tie_sur, tie_stat, tie_days = None, float("nan"), 0
        if j.tie_ratio > 0 and self.training:  # same input as SIGReg
            tie_sur, tie_stat, tie_days = self.tie_term(
                e_all, valid, session_ids if target_session_ids is None else target_session_ids, strata
            )
            if self._tie_steps <= j.tie_warmup:
                tie_sur = None

        # collapse monitors
        with torch.no_grad():
            hv = h_full[valid].float()
            if hv.size(0) > 4096:
                hv = hv[torch.randperm(hv.size(0), device=hv.device)[:4096]]
            sv = torch.linalg.svdvals(hv - hv.mean(0))
            p = sv / sv.sum().clamp(min=1e-12)
            erank = torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum())
            ef = e.detach().float()
            emb_std = ef.std(0).mean()  # projector
            feat_std = hv.std(0).mean()  # encoder
            ef_c = ef - ef.mean(0)
            std_proj = ef_c.std(0, unbiased=False).clamp(min=1e-6)
            e_norm = ef_c / std_proj
            C = e_norm.T @ e_norm / max(1, e_norm.size(0) - 1)
            off = C - torch.diag(torch.diag(C))
            cov_off = off.square().sum().sqrt()

        return {
            "loss": loss,
            "pred": l_pred.detach(),
            "pred_base": pred_base,
            "pred_skill": pred_skill,
            "pred_grad": l_pred,  # keeps its graph, for the frame margin
            "pred_base_pool": pred_base_pool,
            "pred_skill_pool": pred_skill_pool,
            "pred_base_trial": pred_base_trial,
            "pred_skill_trial": pred_skill_trial,
            "depth": l_depth.detach(),
            "recon": l_recon.detach(),
            "sigreg": l_sig.detach(),
            "strata_active": torch.tensor(
                float(getattr(self.sigreg, "last_active", float("nan"))), device=h_full.device
            ),
            "strata_present": torch.tensor(
                float(getattr(self.sigreg, "last_present", float("nan"))), device=h_full.device
            ),
            "ctc": l_ctc.detach(),
            "ctc_frac": ctc_frac,
            "mv": l_mv.detach(),
            "mv_skill": mv_skill,
            "mv_groups": mv_n,
            "mv_aligned": mv_aligned,
            "erank": erank,
            "emb_std": emb_std,
            "feat_std": feat_std,
            "cov_off": cov_off,
            **({"tie_sur": tie_sur} if j.tie_ratio > 0 else {}),
            **(
                {
                    "tie_stat": torch.tensor(tie_stat, device=h_full.device),
                    "tie_days": torch.tensor(float(tie_days), device=h_full.device),
                }
                if tie_days
                else {}
            ),
        }
