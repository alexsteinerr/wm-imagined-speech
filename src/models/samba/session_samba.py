"""Samba encoder with one input layer per session."""

import torch
import torch.nn as nn

from .samba import SambaConfig, SambaEncoder


class SessionFrameEmbed(nn.Module):
    """One Linear(C_s * F, d) per session. C_s may differ; 0 means the region is absent."""

    def __init__(self, channel_counts, frame_len, hop, d_model, dropout):
        super().__init__()
        self.channel_counts = list(channel_counts)
        self.frame_len, self.hop, self.d_model = frame_len, hop, d_model
        self.layers = nn.ModuleDict(
            {str(s): nn.Linear(c * frame_len, d_model) for s, c in enumerate(self.channel_counts) if c > 0}
        )
        self.drop = nn.Dropout(dropout)
        self._sid = None

    def bind(self, session_ids):
        self._sid = session_ids

    def frames(self, x):
        """[B, C, T] -> stacked frames [B, N, C, F]."""
        return x.unfold(-1, self.frame_len, self.hop).permute(0, 2, 1, 3)

    def forward(self, x):
        fr = self.frames(x)
        B, N, _, Fl = fr.shape
        sid = self._sid
        if sid is None:  # single session
            sid = torch.zeros(B, dtype=torch.long, device=x.device)
        out = fr.new_zeros(B, N, self.d_model)
        for s in sid.unique().tolist():
            c = self.channel_counts[s]
            if c == 0:  # region absent
                continue
            idx = (sid == s).nonzero(as_tuple=True)[0]
            u = fr[idx, :, :c, :].reshape(idx.numel(), N, c * Fl)
            out = out.index_copy(0, idx, self.layers[str(s)](u).to(out.dtype))
        return self.drop(out)


class DaySessionFrameEmbed(SessionFrameEmbed):
    """Identity-init Linear(C_s, C_max) per session + softsign, then a shared Linear(C_max * F, d)."""

    def __init__(self, channel_counts, frame_len, hop, d_model, dropout):
        nn.Module.__init__(self)
        self.channel_counts = list(channel_counts)
        self.frame_len, self.hop, self.d_model = frame_len, hop, d_model
        self.width = max(self.channel_counts)
        self.layers = nn.ModuleDict()
        for s, c in enumerate(self.channel_counts):
            if c > 0:
                lin = nn.Linear(c, self.width)
                with torch.no_grad():
                    lin.weight.copy_(torch.eye(self.width, c))
                    lin.bias.zero_()
                self.layers[str(s)] = lin
        self.shared = nn.Linear(self.width * frame_len, d_model)
        self.drop = nn.Dropout(dropout)
        self._sid = None

    def forward(self, x):
        """The shared projection runs as a strided conv1d with the same weights."""
        B, C, T = x.shape
        sid = self._sid if self._sid is not None else torch.zeros(B, dtype=torch.long, device=x.device)
        outs, order = [], []
        for s in sid.unique().tolist():
            idx = (sid == s).nonzero(as_tuple=True)[0]
            c = self.channel_counts[s]
            if c == 0:
                outs.append(x.new_zeros(idx.numel(), T, self.width))
            else:
                outs.append(self.layers[str(s)](x[idx, :c].transpose(1, 2)))
            order.append(idx)
        h = torch.cat(outs)[torch.argsort(torch.cat(order))]  # back to batch order
        h = torch.nn.functional.softsign(h).transpose(1, 2)
        w = self.shared.weight.view(self.d_model, self.width, self.frame_len)  # as a conv kernel
        y = torch.nn.functional.conv1d(h, w.to(h.dtype), self.shared.bias.to(h.dtype), stride=self.hop)
        return self.drop(y.transpose(1, 2))


INPUT_LAYERS = {"linear": SessionFrameEmbed, "day": DaySessionFrameEmbed}


class SessionSambaEncoder(SambaEncoder):
    def __init__(self, channel_counts, cfg: SambaConfig, input_layer: str = "linear"):
        super().__init__(1, cfg)  # builds a FrameEmbed that is replaced below
        self.channel_counts = list(channel_counts)
        self.embed = INPUT_LAYERS[input_layer](
            self.channel_counts, cfg.frame_len, cfg.frame_hop, cfg.d_model, cfg.dropout
        )

    def forward(self, x, lengths=None, token_mask=None, return_intermediate=False, session_ids=None):
        self.embed.bind(session_ids)
        return super().forward(x, lengths, token_mask, return_intermediate)
