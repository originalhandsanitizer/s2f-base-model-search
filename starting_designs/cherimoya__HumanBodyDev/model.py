"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: Cherimoya 0.2.0 (jmschrei/cherimoya): stem + nine Cheri blocks, mean over the central 1,000 bp, 2,114 bp."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = True                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
class Cherimoya(nn.Module):
    def __init__(s, c=128, n=9):
        super().__init__(); s.d = c; s.in_len = 2114
        from cherimoya.cherimoya import Cherimoya as _C
        m = _C(n_filters=c, n_layers=n, signal_groups=[1], n_control_tracks=0, compile=False, verbose=False)
        s.iconv, s.igelu, s.blocks = m.iconv, m.igelu, m.blocks
        s.lo, s.hi = (s.in_len - 1000) // 2, (s.in_len + 1000) // 2

    def tracks(s, x):
        h = s.igelu(s.iconv(x)).transpose(1, 2).contiguous()                 # (N, L, C), as the package's forward
        for b in s.blocks: h = b(h)
        return h.transpose(1, 2).contiguous()

    def pool(s, h): return h[:, :, s.lo:s.hi].float().mean(2)

    def forward(s, x): return s.pool(s.tracks(x))


Backbone = Cherimoya
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state.
    profile_logits: per-position features (N, d, L) -> (N, n_states, 1000), the central 1,000 positions."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states); self.profile = nn.Conv1d(d, n_states, 75, padding=37)
        nn.init.trunc_normal_(self.out.weight, std=0.02); nn.init.zeros_(self.out.bias); nn.init.trunc_normal_(self.profile.weight, std=0.02); nn.init.zeros_(self.profile.bias)
        self.lw0 = nn.Parameter(torch.ones(n_states)); self.lw1 = nn.Parameter(torch.ones(n_states))

    def forward(self, features):
        return self.out(features)

    def profile_logits(self, tracks):
        p = self.profile(tracks); k = (p.shape[2] - 1000) // 2
        return p[:, :, k:k + 1000]
# EVOLVE-BLOCK-END


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = Backbone(); self.head = Head(self.backbone.d, N_STATES)

    def forward(self, x):
        h = self.backbone.tracks(x); return self.head(self.backbone.pool(h)), self.head.profile_logits(h)


def build_model():
    return Model()
