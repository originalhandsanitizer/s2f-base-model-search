"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: a plain small convolutional network: the starting point of the from-scratch search."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = True                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
class Backbone(nn.Module):
    """One-hot DNA (N, 4, in_len) -> per-position features (N, d, in_len) (`tracks`) and count features (N, d) (`pool`:
    the mean over the central 1,000 bp). `in_len` (1000 to 2114 bp, centred on the peak) and `d` are attributes."""
    def __init__(self, width=128, in_len=2114):
        super().__init__(); self.d = width; self.in_len = in_len
        block = lambda i, o, k: nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU())
        self.net = nn.Sequential(block(4, width, 15), block(width, width, 7), block(width, width, 5), block(width, width, 5))

    def tracks(self, x):
        return self.net(x)

    def pool(self, h):
        k = (h.shape[2] - 1000) // 2
        return h[:, :, k:k + 1000].mean(-1)

    def forward(self, x):
        return self.pool(self.tracks(x))
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state.
    profile_logits: per-position features (N, d, L) -> (N, n_states, 1000), the central 1,000 positions."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states); self.profile = nn.Conv1d(d, n_states, 75, padding=37)
        pass; pass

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
