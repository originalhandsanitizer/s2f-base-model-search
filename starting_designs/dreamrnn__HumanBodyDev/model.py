"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: DREAM-RNN (de-Boer-Lab/random-promoter-dream-challenge-2022 benchmarks/atac-seq/dream_rnn.py), 2,114 bp."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = True                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
def keras_default_(m):                                     # Keras Conv1D / Dense defaults: Glorot uniform, zero bias
    nn.init.xavier_uniform_(m.weight)
    if m.bias is not None: nn.init.zeros_(m.bias)
    return m


class DreamRNN(nn.Module):
    def __init__(s, c=320, hid=320):
        super().__init__(); s.d = c; s.in_len = 2114
        s.c1 = nn.ModuleList([nn.Conv1d(4, c // 2, k, padding=k // 2) for k in (9, 15)])
        s.lstm = nn.LSTM(c, hid, batch_first=True, bidirectional=True)
        s.c2 = nn.ModuleList([nn.Conv1d(2 * hid, c // 2, k, padding=k // 2) for k in (9, 15)])
        s.do1, s.do2 = nn.Dropout(0.2), nn.Dropout(0.5)
        for cv in list(s.c1) + list(s.c2): keras_default_(cv)
        for n, p in s.lstm.named_parameters():             # Keras LSTM: Glorot uniform, orthogonal, one bias (forget gate 1)
            if n.startswith("weight_ih"): nn.init.xavier_uniform_(p)
            elif n.startswith("weight_hh"): nn.init.orthogonal_(p)
            else:
                nn.init.zeros_(p)
                if n.startswith("bias_ih"): p.data[hid:2 * hid] = 1.0
                else: p.requires_grad_(False)              # Keras has no second bias: kept at zero, not trained

    def tracks(s, x):
        h = torch.cat([s.do1(F.relu(cv(x))) for cv in s.c1], 1)
        with torch.autocast("cuda", enabled=False):
            h, _ = s.lstm(h.float().transpose(1, 2))
        h = h.transpose(1, 2)
        return s.do2(torch.cat([s.do1(F.relu(cv(h))) for cv in s.c2], 1))

    def pool(s, h): return h.mean(2)

    def forward(s, x): return s.pool(s.tracks(x))


Backbone = DreamRNN
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state.
    profile_logits: per-position features (N, d, L) -> (N, n_states, 1000), the central 1,000 positions."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states); self.profile = nn.Conv1d(d, n_states, 75, padding=0)
        keras_default_(self.out); keras_default_(self.profile)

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
