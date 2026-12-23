"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: ChromBPNet without its bias model (kundajelab/chrombpnet bpnet_model, pipeline defaults: 512 filters, 8 dilated layers), 2,114 bp."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = True                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
def keras_default_(m):                                     # Keras Conv1D / Dense defaults: Glorot uniform, zero bias
    nn.init.xavier_uniform_(m.weight)
    if m.bias is not None: nn.init.zeros_(m.bias)
    return m


class ChromBPNet(nn.Module):
    """bpnet_model of chrombpnet_with_bias_model.py: first conv k21 (valid, ReLU), then n dilated convs k3 (valid, ReLU,
    dilation 2**i for i = 1..n), each added to the centre-cropped input of its layer. Count features: the mean over all
    positions of the last layer (2,114 bp in -> 1,074 positions)."""
    def __init__(s, filters=512, n_dil_layers=8, sequence_len=2114):
        super().__init__(); s.d = filters; s.in_len = sequence_len
        s.first = keras_default_(nn.Conv1d(4, filters, 21))
        s.dil = nn.ModuleList([keras_default_(nn.Conv1d(filters, filters, 3, dilation=2 ** i)) for i in range(1, n_dil_layers + 1)])

    def tracks(s, x):
        x = F.relu(s.first(x))
        for cv in s.dil:
            u = F.relu(cv(x)); k = (x.shape[2] - u.shape[2]) // 2; x = u + x[:, :, k:x.shape[2] - k]
        return x

    def pool(s, h): return h.mean(2)                        # GlobalAvgPool1D over all positions of the last layer

    def forward(s, x): return s.pool(s.tracks(x))


Backbone = ChromBPNet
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
