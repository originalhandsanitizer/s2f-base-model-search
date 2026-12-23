"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: scBasset (calico/scBasset make_model + basenji blocks), 1,344 bp, bottleneck 32."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = False                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
BN = lambda c: nn.BatchNorm1d(c, eps=1e-3, momentum=0.1)


def he_normal_(w):                                         # Keras he_normal: truncated normal, variance 2 / fan_in
    fan_in = w[0].numel(); std = (2.0 / fan_in) ** 0.5 / 0.87962566103423978
    return nn.init.trunc_normal_(w, 0.0, std, -2 * std, 2 * std)


class BasenjiGELU(nn.Module):                              # scBasset uses the sigmoid approximation
    def forward(s, x): return torch.sigmoid(1.702 * x) * x


class ScBasset(nn.Module):
    def __init__(s, seq_len=1344, bottleneck=32):
        super().__init__(); s.d = bottleneck; s.in_len = seq_len
        cb = lambda i, o, k, p: nn.Sequential(BasenjiGELU(), nn.Conv1d(i, o, k, padding=k // 2, bias=False), BN(o),
                                              nn.MaxPool1d(p, ceil_mode=True) if p > 1 else nn.Identity())
        layers, i, f, L = [cb(4, 288, 17, 3)], 288, 288.0, int(np.ceil(seq_len / 3))
        for _ in range(6):                                 # conv_tower(filters_init=288, filters_mult=1.122, repeat=6)
            o = int(np.round(f)); layers.append(cb(i, o, 5, 2)); i = o; f *= 1.122; L = int(np.ceil(L / 2))
        layers.append(cb(i, 256, 1, 1)); s.tower = nn.Sequential(*layers)
        s.dense = nn.Sequential(BasenjiGELU(), nn.Flatten(), nn.Linear(L * 256, bottleneck, bias=False), BN(bottleneck), nn.Dropout(0.2), BasenjiGELU())
        for m in s.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)): he_normal_(m.weight)

    def forward(s, x): return s.dense(s.tower(x))


Backbone = ScBasset
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states); he_normal_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, features):
        return self.out(features)
# EVOLVE-BLOCK-END


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = Backbone(); self.head = Head(self.backbone.d, N_STATES)

    def forward(self, x):
        return self.head(self.backbone(x))


def build_model():
    return Model()
