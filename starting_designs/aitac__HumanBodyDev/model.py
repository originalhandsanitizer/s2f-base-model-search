"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: AI-TAC (smaslova/AI-TAC aitac.py ConvNet up to its last hidden layer), 251 bp."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = False                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
class AITAC(nn.Module):
    def __init__(s, num_filters=300):
        super().__init__(); s.d = 1000; s.in_len = 251
        s.layer1_conv = nn.Sequential(nn.Conv2d(1, num_filters, (4, 19)), nn.ReLU())
        s.layer1_process = nn.Sequential(nn.MaxPool2d((1, 3), (1, 3), (0, 1)), nn.BatchNorm2d(num_filters))
        s.layer2 = nn.Sequential(nn.Conv2d(num_filters, 200, (1, 11)), nn.ReLU(), nn.MaxPool2d((1, 4), (1, 4), (0, 1)), nn.BatchNorm2d(200))
        s.layer3 = nn.Sequential(nn.Conv2d(200, 200, (1, 7)), nn.ReLU(), nn.MaxPool2d((1, 4), (1, 4), (0, 1)), nn.BatchNorm2d(200))
        s.layer4 = nn.Sequential(nn.Linear(1000, 1000), nn.ReLU(), nn.Dropout(0.03))
        s.layer5 = nn.Sequential(nn.Linear(1000, 1000), nn.ReLU(), nn.Dropout(0.03))

    def forward(s, x):
        x = F.pad(x.unsqueeze(1), (9, 9)); x = s.layer1_process(s.layer1_conv(x))
        x = s.layer2(F.pad(x, (5, 5))); x = s.layer3(F.pad(x, (3, 3)))
        return s.layer5(s.layer4(x.reshape(x.shape[0], -1)))


Backbone = AITAC
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states)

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
