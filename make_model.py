"""Writes base/model.py for one search: the model file, self-contained, so that the study file of the search (CAMEO
format) holds the whole model code. The backbone block is the published architecture, copied from s2f/trunks.py; it is
closed in the A-line (brief: space.roles.backbone = fixed) and open in the B-line. The head block is open in both.
Usage: make_model.py MODEL N_STATES OUT [profile]     MODEL = scbasset | chrombpnet | cherimoya | aitac | dreamrnn | crested | capy | open
With "profile" (chrombpnet, dreamrnn, cherimoya: the models with a base-resolution output as published) the model returns
a pair: the counts (N, n_states) and profile logits (N, n_states, 1000), from a convolution of kernel 75 on the
per-position features, as in the authors' code, with one output channel per cell state instead of one.
The output layers start as in the authors' code: scBasset he_normal, ChromBPNet and DREAM-RNN Glorot uniform, Cherimoya
truncated normal (std 0.02); biases zero. AI-TAC: PyTorch defaults, as published."""
import ast, os, sys
name, n_states, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; profile = len(sys.argv) > 4 and sys.argv[4] in ("profile", "pooled") and sys.argv[4]
assert not profile or name in ("chrombpnet", "dreamrnn", "cherimoya", "capy", "open"), "only chrombpnet, dreamrnn, cherimoya, capy and open have a profile output"
assert name != "capy" or profile, "the CAPY Y-net is a profile model: call with profile"
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "trunks.py")).read()
tree = ast.parse(src); seg = {n.name if hasattr(n, "name") else n.targets[0].id: ast.get_source_segment(src, n) for n in tree.body
                              if isinstance(n, (ast.ClassDef, ast.Assign, ast.FunctionDef))}
lines = src.splitlines()
def cls(k):                                                # the class with the comment lines right above it
    n = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == k); a = n.lineno - 1
    while a > 0 and lines[a - 1].lstrip().startswith("#"): a -= 1
    return "\n".join(lines[a:n.end_lineno])
NEED = {"scbasset": ["BN", "he_normal_", "BasenjiGELU", "ScBasset"], "crested": ["BN", "CrestedDilated"], "cherimoya": ["Cherimoya"],
        "aitac": ["AITAC"], "capy": ["CapyCheriBlock", "capy_group_norm", "CapyStandardizedConv1d", "CapyConvBlock", "CapyHybridAttentionUnit", "CapyEncoder", "CapyBottleneck", "CapyYCountHead", "CapyGatedSkipFusion", "CapyDecoder", "CapyYNet"], "dreamrnn": ["keras_default_", "DreamRNN"], "chrombpnet": ["keras_default_", "ChromBPNet"]}
ABOUT = {"scbasset": "scBasset (calico/scBasset make_model + basenji blocks), 1,344 bp, bottleneck 32",
         "crested": "CREsted dilated CNN (aertslab/CREsted tl/zoo/_dilated_cnn.py, defaults), 2,114 bp",
         "cherimoya": "Cherimoya 0.2.0 (jmschrei/cherimoya): stem + nine Cheri blocks, mean over the central 1,000 bp, 2,114 bp",
         "aitac": "AI-TAC (smaslova/AI-TAC aitac.py ConvNet up to its last hidden layer), 251 bp",
         "dreamrnn": "DREAM-RNN (de-Boer-Lab/random-promoter-dream-challenge-2022 benchmarks/atac-seq/dream_rnn.py), 2,114 bp",
         "chrombpnet": "ChromBPNet without its bias model (kundajelab/chrombpnet bpnet_model, pipeline defaults: 512 filters, 8 dilated layers), 2,114 bp",
         "capy": "CAPY Y-net (starting network of the EvoLoop K562 ATAC-seq searches, Zenodo 10.5281/zenodo.25330029): encoder, attention bottleneck, count branch from the bottleneck, decoder with gated skips, 2,114 bp",
         "open": "a plain small convolutional network: the starting point of the from-scratch search"}
if name == "open" and profile:
    body = '''class Backbone(nn.Module):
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
        return self.pool(self.tracks(x))'''
elif name == "open":
    body = '''class Backbone(nn.Module):
    """One-hot DNA (N, 4, in_len) -> features (N, d). `in_len` (16 to 2114 bp, centred on the peak) and `d` are attributes."""
    def __init__(self, width=128, in_len=1024):
        super().__init__(); self.d = width; self.in_len = in_len
        block = lambda i, o, k, p: nn.Sequential(nn.Conv1d(i, o, k, padding=k // 2), nn.BatchNorm1d(o), nn.GELU(), nn.MaxPool1d(p))
        self.net = nn.Sequential(block(4, width, 15, 4), block(width, width, 7, 4), block(width, width, 5, 4), block(width, width, 5, 4))

    def forward(self, x):
        return self.net(x).mean(-1)'''
else:
    parts = [cls(k) if k[0].isupper() and k != "BN" else seg[k] for k in NEED[name]]
    body = "\n\n\n".join(parts) + "\n\n\nBackbone = %s" % NEED[name][-1]
INIT = {'scbasset': 'he_normal_(self.out.weight); nn.init.zeros_(self.out.bias)', 'chrombpnet': 'keras_default_(self.out)', 'dreamrnn': 'keras_default_(self.out)', 'cherimoya': 'nn.init.trunc_normal_(self.out.weight, std=0.02); nn.init.zeros_(self.out.bias)'}
PINIT = {"chrombpnet": "keras_default_(self.profile)", "dreamrnn": "keras_default_(self.profile)",
         "cherimoya": "nn.init.trunc_normal_(self.profile.weight, std=0.02); nn.init.zeros_(self.profile.bias)",
         "capy": "nn.init.trunc_normal_(self.profile.weight, std=0.02); nn.init.zeros_(self.profile.bias)", "open": "pass"}
PPAD = {"chrombpnet": 0, "dreamrnn": 0, "cherimoya": 37, "capy": 37, "open": 37}
# Cherimoya's two learned loss weights per output (lw0 profile, lw1 count), as in its package; the loss of the recipe uses them
NP = "1" if profile == "pooled" else "n_states"                 # pooled: one profile track for the insertions of all cell states added up (as published: one track)
LW = "\n        self.lw0 = nn.Parameter(torch.ones(%s)); self.lw1 = nn.Parameter(torch.ones(n_states))" % NP if name in ("cherimoya", "capy") else ""
ret = "F.softplus(self.out(features))" if name == "crested" else "self.out(features)"
init = ("; " + INIT[name]) if name in INIT else ""
DT = "256" if name == "capy" else "d"                          # CAPY: the profile conv reads the decoder (256 channels), the count layer the 64-d count features
if profile:
    head = f'''class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state.
    profile_logits: per-position features (N, d, L) -> (N, n_states, 1000), the central 1,000 positions."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states); self.profile = nn.Conv1d({DT}, {NP}, 75, padding={PPAD[name]})
        {INIT.get(name, "pass")}; {PINIT[name]}{LW}

    def forward(self, features):
        return {ret}

    def profile_logits(self, tracks):
        p = self.profile(tracks); k = (p.shape[2] - 1000) // 2
        return p[:, :, k:k + 1000]'''
    fwd = "h = self.backbone.tracks(x); return self.head(self.backbone.pool(h)), self.head.profile_logits(%s)" % ("h[0]" if name == "capy" else "h")
else:
    head = f'''class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states){init}

    def forward(self, features):
        return {ret}'''
    fwd = "return self.head(self.backbone(x))"
open(out, "w").write(f'''"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: {ABOUT[name]}."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = {n_states}                                       # training cell states of this dataset
PROFILE = {('pooled' if profile == 'pooled' else bool(profile))!r}                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
{body}
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
{head}
# EVOLVE-BLOCK-END


class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = Backbone(); self.head = Head(self.backbone.d, N_STATES)

    def forward(self, x):
        {fwd}


def build_model():
    return Model()
''')
