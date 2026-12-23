"""The candidate backbones, frozen (2026-12-12; ChromBPNet added and initialisation matched to the authors' code on 2026-12-21). Each maps one-hot DNA (N, 4, in_len) to features (N, d) and is the
published architecture at the published input length, ported layer by layer from the authors' code; nothing here is
open to the search. The output layer is not part of the backbone (base/recipe.py).

scbasset   calico/scBasset  make_model + basenji conv_block / conv_tower / dense_block; 1,344 bp; d = 32 (the bottleneck)
crested    aertslab/CREsted  tl/zoo/_dilated_cnn.py dilated_cnn (defaults); 2,114 bp; d = 512
cherimoya  jmschrei/cherimoya 0.2.0: stem conv k21 + GELU, nine Cheri blocks (the package's own classes, imported), then
           the mean over the central 1,000 bp, which is the input of its count head; 2,114 bp; d = 128
aitac      smaslova/AI-TAC  aitac.py ConvNet: three conv + pool + batch-norm layers and two dense layers of 1,000; 251 bp;
           d = 1,000 (its last Linear(1000, n cell types) is the output layer)
dreamrnn   de-Boer-Lab/random-promoter-dream-challenge-2022 benchmarks/atac-seq/dream_rnn.py; 2,114 bp; d = 320
chrombpnet kundajelab/chrombpnet training/models/chrombpnet_with_bias_model.py bpnet_model (the network without the bias
           model), defaults of the pipeline: 512 filters, 8 dilated layers; 2,114 bp; d = 512
Keras BatchNorm eps 1e-3 is kept for the Keras models. Dropout layers sit inside the backbones at their published
rates. Initial weights follow the authors' code too: scBasset he_normal; ChromBPNet and DREAM-RNN the Keras defaults
(Glorot uniform, zero bias; LSTM: orthogonal recurrent weights, forget-gate bias 1); AI-TAC the PyTorch defaults, as it
was written in PyTorch; Cherimoya by its own package.
The models that have a base-resolution output as published (chrombpnet, dreamrnn, cherimoya) also give tracks(x): the
features per position, (N, d, L), from which their profile output is computed; PROFILE below says how.
Checked against the authors' code with the weights copied over (model_check/): see base_model_plan.md, section 1.7."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

BN = lambda c: nn.BatchNorm1d(c, eps=1e-3, momentum=0.1)


def he_normal_(w):                                         # Keras he_normal: truncated normal, variance 2 / fan_in
    fan_in = w[0].numel(); std = (2.0 / fan_in) ** 0.5 / 0.87962566103423978
    return nn.init.trunc_normal_(w, 0.0, std, -2 * std, 2 * std)


def keras_default_(m):                                     # Keras Conv1D / Dense defaults: Glorot uniform, zero bias
    nn.init.xavier_uniform_(m.weight)
    if m.bias is not None: nn.init.zeros_(m.bias)
    return m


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


class CrestedDilated(nn.Module):
    def __init__(s, c=512, n=8):
        super().__init__(); s.d = c; s.in_len = 2114
        s.first = nn.Sequential(nn.Conv1d(4, c, 5, padding=2, bias=False), BN(c), nn.GELU(), nn.Dropout(0.1))
        s.convs = nn.ModuleList([nn.Sequential(nn.Conv1d(c, c, 3, dilation=2 ** i, bias=False), BN(c), nn.ReLU()) for i in range(1, n + 1)])
        s.do = nn.Dropout(0.1)

    def forward(s, x):
        x = s.first(x)
        for cv in s.convs:
            u = cv(x); k = (x.shape[2] - u.shape[2]) // 2; x = s.do(u + x[:, :, k:x.shape[2] - k])       # valid conv, cropped residual
        return x.mean(2)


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


BACKBONES = {"scbasset": ScBasset, "crested": CrestedDilated, "cherimoya": Cherimoya, "aitac": AITAC, "dreamrnn": DreamRNN, "chrombpnet": ChromBPNet}
# The profile output as published, from tracks(x) of (N, d, L): a convolution of kernel 75 to one channel per task, then
# the central 1,000 positions. (padding of that convolution, how the 1,000 are taken)
PROFILE = {"chrombpnet": (0, "all: 1,074 - 74 = 1,000"), "dreamrnn": (0, "centre crop of 2,040"), "cherimoya": (37, "positions 557 to 1,557 of 2,114")}

if __name__ == "__main__":
    for k, f in BACKBONES.items():
        m = f().eval(); y = m(torch.zeros(2, 4, m.in_len))
        print(k, "input", m.in_len, "features", tuple(y.shape), f"{sum(p.numel() for p in m.parameters()):,} parameters")


class CapyCheriBlock(nn.Module):
    """Cherimoya's Cheri block (cherimoya/cheri.py at 8e4283f, pure PyTorch): a 3-tap dilated depthwise conv, a per-example
    layer norm over the whole (length, channel) plane, then an MLP (C -> 2C -> C, tanh GELU) added back with scale 0.15."""

    def __init__(self, channels, dilation=1, expansion=2, residual_scale=0.15, eps=1e-3):
        super().__init__()
        self.dilation, self.residual_scale, self.eps = dilation, residual_scale, eps
        self.conv_weight = nn.Parameter(torch.empty(3, channels))
        self.linear1 = nn.Linear(channels, expansion * channels, bias=False)
        self.linear2 = nn.Linear(expansion * channels, channels, bias=False)
        self.activation = nn.GELU(approximate="tanh")
        for w in (self.conv_weight, self.linear1.weight, self.linear2.weight):
            nn.init.trunc_normal_(w, std=0.02)

    def forward(self, x):                      # x: (B, C, L)
        c = x.shape[1]
        y = F.conv1d(x, self.conv_weight.t().unsqueeze(1).to(x.dtype), padding=self.dilation, dilation=self.dilation, groups=c)
        flat = y.reshape(y.shape[0], -1).float()
        y = ((flat - flat.mean(1, keepdim=True)) * (flat.var(1, keepdim=True, unbiased=False) + self.eps).rsqrt())
        y = y.reshape(x.shape).to(x.dtype).transpose(1, 2)
        y = self.linear2(self.activation(self.linear1(y))).transpose(1, 2)
        return x + y * self.residual_scale


def capy_group_norm(channels, groups=8):
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class CapyStandardizedConv1d(nn.Conv1d):
    """CAPYBARA's weight-standardised 'same' convolution."""

    def __init__(self, cin, cout, k, dilation=1):
        super().__init__(cin, cout, k, padding=0, dilation=dilation, bias=True)
        self.scale = nn.Parameter(torch.ones(cout, 1, 1))

    def forward(self, x):
        w = self.weight
        var = w.var(dim=(1, 2), unbiased=False, keepdim=True)
        fan_in = self.in_channels * self.kernel_size[0]
        w = (w - w.mean(dim=(1, 2), keepdim=True)) * torch.rsqrt(torch.clamp(var * fan_in, min=1e-4)) * self.scale
        total = self.dilation[0] * (self.kernel_size[0] - 1)
        x = F.pad(x, (total // 2, total - total // 2))
        return F.conv1d(x, w.to(x.dtype), self.bias.to(x.dtype), dilation=self.dilation)


class CapyConvBlock(nn.Module):
    """CAPYBARA pre-activation conv block: norm -> GELU -> dropout -> conv."""

    def __init__(self, channels, k, dropout=0.1):
        super().__init__()
        self.norm, self.act, self.drop = capy_group_norm(channels), nn.GELU(), nn.Dropout(dropout)
        self.conv = CapyStandardizedConv1d(channels, channels, k)

    def forward(self, x):
        return self.conv(self.drop(self.act(self.norm(x))))


class CapyHybridAttentionUnit(nn.Module):
    """CAPYBARA CapyHybridAttentionUnit: a residual pair of conv blocks, then pre-norm multi-head self-attention and an MLP."""

    def __init__(self, channels, k=5, heads=4, mlp_ratio=2.0, dropout=0.1, attn_dropout=0.1):
        super().__init__()
        self.conv1, self.conv2 = CapyConvBlock(channels, k, dropout), CapyConvBlock(channels, k, dropout)
        self.attn_norm = capy_group_norm(channels)
        self.attn = nn.MultiheadAttention(channels, heads, dropout=attn_dropout, batch_first=True)
        hidden = max(channels, int(channels * mlp_ratio))
        self.ffn_norm = capy_group_norm(channels)
        self.ffn = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, channels),
                                 nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.conv2(self.conv1(x))
        y = self.attn_norm(x).transpose(1, 2)
        x = x + self.attn(y, y, y, need_weights=False)[0].transpose(1, 2)
        return x + self.ffn(self.ffn_norm(x).transpose(1, 2)).transpose(1, 2)


class CapyEncoder(nn.Module):
    def __init__(self, width=256, n_stages=5):
        super().__init__()
        self.stem = nn.Conv1d(4, width, 21, padding=10)
        nn.init.trunc_normal_(self.stem.weight, std=0.02)
        nn.init.zeros_(self.stem.bias)
        self.blocks = nn.ModuleList([CapyCheriBlock(width) for _ in range(n_stages)])

    def forward(self, x):
        x = F.gelu(self.stem(x), approximate="tanh")
        skips = []
        for block in self.blocks:
            x = block(x)
            skips.append(x)
            x = F.avg_pool1d(x, 2, ceil_mode=True)
        return x, skips


class CapyBottleneck(nn.Module):
    def __init__(self, width=256, depth=3):
        super().__init__()
        self.cheri = CapyCheriBlock(width)
        self.units = nn.Sequential(*[CapyHybridAttentionUnit(width) for _ in range(depth)])

    def forward(self, x):
        return self.units(self.cheri(x))


class CapyYCountHead(nn.Module):
    """CAPYBARA CapyYCountHead: conv [128, 64] (kernel 5, GroupNorm, GELU, dropout, max-pool 2), adaptive average pool to 4
    bins, MLP [64] with LayerNorm, then one output: ln(total counts + 1)."""

    def __init__(self, width=256, convs=(128, 64), mlp=(64,), k=5, bins=4, dropout=0.1):
        super().__init__()
        layers, c = [], width
        for h in convs:
            layers += [nn.Conv1d(c, h, k, padding=k // 2, bias=False), capy_group_norm(h), nn.GELU(), nn.Dropout(dropout),
                       nn.MaxPool1d(2, ceil_mode=True)]
            c = h
        self.convs, self.bins = nn.Sequential(*layers), bins
        layers, d = [], c * bins
        for h in mlp:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, z):
        return self.mlp(F.adaptive_avg_pool1d(self.convs(z), self.bins).flatten(1))


class CapyGatedSkipFusion(nn.Module):
    """up + 2*sigmoid(W[up; skip])*skip, W a zero-initialised kernel-1 conv, so the gate starts at 1."""

    def __init__(self, width=256):
        super().__init__()
        self.gate = nn.Conv1d(2 * width, width, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, up, skip):
        return up + 2 * torch.sigmoid(self.gate(torch.cat([up, skip], 1))) * skip


class CapyDecoder(nn.Module):
    def __init__(self, width=256, n_stages=5, blocks_per_stage=2):
        super().__init__()
        self.fuse = nn.ModuleList([CapyGatedSkipFusion(width) for _ in range(n_stages)])
        self.blocks = nn.ModuleList([nn.Sequential(*[CapyCheriBlock(width) for _ in range(blocks_per_stage)])
                                     for _ in range(n_stages)])

    def forward(self, z, skips):
        x = z
        for fuse, blocks, skip in zip(self.fuse, self.blocks, reversed(skips)):
            x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
            x = blocks(fuse(x, skip))
        return x


class CapyYNet(nn.Module):
    """The CAPY Y-net, the starting network of the K562 ATAC-seq searches of the EvoLoop paper (Koo and Koo Lab 2026;
    Zenodo 10.5281/zenodo.25330029, 06_k562_atac_campaign/references/capy_original_code/model.py). The classes above are
    that file's, renamed with a Capy prefix and with its constants written out (width 256, 5 stages). Encoder -> bottleneck z
    (67 positions). Count branch: YCountHead on z, here up to its last hidden layer (64-d); the final linear layer is the
    head of model.py. Profile branch: decoder(z, skips) -> per-position features (256, 2114) for the kernel-75 profile conv."""
    def __init__(s):
        super().__init__(); s.d = 64; s.d_tracks = 256; s.in_len = 2114
        s.encoder = CapyEncoder(); s.bottleneck = CapyBottleneck(); s.count_head = CapyYCountHead(); s.decoder = CapyDecoder()
        s.count_head.mlp = s.count_head.mlp[:-1]                             # the last Linear(64, 1) is the head's output layer

    def tracks(s, x):                                                        # -> (decoder features (N, 256, 2114), z)
        z0, skips = s.encoder(x); z = s.bottleneck(z0)
        return s.decoder(z, skips), z

    def pool(s, hz): return s.count_head(hz[1])

    def forward(s, x):                                                       # count features only; the decoder is not run
        return s.count_head(s.bottleneck(s.encoder(x)[0]))
