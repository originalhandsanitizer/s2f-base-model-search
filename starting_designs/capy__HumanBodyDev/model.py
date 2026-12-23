"""The model: backbone, then head. One-hot DNA (N, 4, in_len) -> (N, N_STATES) predicted log1p(scaled count), one value
per training cell state. Backbone: CAPY Y-net (starting network of the EvoLoop K562 ATAC-seq searches, Zenodo 10.5281/zenodo.25330029): encoder, attention bottleneck, count branch from the bottleneck, decoder with gated skips, 2,114 bp."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

N_STATES = 157                                       # training cell states of this dataset
PROFILE = True                                     # True: the model returns (counts, profile logits (N, N_STATES, 1000))


# EVOLVE-BLOCK-START name=backbone kind=structure role=backbone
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


Backbone = CapyYNet
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=head kind=structure role=head
class Head(nn.Module):
    """features (N, d) -> (N, n_states): the predicted log1p(scaled count) of every training cell state.
    profile_logits: per-position features (N, d, L) -> (N, n_states, 1000), the central 1,000 positions."""
    def __init__(self, d, n_states):
        super().__init__(); self.out = nn.Linear(d, n_states); self.profile = nn.Conv1d(256, n_states, 75, padding=37)
        pass; nn.init.trunc_normal_(self.profile.weight, std=0.02); nn.init.zeros_(self.profile.bias)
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
        h = self.backbone.tracks(x); return self.head(self.backbone.pool(h)), self.head.profile_logits(h[0])


def build_model():
    return Model()
