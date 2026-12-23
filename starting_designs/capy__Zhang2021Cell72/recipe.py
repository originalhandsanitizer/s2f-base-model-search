"""How the model is trained: the loss, the optimisers, the schedule, the augmentation and the
training settings. adapter/run.py calls these; every block below is open to the search. The values here are the starting
recipe (capy)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# EVOLVE-BLOCK-START name=loss kind=structure role=loss
def mnll(logits, counts):
    """Multinomial negative log-likelihood of the observed insertions per base given the profile logits, per peak and
    state: (N, n_states). The same quantity as ChromBPNet's multinomial_nll and bpnet-lite's MNLLLoss."""
    logp = F.log_softmax(logits, -1)
    return -(torch.lgamma(counts.sum(-1) + 1) - torch.lgamma(counts + 1).sum(-1) + (counts * logp).sum(-1))


def loss_fn(pred, target, counts, profile_logits, profile_counts, model):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts in the peak.
    profile_logits, profile_counts: (N, n_states, 1000), insertions per base in the central 1,000 bp. model: the network.
    As published (Cherimoya): per output, profile and count loss weighted by the learned weights lw0 and lw1 of the head
    (1 / (2 lw^2)), plus (log lw)^2 while the weights are still trained; summed over outputs (here: cell states)."""
    h = model.head; prof = mnll(profile_logits, profile_counts).mean(0); cnt = ((pred - target) ** 2).mean(0)
    loss = (prof / (2 * h.lw0 ** 2)).sum() + (cnt / (2 * h.lw1 ** 2)).sum()
    if h.lw0.requires_grad: loss = loss + (torch.log(h.lw0) ** 2).sum() + (torch.log(h.lw1) ** 2).sum()
    return loss
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=optimizer kind=structure role=optimizer
def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once.
    As published: Muon for 2-D weights of the backbone with both sides of 16 or more, AdamW for the rest, SGD with momentum for the two loss weights."""
    muon, adam, lw = [], [], []
    for name, p in model.named_parameters():
        (lw if name.endswith(("lw0", "lw1")) else muon if p.ndim == 2 and min(p.shape) >= 16 and not name.startswith("head.") else adam).append(p)
    return [torch.optim.Muon(muon, lr=0.025, weight_decay=0.03), torch.optim.AdamW(adam, lr=0.001, weight_decay=0.0),
            torch.optim.SGD(lw, lr=0.001, weight_decay=0.0, momentum=0.9)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=schedule kind=structure role=schedule
def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list.
    As published: 2 warm-up epochs, then cosine decay for Muon and AdamW; the loss weights keep a constant rate after warm-up."""
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, ConstantLR, SequentialLR
    warm = 2 * steps_per_epoch; total = max(warm + 1, epochs * steps_per_epoch); out = []
    for i, o in enumerate(optimizers):
        after = ConstantLR(o, factor=1.0, total_iters=1) if i == 2 else CosineAnnealingLR(o, T_max=total - warm, eta_min=1e-5)
        out.append(SequentialLR(o, [LinearLR(o, start_factor=0.01, total_iters=warm), after], milestones=[warm]))
    return out


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    if len(optimizers) > 2:                            # as published: the loss weights are frozen once their gradient is small
        lw = [p for g in optimizers[2].param_groups for p in g["params"]]
        if lw and lw[0].requires_grad and lw[0].grad is not None and float(lw[0].grad.abs().mean()) < 1:
            for p in lw: p.requires_grad_(False)
    if score > memory.get("best", -1e9):
        memory["best"], memory["since_best"] = score, 0
        return False
    memory["since_best"] = memory.get("since_best", 0) + 1
    return False                                       # as published: all epochs are run, the best one is kept
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=augmentation kind=structure role=augmentation
def augment(codes, in_len, train):
    """codes: (N, 2178) uint8 bases (A C G T N = 0..4) centred on the peak. In training returns (codes (N, in_len), shift,
    flip): the window the model sees, by how many bp it was moved (at most 32: the profile data reach that far), and
    which sequences were reverse-complemented ((N,) bool). Outside training: the centred window only."""
    start = (codes.shape[1] - in_len) // 2
    if not train:
        return codes[:, start:start + in_len]
    shift = int(torch.randint(-32, 33, (1,)))
    x = codes[:, start + shift:start + shift + in_len]
    flip = torch.rand(x.shape[0], device=x.device) < 0.5
    x = torch.where(flip[:, None], torch.where(x < 4, 3 - x, x).flip(1), x)
    return x, shift, flip
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=training kind=params role=training
TRAINING = {
    "epochs": 50,                 # passes over the training peaks
    "batch_size": 64,            # peaks per training step
    "grad_clip": 0.0,            # largest gradient norm; 0 = no clipping
    "ema_decay": 0.999,            # running average of the weights; 0 = off. When on, the averaged weights are the ones scored
    "keep_best": True,          # score the weights of the epoch with the best progress score, not the last epoch
    "amp": True,               # bfloat16 mixed precision
}
# EVOLVE-BLOCK-END
