"""How the model is trained: the loss, the optimisers, the schedule, the augmentation and the
training settings. adapter/run.py calls these; every block below is open to the search. The values here are the starting
recipe (dreamrnn)."""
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


COUNT_WEIGHT = 1.0                                   # ChromBPNet's rule on this dataset: median total count of a training peak / 10, at least 1


def loss_fn(pred, target, counts, profile_logits, profile_counts, model):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts in the peak.
    profile_logits, profile_counts: (N, n_states, 1000), insertions per base in the central 1,000 bp. model: the network.
    As published (ChromBPNet): multinomial likelihood of the profile + COUNT_WEIGHT x squared error of the log count.
    Published for one sample; here the mean over cell states."""
    return mnll(profile_logits, profile_counts).mean() + COUNT_WEIGHT * F.mse_loss(pred, target)
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=optimizer kind=structure role=optimizer
def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.Adam(model.parameters(), lr=0.0005, eps=1e-7)]          # 0.0005 = the top of the authors' one-cycle schedule; eps 1e-7: the Keras default
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=schedule kind=structure role=schedule
def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list.
    As in the authors' train_modified.py (SimpleOneCycleLRSchedule): from top / 25 linearly up to the top over the first
    30% of all steps, then a cosine down to top / 25 / 1e4."""
    total = max(2, epochs * steps_per_epoch); up = 0.3 * total; lo = 1 / 25; end = lo / 1e4
    f = lambda s: lo + (1 - lo) * s / up if s < up else (1 - end) * 0.5 * (1 + math.cos(math.pi * (s - up) / (total - up))) + end
    return [torch.optim.lr_scheduler.LambdaLR(o, f) for o in optimizers]


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    if score > memory.get("best", -1e9):
        memory["best"], memory["since_best"] = score, 0
        return False
    memory["since_best"] = memory.get("since_best", 0) + 1
    return memory["since_best"] >= 20                   # early stopping after 20 epochs without improvement, as published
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
    "epochs": 80,                 # passes over the training peaks
    "batch_size": 64,            # peaks per training step
    "grad_clip": 0.0,            # largest gradient norm; 0 = no clipping
    "ema_decay": 0.0,            # running average of the weights; 0 = off. When on, the averaged weights are the ones scored
    "keep_best": True,          # score the weights of the epoch with the best progress score, not the last epoch
    "amp": False,               # bfloat16 mixed precision
}
# EVOLVE-BLOCK-END
