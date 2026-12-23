"""How the model is trained: the loss, the optimisers, the schedule, the augmentation and the
training settings. adapter/run.py calls these; every block below is open to the search. The values here are the starting
recipe (aitac)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# EVOLVE-BLOCK-START name=loss kind=structure role=loss
def loss_fn(pred, target, counts):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts."""
    p = pred - pred.mean(1, keepdim=True); t = target - target.mean(1, keepdim=True)
    return (1 - F.cosine_similarity(p, t, dim=1, eps=1e-6)).sum()                # summed over the batch, as in the authors' pearson_loss
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=optimizer kind=structure role=optimizer
def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.Adam(model.parameters(), lr=0.001)]
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=schedule kind=structure role=schedule
def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    return []


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    return False
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=augmentation kind=structure role=augmentation
def augment(codes, in_len, train):
    """codes: (N, 2178) uint8 bases (A C G T N = 0..4) centred on the peak. Returns (N, in_len) codes: the window the
    model sees. In training the window may be shifted (at most (2178 - in_len) // 2 bp) and reverse-complemented."""
    start = (codes.shape[1] - in_len) // 2
    if not train:
        return codes[:, start:start + in_len]
    shift = min(0, start)
    start = start + (int(torch.randint(-shift, shift + 1, (1,))) if shift > 0 else 0)
    x = codes[:, start:start + in_len]
    if False:
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip[:, None], torch.where(x < 4, 3 - x, x).flip(1), x)
    return x
# EVOLVE-BLOCK-END


# EVOLVE-BLOCK-START name=training kind=params role=training
TRAINING = {
    "epochs": 10,                 # passes over the training peaks
    "batch_size": 100,            # peaks per training step
    "grad_clip": 0.0,            # largest gradient norm; 0 = no clipping
    "ema_decay": 0.0,            # running average of the weights; 0 = off. When on, the averaged weights are the ones scored
    "keep_best": True,          # score the weights of the epoch with the best progress score, not the last epoch
    "amp": False,               # bfloat16 mixed precision
    "shuffle": False,            # False: one fixed random order of the training regions, the same in every epoch (as in the authors' code); True or absent: a new order every epoch
}
# EVOLVE-BLOCK-END
