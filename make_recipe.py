"""Writes base/recipe.py for one model: the starting training recipe of its search, taken from the model's published
training where our data allow it (candidate table of arch_pilot/base_model_plan.md, section 1). Every block is open to
the search. What could not be kept from the publications, because our target is a pseudobulk peak height per cell state:
  scbasset   published loss is binary cross-entropy per cell; here MSE on log1p(scaled count). 1,000 epochs asked as
             published; the training-time cap ends the run earlier.
  crested    published loss is CREsted's cosine + MSE-log loss on normalised peak heights; here the same two terms on our
             log targets, without its dynamic weighting. Plateau rule and early stopping as published (factor 0.25 after
             5 epochs, stop after 10), on the progress score.
  cherimoya  published loss has a profile term and learned weights between profile and count; here the count term only.
             No GC-matched background regions (the data file has peaks only). Jitter is 32 bp, not 500 (the stored
             window allows 32). Muon for the 2-D weights of the blocks, Adam for the rest, 2 warm-up epochs, cosine.
  aitac      as published: Adam 1e-3, batch 100, 10 epochs, Pearson loss across cell states per peak, best epoch kept,
             no augmentation.
  dreamrnn   published inside the ChromBPNet pipeline (profile + count, Tn5 bias model); here the count term only.
             80 epochs asked as published; the training-time cap may end the run earlier.
  open       B-line starting point: a plain recipe (AdamW 1e-3, one-cycle, MSE, 20 epochs).
  profile    (chrombpnet, dreamrnn, cherimoya; 2026-12-21) the published loss with its profile term: ChromBPNet and
             DREAM-RNN multinomial likelihood + weight x squared error of the log count, Adam 1e-3 (eps 1e-7), batch 64,
             50 / 80 epochs, stop after 5 / 20 epochs without improvement, best epoch kept; Cherimoya its learned loss
             weights, Muon + AdamW + SGD, 2 warm-up epochs, cosine, 20 epochs, stop after 5. Kept from our setting: the
             count target (log1p of the scaled count in the peak), the progress score in place of the validation loss,
             jitter 32 bp, no background regions, no bias model.
Usage: make_recipe.py MODEL OUT [profile COUNT_WEIGHT]"""
import sys
MSE = '''def loss_fn(pred, target, counts):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts."""
    return F.mse_loss(pred, target)'''
COSMSE = '''def loss_fn(pred, target, counts):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts."""
    cos = 1 - F.cosine_similarity(pred, target, dim=1).mean()
    return cos + F.mse_loss(pred, target)'''
PEARSON = '''def loss_fn(pred, target, counts):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts."""
    p = pred - pred.mean(1, keepdim=True); t = target - target.mean(1, keepdim=True)
    return (1 - F.cosine_similarity(p, t, dim=1, eps=1e-6)).sum()                # summed over the batch, as in the authors' pearson_loss'''
ADAM = lambda lr: f'''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.Adam(model.parameters(), lr={lr})]'''
MUON = '''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    muon, adam = [], []
    for name, p in model.named_parameters():
        (muon if p.ndim == 2 and "blocks" in name and "conv_weight" not in name else adam).append(p)
    return [torch.optim.Muon(muon, lr=0.025, weight_decay=0.03), torch.optim.AdamW(adam, lr=0.001, weight_decay=0.0)]'''
SCB_ADAM = '''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.Adam(model.parameters(), lr=0.01, betas=(0.95, 0.9995), eps=1e-7)]   # betas as in the authors' scbasset_train.py; eps 1e-7: the Keras default'''
SCB_STOP = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    return []


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    if score > memory.get("best", -1e9) + 1e-6:
        memory["best"], memory["since_best"] = score, 0
        return False
    memory["since_best"] = memory.get("since_best", 0) + 1
    return memory["since_best"] >= 50                  # as published: stop after 50 epochs without a gain of 1e-6 (there on the AUC, here on the progress score)'''
# DREAM-RNN (ATAC): the one-cycle schedule of the authors' train_modified.py
DR_ADAM = '''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.Adam(model.parameters(), lr=0.0005, eps=1e-7)]          # 0.0005 = the top of the authors' one-cycle schedule; eps 1e-7: the Keras default'''
DR_CYCLE = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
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
    return memory["since_best"] >= 20                   # early stopping after 20 epochs without improvement, as published'''
ADAMW = '''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)]'''
CONST = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    return []


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    return False'''
PLATEAU = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    return []


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    if score > memory.get("best", -1e9):
        memory["best"], memory["since_best"], memory["since_cut"] = score, 0, 0
        return False
    memory["since_best"] = memory.get("since_best", 0) + 1; memory["since_cut"] = memory.get("since_cut", 0) + 1
    if memory["since_cut"] >= 5:                       # divide the learning rate by 4 after 5 epochs without improvement
        for o in optimizers:
            for g in o.param_groups: g["lr"] *= 0.25
        memory["since_cut"] = 0
    return memory["since_best"] >= 10                  # stop after 10'''
WARMCOS = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR
    warm = 2 * steps_per_epoch; total = max(warm + 1, epochs * steps_per_epoch)
    return [SequentialLR(o, [LinearLR(o, start_factor=0.01, total_iters=warm), CosineAnnealingLR(o, T_max=total - warm, eta_min=1e-5)],
                         milestones=[warm]) for o in optimizers]


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    if score > memory.get("best", -1e9):
        memory["best"], memory["since_best"] = score, 0
        return False
    memory["since_best"] = memory.get("since_best", 0) + 1
    return memory["since_best"] >= 5                   # early stopping after 5 epochs without improvement'''
ONECYCLE = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    return [torch.optim.lr_scheduler.OneCycleLR(o, max_lr=[g["lr"] for g in o.param_groups], total_steps=max(2, epochs * steps_per_epoch),
                                                pct_start=0.05, anneal_strategy="cos") for o in optimizers]


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    return False'''
AUG = lambda shift, rc: f'''def augment(codes, in_len, train):
    """codes: (N, 2178) uint8 bases (A C G T N = 0..4) centred on the peak. Returns (N, in_len) codes: the window the
    model sees. In training the window may be shifted (at most (2178 - in_len) // 2 bp) and reverse-complemented."""
    start = (codes.shape[1] - in_len) // 2
    if not train:
        return codes[:, start:start + in_len]
    shift = min({shift}, start)
    start = start + (int(torch.randint(-shift, shift + 1, (1,))) if shift > 0 else 0)
    x = codes[:, start:start + in_len]
    if {rc}:
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip[:, None], torch.where(x < 4, 3 - x, x).flip(1), x)
    return x'''
TR = lambda **k: "TRAINING = {\n" + "".join(f'    "{a}": {b!r},{c}\n' for (a, b), c in zip(k.items(), [
    "                 # passes over the training peaks", "            # peaks per training step", "            # largest gradient norm; 0 = no clipping",
    "            # running average of the weights; 0 = off. When on, the averaged weights are the ones scored",
    "          # score the weights of the epoch with the best progress score, not the last epoch", "               # bfloat16 mixed precision",
    "            # False: one fixed random order of the training regions, the same in every epoch (as in the authors' code); True or absent: a new order every epoch"])) + "}"
# ---- profile recipes (2026-12-21): for the models with a base-resolution output as published. loss_fn gets the profile too.
MNLL = '''def mnll(logits, counts):
    """Multinomial negative log-likelihood of the observed insertions per base given the profile logits, per peak and
    state: (N, n_states). The same quantity as ChromBPNet's multinomial_nll and bpnet-lite's MNLLLoss."""
    logp = F.log_softmax(logits, -1)
    return -(torch.lgamma(counts.sum(-1) + 1) - torch.lgamma(counts + 1).sum(-1) + (counts * logp).sum(-1))'''
PLOSS = lambda w: MNLL + f'''


COUNT_WEIGHT = {w}                                   # ChromBPNet's rule on this dataset: median total count of a training peak / 10, at least 1


def loss_fn(pred, target, counts, profile_logits, profile_counts, model):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts in the peak.
    profile_logits, profile_counts: (N, n_states, 1000), insertions per base in the central 1,000 bp. model: the network.
    As published (ChromBPNet): multinomial likelihood of the profile + COUNT_WEIGHT x squared error of the log count.
    Published for one sample; here the mean over cell states."""
    return mnll(profile_logits, profile_counts).mean() + COUNT_WEIGHT * F.mse_loss(pred, target)'''
KLOSS = MNLL + '''


def loss_fn(pred, target, counts, profile_logits, profile_counts, model):
    """pred, target: (N, n_states), target = log1p(scaled count). counts: (N, n_states) raw insertion counts in the peak.
    profile_logits, profile_counts: (N, n_states, 1000), insertions per base in the central 1,000 bp. model: the network.
    As published (Cherimoya): per output, profile and count loss weighted by the learned weights lw0 and lw1 of the head
    (1 / (2 lw^2)), plus (log lw)^2 while the weights are still trained; summed over outputs (here: cell states)."""
    h = model.head; prof = mnll(profile_logits, profile_counts).mean(0); cnt = ((pred - target) ** 2).mean(0)
    loss = (prof / (2 * h.lw0 ** 2)).sum() + (cnt / (2 * h.lw1 ** 2)).sum()
    if h.lw0.requires_grad: loss = loss + (torch.log(h.lw0) ** 2).sum() + (torch.log(h.lw1) ** 2).sum()
    return loss'''
KADAM = lambda lr: f'''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once."""
    return [torch.optim.Adam(model.parameters(), lr={lr}, eps=1e-7)]           # eps 1e-7: the Keras default the authors train with'''
MUON3 = '''def make_optimizers(model):
    """One or more optimisers; together they must hold every parameter of the model exactly once.
    As published: Muon for the 2-D weights of the blocks, AdamW for the rest, SGD with momentum for the two loss weights."""
    muon, adam, lw = [], [], []
    for name, p in model.named_parameters():
        (lw if name.endswith(("lw0", "lw1")) else muon if p.ndim == 2 and "blocks" in name and "conv_weight" not in name else adam).append(p)
    return [torch.optim.Muon(muon, lr=0.025, weight_decay=0.03), torch.optim.AdamW(adam, lr=0.001, weight_decay=0.0),
            torch.optim.SGD(lw, lr=0.001, weight_decay=0.0, momentum=0.9)]'''
WARMCOS3 = '''def make_schedulers(optimizers, steps_per_epoch, epochs):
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
    return memory["since_best"] >= 5                   # early stopping after 5 epochs without improvement'''
STOP = lambda n: f'''def make_schedulers(optimizers, steps_per_epoch, epochs):
    """Learning-rate schedulers, stepped once after every training step. May be an empty list."""
    return []


def end_of_epoch(epoch, score, optimizers, memory):
    """Called after every epoch with the progress score (deviation r on validation-fold peaks that are not scored).
    `memory` is a dict kept between calls. Return True to end the training."""
    if score > memory.get("best", -1e9):
        memory["best"], memory["since_best"] = score, 0
        return False
    memory["since_best"] = memory.get("since_best", 0) + 1
    return memory["since_best"] >= {n}                   # early stopping after {n} epochs without improvement, as published'''
PAUG = '''def augment(codes, in_len, train):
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
    return x, shift, flip'''
PM = lambda w: {"chrombpnet": (PLOSS(w), KADAM(0.001), STOP(5), PAUG, TR(epochs=50, batch_size=64, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False)),
                "dreamrnn": (PLOSS(w), DR_ADAM, DR_CYCLE, PAUG, TR(epochs=80, batch_size=64, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False)),
                # line B start (not a published model): ChromBPNet's loss, the optimiser and schedule of the count-only open start
                "open": (PLOSS(w), ADAMW, ONECYCLE, PAUG, TR(epochs=20, batch_size=64, grad_clip=1.0, ema_decay=0.0, keep_best=True, amp=True)),
                "cherimoya": (KLOSS, MUON3, WARMCOS3, PAUG, TR(epochs=20, batch_size=64, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False)),
                # CAPY Y-net: the recipe of its train.py (Cherimoya's loss with learned weights; Muon lr 0.025 wd 0.03 for 2-D weights with
                # both sides >= 16, AdamW lr 0.001 for the rest, SGD for the loss weights; 2 warm-up epochs, cosine to 1e-5; 50 epochs, no early stopping, best epoch kept; EMA 0.999; mixed precision)
                "capy": (KLOSS, MUON3.replace('p.ndim == 2 and "blocks" in name and "conv_weight" not in name', 'p.ndim == 2 and min(p.shape) >= 16 and not name.startswith("head.")').replace("the 2-D weights of the blocks", "2-D weights of the backbone with both sides of 16 or more"),
                         WARMCOS3.replace('    return memory["since_best"] >= 5                   # early stopping after 5 epochs without improvement', '    return False                                       # as published: all epochs are run, the best one is kept'),
                         PAUG, TR(epochs=50, batch_size=64, grad_clip=0.0, ema_decay=0.999, keep_best=True, amp=True))}
M = {"scbasset": (MSE, SCB_ADAM, SCB_STOP, AUG(3, True), TR(epochs=1000, batch_size=128, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False)),
     "crested": (COSMSE, ADAM(0.001), PLATEAU, AUG(3, True), TR(epochs=100, batch_size=256, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False)),
     "cherimoya": (MSE, MUON, WARMCOS, AUG(32, True), TR(epochs=20, batch_size=64, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False)),
     "aitac": (PEARSON, ADAM(0.001), CONST, AUG(0, False), TR(epochs=10, batch_size=100, grad_clip=0.0, ema_decay=0.0, keep_best=True, amp=False, shuffle=False)),
     "dreamrnn": (MSE, ADAM(0.001), CONST, AUG(32, True), TR(epochs=80, batch_size=64, grad_clip=0.0, ema_decay=0.0, keep_best=False, amp=False)),
     "open": (MSE, ADAMW, ONECYCLE, AUG(32, True), TR(epochs=20, batch_size=256, grad_clip=1.0, ema_decay=0.0, keep_best=False, amp=True))}
profile = len(sys.argv) > 3 and sys.argv[3] == "profile"
loss, opt, sch, aug, tr = PM(float(sys.argv[4]))[sys.argv[1]] if profile else M[sys.argv[1]]
B = lambda name, kind, role, body: f"# EVOLVE-BLOCK-START name={name} kind={kind} role={role}\n{body}\n# EVOLVE-BLOCK-END\n"
open(sys.argv[2], "w").write(f'''"""How the model is trained: the loss, the optimisers, the schedule, the augmentation and the
training settings. adapter/run.py calls these; every block below is open to the search. The values here are the starting
recipe ({sys.argv[1]})."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

''' + "\n\n".join([B("loss", "structure", "loss", loss), B("optimizer", "structure", "optimizer", opt),
                    B("schedule", "structure", "schedule", sch), B("augmentation", "structure", "augmentation", aug), B("training", "params", "training", tr)]))
