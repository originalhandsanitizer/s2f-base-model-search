# Task: find the best training recipe for a fixed DNA-to-accessibility model on one dataset

## The problem

A sequence-to-function model reads a DNA sequence centred on an ATAC-seq peak and predicts how accessible that peak is
in each of __S__ cell states of __DATASET__ (__ABOUT__). There is no cell-state input: the states are the model's
outputs. The backbone of this search is __MODEL__, a published architecture, and it is closed: its layers, widths and
input length stay exactly as published. Everything else about how it is trained is open.

The purpose is a fair comparison between six published backbones: each gets a search like this one on each of four
datasets, with the same budget, so that none wins or loses because of a training recipe that suited another. The
starting recipe is the backbone's own published training, as far as it carries over to this target.

**What this is for: a light-weight model.** The project is developing a light-weight sequence-to-function model for
accessibility across the human body, one that a single laboratory can train and run on one GPU. This search chooses
its base. Keep what you add in that spirit: a head or a training method that makes the model much larger, slower or
more costly to train works against the purpose, even though there is no limit on parameters or on training time.
`parameters` and `training_minutes` are shown after every run; of two designs with about the same deviation r, the
smaller and faster one is the better one.

## The data

- Peaks: about 146,000 for training, from the training folds. Stored window 2,178 bp; the model
  sees `in_len` bp from its centre (fixed by the backbone), so a training shift can be at most (2178 - in_len) // 2 bp.
- Target per peak and state: log1p(count x factor); the factor gives every state the same total depth. The raw
  insertion counts are also passed to the loss.
- Background: one non-peak window per training peak, matched in GC content, is in the training set with its observed
  (mostly low) counts. Peaks and background windows are mixed in every batch.
- Profile (designs with `PROFILE = True` in base/model.py): the model returns (counts (N, __S__), profile logits
  (N, __S__, 1000)) for the central 1,000 bp, and the loss also gets the observed insertions per base and state.
  The stored profiles reach 32 bp beyond the window, so a profile design can shift by at most 32 bp.

## What is open

- `head` (base/model.py): features (N, d) -> (N, __S__).
- base/recipe.py: `loss` (loss_fn), `optimizer` (make_optimizers: any optimisers, any parameter groups, covering every
  parameter once), `schedule` (make_schedulers, stepped per training step; end_of_epoch, which may change learning
  rates or end the training), `augmentation` (augment), `training` (epochs, batch_size, grad_clip, ema_decay,
  keep_best, amp).
- Every run is a full training of the length the design itself asks for; there is no time limit on a training.
- **Training time is shown and matters.** After every run you see `training_minutes` (training alone),
  `seconds_per_epoch`, `epochs_run` and `run_minutes` (training plus scoring). The search itself should be fast: of two
  designs with about the same deviation r, the faster one is the better one, and a change that makes training clearly
  longer has to earn it with a clear gain. Time is not part of the score.

## The score

**Deviation r** on 10,000 fixed peaks of the validation fold, higher is better: the states x peaks matrices of
prediction and target, each minus its peak means and then its state means, one Pearson r over all entries. It measures
whether the model predicts the differences between cell states at a peak, not the peak's average height. A model whose
outputs are the same for all states scores 0. Also shown: `validation_cross_peak_r` (Pearson across peaks within a
state, mean over states), which is mostly the average height and is high for every reasonable model, and
`training_deviation_r` / `training_cross_peak_r`, the same two scores on 2,000 training peaks. During training
the design sees only a progress score on 2,000 other validation-fold peaks. Run-to-run noise is given in the settings.

**Numbers that are shown and must stay sensible.** Only deviation r is the score, but a design that raises it while
another number falls apart is not an improvement. After every training you are shown, among the diagnostics:

- `validation_cross_peak_r`: should stay close to that of the designs before it.
- `validation_count_r2_peaks_and_background`, with `validation_count_r2_peaks`, `validation_count_r2_background`,
  `validation_count_r_peaks_and_background` and the mean of prediction minus target in peaks and in background. The
  training set holds one background (non-peak) window per peak, and these numbers say whether the design tells peaks
  from background and predicts the right level. An R2 near or below 0, or a large mean difference in background, means
  the design predicts accessibility where there is none.
- for designs with a profile output, `validation_profile_*` (Pearson r and Jensen-Shannon divergence of the per-base
  profile).
- `downstream_*`: variant effects, motif response and transfer to another atlas, on the validation fold.

When you propose a change, say what you expect it to do to these numbers, and when one of them drops clearly after a
change, treat the change as failed even if deviation r rose.

## What does not count

Changing the backbone block; reading the data file in the design's code; anything that depends on the scored peaks.
