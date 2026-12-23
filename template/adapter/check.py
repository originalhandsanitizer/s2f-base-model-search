"""The quick check, run in each job before the training: builds the design's model on the CPU, passes four sequences
through it, runs the loss, one backward pass, the optimisers, the schedulers, the augmentation and the end-of-epoch rule.
Seconds. A design that fails here is not trained."""
import json, os, sys
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "base")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    import torch, torch.nn.functional as F
    import recipe as R
    import model as M
    from run import LIMITS, MAX_PARAMS
    torch.set_num_threads(2); torch.manual_seed(0)
    T = R.TRAINING
    bad = ["%s=%r (allowed %s to %s)" % (k, T.get(k), lo, hi) for k, (lo, hi) in LIMITS.items()
           if not (isinstance(T.get(k), (int, float)) and not isinstance(T.get(k), bool) and lo <= T[k] <= hi)]
    assert not bad, "TRAINING outside what the evaluator can run: " + ", ".join(bad)
    model = M.build_model(); bb = model.backbone; S = M.N_STATES; in_len = int(bb.in_len)
    assert 16 <= in_len <= 2114, "in_len must be between 16 and 2114"
    n = sum(p.numel() for p in model.parameters())
    assert not MAX_PARAMS or n <= MAX_PARAMS, "the model has %d parameters; the limit is %d" % (n, MAX_PARAMS)
    codes = torch.randint(0, 4, (4, 2178), dtype=torch.uint8)
    profile = bool(getattr(M, "PROFILE", False)); a = R.augment(codes, in_len, True); b = R.augment(codes, in_len, False)
    if profile:
        assert isinstance(a, tuple) and len(a) == 3, "for a profile model augment must return (codes, shift, flip) in training"
        a, shift, flip = a; b = b[0] if isinstance(b, tuple) else b
        sh = torch.as_tensor(shift).reshape(-1); assert int(sh.abs().max()) <= 32 and len(sh) in (1, 4), "shift: one number or one per peak, at most 32 bp"
        assert tuple(flip.shape) == (4,) and flip.dtype == torch.bool, "flip must be (N,) bool"
    assert tuple(a.shape) == (4, in_len) and tuple(b.shape) == (4, in_len), "augment must return (N, in_len) codes"
    assert int(a.max()) <= 4 and int(a.min()) >= 0, "augment must return codes 0..4"
    pred = model(F.one_hot(a.long(), 5)[..., :4].transpose(1, 2).float())
    counts = torch.rand(4, S) * 50
    if profile:
        assert isinstance(pred, tuple) and len(pred) == 2, "a profile model must return (counts, profile logits)"
        pred, plog = pred; PS = 1 if M.PROFILE == "pooled" else S; assert tuple(plog.shape) == (4, PS, 1000), "profile logits must be (N, %d, 1000), got %s" % (PS, tuple(plog.shape))
        assert tuple(pred.shape) == (4, S), "the model must return (N, n_states), got %s" % (tuple(pred.shape),)
        loss = R.loss_fn(pred.float(), torch.log1p(counts), counts, plog.float(), torch.randint(0, 3, (4, PS, 1000)).float(), model)
    else:
        assert tuple(pred.shape) == (4, S), "the model must return (N, n_states), got %s" % (tuple(pred.shape),)
        loss = R.loss_fn(pred.float(), torch.log1p(counts), counts)
    assert loss.ndim == 0 and torch.isfinite(loss), "loss_fn must return one finite number"
    loss.backward()
    opts = list(R.make_optimizers(model)); assert opts, "make_optimizers must return at least one optimiser"
    got = sum(p.numel() for o in opts for g in o.param_groups for p in g["params"])
    assert got == n, "the optimisers must cover every parameter exactly once (%d of %d)" % (got, n)
    scheds = list(R.make_schedulers(opts, 10, int(T["epochs"])))
    for o in opts: o.step()
    for s in scheds: s.step()
    assert isinstance(bool(R.end_of_epoch(1, 0.1, opts, {})), bool)
    print(json.dumps({"n_params": n, "input_length": in_len, "features": int(bb.d)}))


if __name__ == "__main__":
    main()
