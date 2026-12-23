"""The fixed evaluator of the rerun (plan section 3.8; written 2026-12-21). The same for every design; a search cannot edit it.

It reads ONE file, saved.pt, written by adapter/run.py at the end of a training:
    state      the weights of the one network that is scored (an average of weights made during training is one network)
    model_py   the architecture file of the design (base/model.py), as text
    recipe_py  the training code of the design, as text: stored for the record, never loaded here
    meta       dataset, seed, training settings, training history
and computes every score from it, in a process of its own:
  1. the architecture file is written to an empty folder and imported from there; the network is built and the weights
     are loaded strictly. Nothing the design ran during training exists in this process.
  2. every prediction is the mean of the sequence and its reverse complement, in 32-bit floats. No shifted copies.
  3. scores on fold0: deviation r and cross-peak r on the 10,000 fixed validation peaks (the search's score), on the
     2,000 progress peaks, and on 2,000 training peaks.
  4. the downstream tests on fold0 (downstream/run_downstream.py): variants, motifs, transfer (the attribution test was removed on
     2026-12-22: it did not follow model quality; plan section 4.3).
  5. the checksum (SHA-256) of saved.pt, the number of parameters, and the count of all numbers in the saved weights
     (parameters plus stored statistics such as those of batch normalisation): recorded, not limited.
Output: eval.json next to saved.pt. With --final: the same on fold1 (test peaks and fold1 variants), written to
eval_final.json. --final is run by a person, once, for the designs that are kept; run.py never calls it.
A model may return (N, n_states), or a pair: that and per-base profile logits (N, n_states, positions).
usage: python evaluate.py <folder with saved.pt> [--final]"""
import hashlib, importlib, json, os, sys, tempfile, time

S2F = os.environ.get("S2F_ROOT") or "/grid/koo/home/yuewu/evo_search/s2f"
DATA = os.environ.get("S2F_DATA_DIR") or f"{S2F}/data"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()


def main():
    folder = os.path.abspath(sys.argv[1]); final = "--final" in sys.argv; fold = "fold1" if final else "fold0"; t0 = time.time()
    import numpy as np, torch, torch.nn.functional as F
    path = f"{folder}/saved.pt"; digest = sha256(path)
    saved = torch.load(path, map_location="cpu", weights_only=False); meta = saved["meta"]; name = meta["dataset"]
    tmp = tempfile.mkdtemp(prefix="s2f_eval_")
    with open(f"{tmp}/model.py", "w") as f: f.write(saved["model_py"])
    sys.path.insert(0, tmp); M = importlib.import_module("model")
    assert os.path.dirname(os.path.abspath(M.__file__)) == tmp, "the architecture file was not loaded from the saved copy"
    dev = torch.device("cuda"); torch.manual_seed(0)
    net = M.build_model(); net.load_state_dict(saved["state"], strict=True); net = net.to(dev).eval()
    n_params = sum(p.numel() for p in net.parameters()); n_saved = sum(v.numel() for v in saved["state"].values())
    in_len = int(net.backbone.in_len)
    out = dict(dataset=name, fold=fold, sha256=digest, parameters=int(n_params), saved_numbers=int(n_saved), input_length=in_len, seed=meta.get("seed"))

    z = np.load(f"{DATA}/{name}.npz", allow_pickle=True); states = [str(s) for s in z["states"]]; role = z["role"]; W = z["seq"].shape[1]
    assert M.N_STATES == len(states), "the model has %d outputs; %s has %d states" % (M.N_STATES, name, len(states))
    COMP = np.array([3, 2, 1, 0, 4], np.uint8)
    one_hot = lambda X: F.one_hot(torch.from_numpy(np.ascontiguousarray(X)).to(dev).long(), 5)[..., :4].transpose(1, 2).float()
    first = lambda o: o[0] if isinstance(o, (tuple, list)) else o
    has_profile = [None]

    def predict(X):                                        # (N, in_len) codes -> (N, n_states)
        with torch.no_grad():
            o = net(one_hot(X)); has_profile[0] = isinstance(o, (tuple, list)); return first(o).float().cpu().numpy()

    def predict_profile(X, cols):                          # -> (N, len(cols), positions), each row sums to 1
        with torch.no_grad():
            p = net(one_hot(X))[1]; p = p[:, [0] * len(cols)] if p.shape[1] == 1 else p[:, cols]     # one pooled track: the same profile for every state
            return torch.softmax(p.float(), -1).cpu().numpy()

    def attribute(X, cols):                                # |input x gradient|, gradient centred over the four bases
        x = one_hot(X).requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):
            o = first(net(x)).float()[:, cols].mean(1).sum(); g, = torch.autograd.grad(o, x)
        return ((g - g.mean(1, keepdim=True)) * x).sum(1).abs().detach().cpu().numpy()

    sys.path.insert(0, f"{S2F}/downstream")
    import run_downstream as RD, tests as TS
    a = (W - in_len) // 2; corr = lambda p, q: float(np.corrcoef(np.asarray(p, np.float64).ravel(), np.asarray(q, np.float64).ravel())[0, 1])

    def scores(idx):
        X = z["seq"][idx][:, a:a + in_len]; P = TS.both(predict, X, 512).T.astype(np.float64); O = z["Y"][:, idx].astype(np.float64)
        if not np.isfinite(P).all(): return None, None
        dc = lambda m: (m - m.mean(0)) - (m - m.mean(0)).mean(1, keepdims=True); A, B = dc(P), dc(O)
        cp = [corr(P[i], O[i]) for i in range(len(states)) if P[i].std() > 0]
        return (corr(A, B) if A.std() > 0 else None), (float(np.mean(cp)) if cp else None)

    def profile_scores(idx):
        # Profile agreement on held-out DNA, for models with a profile output: predicted profile (mean of forward and reverse
        # complement, softmax over the central 1,000 bp) against the observed insertions per base, without smoothing.
        # Pearson r and Jensen-Shannon divergence (natural log, 0 = identical, 0.693 = disjoint) as in Cherimoya's
        # performance.py; ChromBPNet reports the Jensen-Shannon measure. Per cell state: one value per (peak, state) with
        # at least one insertion, then the mean; also over the pairs with 10 or more insertions. States added: per peak,
        # the insertions of all states added up against the predicted profiles weighted by the observed totals.
        f = f"{DATA}/{name}.profile.npy"
        if not os.path.isfile(f): return None
        idx = np.sort(np.asarray(idx)); S = len(states); cols = list(range(S)); pre = f"{DATA}/{name}.profile.{fold}.npz"
        if os.path.isfile(pre):                            # the same peaks, extracted once by s2f/profile_eval.py: one read
            q = np.load(pre); assert np.array_equal(q["idx"], idx), "the extracted profile file holds other peaks"
            obs = q["counts"]; assert obs.shape == (S, len(idx), 1000); get = lambda k: obs[:, k]
        else:                                              # straight from the large file: slow (many small reads)
            mm = np.load(f, mmap_mode="r"); get = lambda k: np.asarray(mm[:, idx[k], 32:1032])
            assert mm.shape[0] == S and mm.shape[1] == len(role) and mm.shape[2] == 1064, "profile file does not match the data file"
        X = z["seq"][idx][:, a:a + in_len]; R, J, T, RA, JA = [], [], [], [], []

        def pear(p, o):
            p = p - p.mean(-1, keepdim=True); o = o - o.mean(-1, keepdim=True)
            return (p * o).sum(-1) / ((p * p).sum(-1).sqrt() * (o * o).sum(-1).sqrt()).clamp_min(1e-30)

        def kl(p, m):
            return torch.where(p > 0, p * torch.log(p / m.clamp_min(1e-300)), torch.zeros_like(p)).sum(-1)

        def jsd(p, o):
            q = o / o.sum(-1, keepdim=True).clamp_min(1); m = 0.5 * (p + q)
            return 0.5 * (kl(p, m) + kl(q, m))

        for i in range(0, len(idx), 64):
            o = torch.from_numpy(np.stack([get(k) for k in range(i, min(i + 64, len(idx)))])).to(dev).double()      # (n, S, 1000)
            xb = X[i:i + 64]; p = (predict_profile(xb, cols) + predict_profile(TS.rc(xb), cols)[:, :, ::-1]) / 2
            p = torch.from_numpy(np.ascontiguousarray(p)).to(dev).double(); t = o.sum(-1)
            R.append(pear(p, o).flatten().cpu()); J.append(jsd(p, o).flatten().cpu()); T.append(t.flatten().cpu())
            oa = o.sum(1); pa = (p * t[..., None]).sum(1) / t.sum(1, keepdim=True).clamp_min(1); keep = (oa.sum(-1) > 0).cpu()
            RA.append(pear(pa, oa).cpu()[keep]); JA.append(jsd(pa, oa).cpu()[keep])
        R, J, T, RA, JA = (torch.cat(v).numpy() for v in (R, J, T, RA, JA)); one, ten = T >= 1, T >= 10
        mean = lambda v: float(np.mean(v)) if len(v) else None
        return {"pearson_per_state": mean(R[one]), "jsd_per_state": mean(J[one]), "pairs": int(one.sum()),
                "pearson_per_state_10_or_more_insertions": mean(R[ten]), "jsd_per_state_10_or_more_insertions": mean(J[ten]), "pairs_10_or_more_insertions": int(ten.sum()),
                "pearson_states_added": mean(RA), "jsd_states_added": mean(JA), "peaks": int(len(RA)), "peaks_asked": int(len(idx))}

    def background_scores(idx, bg_role):
        # Count predictions on peaks and background (non-peak) windows together, after the EvoLoop K562 ATAC searches: a model
        # scored on peaks alone can predict high accessibility where there is none. As many background windows of the same fold
        # as scored peaks, evenly spaced. Target in background as in peaks: log1p(insertions in the central 500 bp x factor).
        # R2 = 1 - squared error / variance of the target, per cell state, then the mean over states. Shown, not part of the score.
        f = f"{DATA}/{name}.background.npz"
        if not os.path.isfile(f): return None
        b = np.load(f, allow_pickle=True); assert [str(x) for x in b["states"]] == states, "background file holds other states"
        rows = np.where(b["role"] == bg_role)[0]; rows = rows[::max(1, len(rows) // len(idx))][:len(idx)]
        P1 = TS.both(predict, z["seq"][idx][:, a:a + in_len], 512).T.astype(np.float64); O1 = z["Y"][:, idx].astype(np.float64)
        P2 = TS.both(predict, b["seq"][rows][:, a:a + in_len], 512).T.astype(np.float64)
        O2 = np.log1p(b["counts"][:, rows].astype(np.float64) * np.asarray(z["factor"], np.float64)[:, None])
        if not (np.isfinite(P1).all() and np.isfinite(P2).all()): return None
        r2 = lambda P, O: float(np.mean(1 - ((P - O) ** 2).sum(1) / ((O - O.mean(1, keepdims=True)) ** 2).sum(1).clip(1e-30)))
        rr = lambda P, O: float(np.mean([corr(P[i], O[i]) for i in range(len(states)) if P[i].std() > 0] or [np.nan]))
        P, O = np.concatenate([P1, P2], 1), np.concatenate([O1, O2], 1)
        return {"count_r2_peaks_and_background": r2(P, O), "count_r_peaks_and_background": rr(P, O), "count_r2_peaks": r2(P1, O1), "count_r2_background": r2(P2, O2),
                "count_r_background": rr(P2, O2), "mean_predicted_minus_observed_in_peaks": float((P1 - O1).mean()), "mean_predicted_minus_observed_in_background": float((P2 - O2).mean()),
                "peaks": int(len(idx)), "background_windows": int(len(rows))}

    if final:
        out["test_deviation_r"], out["test_cross_peak_r"] = scores(z["test_idx"]); out["test_background"] = background_scores(z["test_idx"], 2)
    else:
        tr = np.where(role == 0)[0]; va = z["valid_idx"]; pr = np.setdiff1d(np.where(role == 1)[0], va)[:2000]
        if os.environ.get("S2F_SMOKE", "") == "1": va, pr = va[:512], pr[:256]
        out["validation_deviation_r"], out["validation_cross_peak_r"] = scores(va)
        out["validation_background"] = background_scores(va, 1)
        out["progress_deviation_r"], _ = scores(pr)
        out["training_deviation_r"], out["training_cross_peak_r"] = scores(tr[::max(1, len(tr) // 2000)][:2000])
    out["profile_output"] = bool(has_profile[0])
    if has_profile[0]:                                     # 2,000 of the scored peaks, evenly spaced
        pk = z["test_idx"] if final else va; pk = pk[::max(1, len(pk) // 2000)][:2000]
        out["test_profile" if final else "validation_profile"] = profile_scores(pk)
    try:
        ds = RD.run_all(predict, name, states, in_len, fold, attribute=None, predict_profile=predict_profile if has_profile[0] else None)
        out["downstream"] = ds; out["downstream_summary"] = ds["summary"]
    except Exception as exc:                               # a failing downstream test does not void the score; it is recorded
        import traceback; traceback.print_exc(); out["downstream_error"] = "%s: %s" % (type(exc).__name__, exc)
    out["seconds"] = round(time.time() - t0, 1)
    assert sha256(path) == digest, "saved.pt changed while it was being scored"
    json.dump(out, open(f"{folder}/eval{'_final' if final else ''}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "downstream"}, indent=1), flush=True)


if __name__ == "__main__":
    main()
