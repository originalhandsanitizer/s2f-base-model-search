"""The training adapter of the step-1 base-model searches, rerun version (2026-12-21): how one design is trained.
Scoring is done by adapter/evaluate.py from the saved file.

Started by evoloop inside a job's working copy (base/ with a design's blocks spliced in, and this adapter folder).
S2F_DATA names the dataset (data/<D>.npz of s2f/prep_data.py: training cell states only). base/model.py holds the model: the backbone block
(closed in the A-line, open in the B-line) and the head block.

Profile models (base/model.py has PROFILE = True and returns counts and profile logits (N, n_states, 1000)): the adapter
also reads data/<D>.profile.npy (insertions per base, states x peaks x 1064: the central 1,000 bp and 32 bp on each side),
augment returns (codes, shift, flip) so that the profile target can be cut at the same shift and reversed for the
reverse-complemented sequences, and loss_fn gets the profile logits, the profile counts and the model as well.

What is fixed here: the data, the DNA split, the model's interface (one-hot DNA (N, 4, in_len) -> features (N, d) ->
Head -> (N, n_states) predicted log1p(scaled count)), the order of a training step, the scores.
What the design decides: the head (base/model.py) and, in base/recipe.py, the loss, the optimisers, the schedule and the end-of-epoch
rule, the augmentation, and TRAINING (epochs, batch size, gradient clipping, weight averaging, which weights are scored,
mixed precision).

  training   every training peak once per epoch, in a new random order; one step = augment -> model -> loss -> step.
             Every run is a full training of the design's own length. S2F_TRAIN_CAP seconds of training time is an
             optional limit (0 or unset = none): a run that reaches it stops there and is scored as it is.
  progress   after every epoch: deviation r on 2,000 validation-fold (fold0) peaks that are NOT among the scored ones.
             The design's end_of_epoch rule and keep_best see only this number.
  score      NOT computed here. At the end the one network that is to be scored is written to saved.pt (weights,
             architecture file, training code, settings, seed) and adapter/evaluate.py, the fixed evaluator, is run on
             that file in a process of its own (after this process has been replaced by a fresh one, so the GPU is free). It returns deviation r on the 10,000 fixed validation-fold peaks (the
             score), the same on training peaks, and the summary of the downstream tests on fold0 (rerun of 2026-12:
             plan 3.8). The test fold (fold1) is not touched during a search.
A restarted job continues from the checkpoint written after each epoch.
S2F_SMOKE=1: tiny sizes for a test of the plumbing. Exit 75 = no usable GPU. Exit 77 = time limit near, continue later."""
import copy, json, os, sys, time, traceback

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), "base"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evojob

DATA = os.environ.get("S2F_DATA_DIR") or "/grid/koo/home/yuewu/evo_search/s2f/data"
MAX_PARAMS = int(float(os.environ.get("S2F_MAX_PARAMS") or 0))      # B-line: the size limit of the whole model; 0 = none
LIMITS = {"epochs": (1, 2000), "batch_size": (8, 4096)}


def finish_stage(job):
    """Second stage, in a process that has not touched the GPU: run the fixed evaluator on saved.pt and write the result."""
    P = json.load(open(os.environ["S2F_FINISH"])); started = P["started"]
    fields = {"diagnostics": {"error": "the run did not finish"}}; score, valid, code = None, False, 1
    try:
        import subprocess, numpy as np
        saved_dir = P["saved_dir"]
        ev = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluate.py"), saved_dir], capture_output=True, text=True)
        sys.stdout.write(ev.stdout[-4000:]); sys.stderr.write(ev.stderr[-4000:])
        if ev.returncode != 0 or not os.path.isfile(saved_dir + "/eval.json"): raise RuntimeError("the fixed evaluator failed: " + ev.stderr.strip().splitlines()[-1][:300] if ev.stderr.strip() else "the fixed evaluator failed")
        E = json.load(open(saved_dir + "/eval.json"))
        d, c, trd, trc = E.get("validation_deviation_r"), E.get("validation_cross_peak_r"), E.get("training_deviation_r"), E.get("training_cross_peak_r")
        fin = lambda v: v is not None and np.isfinite(v)
        down = {("downstream_" + k): v for k, v in (E.get("downstream_summary") or {}).items() if isinstance(v, (int, float)) and k != "seconds"}
        down.update({("validation_profile_" + k): v for k, v in (E.get("validation_profile") or {}).items()})    # shown to the agent, not part of the score
        down.update({("validation_" + k): v for k, v in (E.get("validation_background") or {}).items()})         # peaks and background windows together; shown, not part of the score
        if os.path.isfile(P["ck_path"]): os.remove(P["ck_path"])             # the resume file is no longer needed; saved.pt is the record
        done, train_s = P["done"], P["train_s"]
        score, valid = (d, True) if fin(d) else (None, False)
        fields = {"diagnostics": {"validation_cross_peak_r": c if fin(c) else None, "training_deviation_r": trd if fin(trd) else None, "training_cross_peak_r": trc if fin(trc) else None, "epochs_run": done, "epochs_asked": P["epochs"],
                                  **down, "progress_deviation_r_fixed": E.get("progress_deviation_r"), "saved_sha256": E.get("sha256"), "saved_numbers": E.get("saved_numbers"),
                                  "evaluator_seconds": E.get("seconds"), "downstream_error": E.get("downstream_error"),
                                  "scored_epoch": P["best_epoch"], "stopped_by_rule": P["stop"], "hit_time_cap": P["capped"],
                                  "train_seconds": round(train_s, 1), "seconds_per_epoch": round(train_s / max(done, 1), 1),
                                  "training_minutes": round(train_s / 60, 2), "run_minutes": round((time.time() - started) / 60, 2),
                                  "steps": P["n_steps"], "final_train_loss": P["last_loss"], "input_length": P["in_len"], "n_states": P["S"],
                                  "dataset": P["name"], "training": P["T"], "smoke": P["smoke"], "profile_output": P["profile_mode"]},
                  "parameters": P["n_params"], "resource_used": round(train_s / 60, 2), "epochs_run": done,
                  "best_epoch": P["best_epoch"], "inference_speed": {"examples_per_s": round(P["n_xb"] / P["fastest"], 1)}, "captured": P["captured"]}
        code = 0
    except Exception as exc:
        traceback.print_exc(); fields = {"diagnostics": {"error": "%s: %s" % (type(exc).__name__, exc)}}
    finally:
        fields["diagnostics"]["seconds"] = round(time.time() - started, 2)
        job.finish(score, valid=valid, **fields); sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


def main():
    job = evojob.Job(); started = time.time()
    if os.environ.get("S2F_FINISH"): finish_stage(job)
    smoke = os.environ.get("S2F_SMOKE", "") == "1"
    cap = float(os.environ.get("S2F_TRAIN_CAP") or 0) or float("inf")
    name = (os.environ.get("S2F_DATA") or "").strip()
    fields = {"diagnostics": {"error": "the run did not finish"}}; score, valid, code = None, False, 1
    try:
        import numpy as np, torch, torch.nn.functional as F
        if not torch.cuda.is_available():
            print("no usable GPU on %s" % os.uname()[1], file=sys.stderr); sys.stderr.flush(); os._exit(evojob.MACHINE_EXIT)
        dev = torch.device("cuda"); torch.set_num_threads(4); torch.backends.cudnn.benchmark = True
        import recipe as R
        import model as M
        T = dict(R.TRAINING)
        bad = [k for k, (lo, hi) in LIMITS.items() if not (isinstance(T.get(k), (int, float)) and lo <= T[k] <= hi)]
        if bad:
            job.finish(None, valid=False, rejected="TRAINING outside what the evaluator can run: %s" % ", ".join(
                "%s=%r (allowed %s to %s)" % (k, T.get(k), *LIMITS[k]) for k in bad)); sys.stdout.flush(); os._exit(0)
        epochs, bs = int(round(T["epochs"])), int(round(T["batch_size"]))
        clip, ema_decay = float(T.get("grad_clip") or 0), float(T.get("ema_decay") or 0)
        keep_best, amp = bool(T.get("keep_best")), bool(T.get("amp"))
        torch.manual_seed(job.seed); np.random.seed(job.seed)

        z = np.load(f"{DATA}/{name}.npz", allow_pickle=False)
        role = z["role"]; tr = np.where(role == 0)[0]; va = z["valid_idx"]
        pr = np.setdiff1d(np.where(role == 1)[0], va)[:2000]                 # progress peaks: fold0, not scored
        if smoke: tr, pr, epochs = tr[:4096], pr[:256], min(epochs, 2)
        X = torch.from_numpy(z["seq"]).to(dev); Y = torch.from_numpy(z["Y"]).to(dev); Cn = torch.from_numpy(z["counts"]).to(dev)
        S, SEQ_W = Y.shape[0], X.shape[1]; Ynp = z["Y"]
        P_PEAKS = X.shape[0]; bgf = f"{DATA}/{name}.background.npz"; n_bg = 0   # background (non-peak) windows of the training folds join the training set, one per peak
        if os.path.isfile(bgf) and os.environ.get("S2F_NO_BACKGROUND", "") != "1":
            b = np.load(bgf, allow_pickle=True); assert [str(x) for x in b["states"]] == [str(x) for x in np.load(f"{DATA}/{name}.npz", allow_pickle=True)["states"]], "background file holds other states"
            assert b["seq"].shape[1] == SEQ_W and b["counts"].shape[0] == S; btr = np.where(b["role"] == 0)[0]
            if smoke: btr = btr[:4096]
            cb = torch.from_numpy(b["counts"].astype(np.float32)).to(dev); fac = torch.from_numpy(np.asarray(z["factor"], np.float32)).to(dev)
            X = torch.cat([X, torch.from_numpy(b["seq"]).to(dev)]); Y = torch.cat([Y, torch.log1p(cb * fac[:, None])], 1); Cn = torch.cat([Cn, cb], 1)
            tr = np.concatenate([tr, P_PEAKS + btr]); n_bg = len(btr); del cb
        print("training regions: %d peaks, %d background windows" % (len(tr) - n_bg, n_bg), flush=True)

        assert M.N_STATES == S, "model.py is written for %d states; %s has %d" % (M.N_STATES, name, S)
        model = M.build_model().to(dev); in_len = int(model.backbone.in_len)
        assert 16 <= in_len <= 2114, "in_len must be between 16 and 2114"
        n_params = sum(p.numel() for p in model.parameters())
        profile_mode = bool(getattr(M, "PROFILE", False)); prof = None
        if profile_mode:                                                     # held in memory on the CPU side: 12 to 33 GB
            pooled = getattr(M, "PROFILE", False) == "pooled"                  # one profile track: the insertions of all cell states added up
            t0 = time.time(); prof = np.load(f"{DATA}/{name}.profile.npy", mmap_mode="r" if smoke or pooled else None)
            assert prof.shape[0] == S and prof.shape[1] == P_PEAKS and prof.shape[2] == 1064, "profile file does not match the data file"
            if pooled:
                acc = np.zeros((1,) + prof.shape[1:], np.int32)
                for s in range(S): acc[0] += prof[s]
                prof = acc
            prof = torch.from_numpy(prof)
            if n_bg:                                                         # background profiles: sparse, by window (prep_background_profile.py)
                q = np.load(f"{DATA}/{name}.background.profile.npz"); assert len(q["ptr"]) == X.shape[0] - P_PEAKS + 1 and int(q["states"]) == S
                bptr, bcol, bval = (torch.from_numpy(q[k]).to(dev) for k in ("ptr", "col", "val"))
            print("profile data read in %.0f s" % (time.time() - t0), flush=True); pos = torch.arange(1000, device=dev)
        first = lambda o: o[0] if isinstance(o, (tuple, list)) else o
        if MAX_PARAMS and n_params > MAX_PARAMS:
            job.finish(None, valid=False, rejected="the model has %d parameters; the limit is %d" % (n_params, MAX_PARAMS), parameters=n_params)
            sys.stdout.flush(); os._exit(0)
        one_hot = lambda c: F.one_hot(c.long(), 5)[..., :4].transpose(1, 2).float()
        centre = lambda idx: X[idx][:, (SEQ_W - in_len) // 2:(SEQ_W - in_len) // 2 + in_len]
        steps_per_epoch = len(tr) // bs
        opts = list(R.make_optimizers(model)); scheds = list(R.make_schedulers(opts, steps_per_epoch, epochs)); memory = {}
        ema = copy.deepcopy(model).eval() if ema_decay > 0 else None
        ctx = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if amp else (lambda: torch.autocast("cuda", enabled=False))
        corr = lambda a, b: float(np.corrcoef(np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel())[0, 1])

        def dev_r(P, O):
            A = P - P.mean(0); A = A - A.mean(1, keepdims=True); Bm = O - O.mean(0); Bm = Bm - Bm.mean(1, keepdims=True)
            return corr(A, Bm) if A.std() > 0 else float("nan")

        @torch.no_grad()
        def predict(idx, net):
            net.eval(); out = []; it = torch.from_numpy(idx).to(dev)
            for i in range(0, len(it), 512):
                with ctx(): out.append(first(net(one_hot(centre(it[i:i + 512])))).float().cpu().numpy())
            return np.concatenate(out).T.astype(np.float64)                  # states x peaks

        def scores(idx, net):
            P, O = predict(idx, net), Ynp[:, idx].astype(np.float64)
            if not np.isfinite(P).all(): return float("nan"), float("nan")
            cp = [corr(P[i], O[i]) if P[i].std() > 0 else float("nan") for i in range(S)]
            return dev_r(P, O), float(np.nanmean(cp)) if np.isfinite(cp).any() else float("nan")
        scored_net = lambda: ema if ema is not None else model

        ck_path = job.path("checkpoint.pt"); n_steps = 0; ep0, train_s, best, hist, stop, capped = 0, 0.0, {"score": None, "epoch": 0, "state": None}, [], False, False
        if os.path.isfile(ck_path):
            ck = torch.load(ck_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            for o, d in zip(opts, ck["opts"]): o.load_state_dict(d)
            for x, d in zip(scheds, ck["scheds"]): x.load_state_dict(d)
            if ema is not None: ema.load_state_dict(ck["ema"])
            ep0, train_s, best, hist, memory, stop, capped = ck["epoch"], ck["train_s"], ck["best"], ck["hist"], ck["memory"], ck["stop"], ck["capped"]; n_steps = ck["n_steps"]
            torch.set_rng_state(ck["rng_cpu"]); torch.cuda.set_rng_state(ck["rng_cuda"])
            for h in hist: job.report(h["step"], h["metric"], **{k: v for k, v in h.items() if k not in ("step", "metric")})
            print(f"resumed after epoch {ep0}", flush=True)
        else:
            job.report(0, None, n_params=n_params)
        tr_t = torch.from_numpy(tr).to(dev); last_loss = float("nan")
        for ep in range(ep0, epochs):
            if stop or capped: break
            model.train(); t0 = time.time()
            perm = tr_t[torch.randperm(len(tr_t), device=dev)] if T.get("shuffle", True) else tr_t[torch.randperm(len(tr_t), generator=torch.Generator().manual_seed(int(job.seed))).to(dev)]   # shuffle False: one fixed random order, the same in every epoch
            for i in range(0, len(perm) - bs + 1, bs):
                idx = perm[i:i + bs]
                if profile_mode:
                    codes, shift, flip = R.augment(X[idx], in_len, True)       # shift: bp the window was moved (one number or one per peak), flip: (N,) bool
                    with ctx(): pred, plog = model(one_hot(codes))
                    isbg = idx >= P_PEAKS
                    pc = prof.index_select(1, idx[~isbg].cpu())
                    pc = pc.to(dev).permute(1, 0, 2)                           # (N, n_states, 1064)
                    if bool(isbg.any()):                                       # fill the background windows of the batch from the sparse store
                        r = idx[isbg] - P_PEAKS; lo = bptr[r]; ln = bptr[r + 1] - lo; tot_e = int(ln.sum()); nb = len(r)
                        e = torch.repeat_interleave(lo - (ln.cumsum(0) - ln), ln) + torch.arange(tot_e, device=dev)
                        dense = torch.zeros(nb, S * 1064, dtype=pc.dtype, device=dev)
                        dense[torch.repeat_interleave(torch.arange(nb, device=dev), ln), bcol[e].long()] = bval[e].to(pc.dtype)
                        dense = dense.view(nb, S, 1064); dense = dense.sum(1, keepdim=True, dtype=pc.dtype) if pc.shape[1] == 1 else dense
                        full = torch.zeros(len(idx), pc.shape[1], 1064, dtype=pc.dtype, device=dev); full[~isbg] = pc; full[isbg] = dense; pc = full
                    sh = torch.as_tensor(shift, device=dev).long().reshape(-1).expand(len(idx)) if not torch.is_tensor(shift) or shift.ndim == 0 else shift.to(dev).long()
                    assert int(sh.abs().max()) <= 32, "the profile data allow a shift of at most 32 bp"
                    pc = pc.gather(2, (32 + sh[:, None] + pos[None])[:, None, :].expand(-1, pc.shape[1], -1))           # the 1,000 bp under the model's output
                    pc = torch.where(flip.to(dev)[:, None, None], pc.flip(2), pc).float()
                    loss = R.loss_fn(pred.float(), Y[:, idx].T, Cn[:, idx].T, plog.float(), pc, model)
                else:
                    x = one_hot(R.augment(X[idx], in_len, True))
                    with ctx(): pred = model(x)
                    loss = R.loss_fn(pred.float(), Y[:, idx].T, Cn[:, idx].T)
                for o in opts: o.zero_grad(set_to_none=True)
                loss.backward()
                if clip > 0: torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
                for o in opts: o.step()
                for x_ in scheds: x_.step()
                n_steps += 1
                if ema is not None:
                    with torch.no_grad():
                        for a, b in zip(ema.parameters(), model.parameters()): a.mul_(ema_decay).add_(b.detach(), alpha=1 - ema_decay)
                        for a, b in zip(ema.buffers(), model.buffers()): a.copy_(b)
                if train_s + time.time() - t0 > cap: capped = True; break
            torch.cuda.synchronize(); train_s += time.time() - t0; last_loss = float(loss.detach())
            if not np.isfinite(last_loss): job.report(ep + 1, float("nan")); raise FloatingPointError("the training loss is not finite")
            d, c = scores(pr, scored_net())
            if not np.isfinite(d): job.report(ep + 1, float("nan")); raise FloatingPointError("the predictions are not finite or do not differ between states")
            if best["score"] is None or d > best["score"]:
                best = {"score": d, "epoch": ep + 1, "state": copy.deepcopy(scored_net().state_dict()) if keep_best else None}
            row = {"step": ep + 1, "metric": d, "progress_cross_peak_r": c, "train_loss": last_loss, "train_seconds": round(train_s, 1),
                   "lr": [float(g["lr"]) for o in opts for g in o.param_groups][:4]}
            hist.append(row); job.report(row["step"], row["metric"], **{k: v for k, v in row.items() if k not in ("step", "metric")})
            stop = bool(R.end_of_epoch(ep + 1, d, opts, memory))
            tmp = ck_path + ".tmp"
            torch.save({"model": model.state_dict(), "opts": [o.state_dict() for o in opts], "scheds": [x.state_dict() for x in scheds],
                        "ema": ema.state_dict() if ema is not None else None, "epoch": ep + 1, "train_s": train_s, "best": best, "hist": hist,
                        "memory": memory, "n_steps": n_steps, "stop": stop, "capped": capped, "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state()}, tmp)
            os.replace(tmp, ck_path); job.save_state({"epoch": ep + 1})
            print(json.dumps(row), flush=True)
            if job.should_stop(): stop = True
            if not (stop or capped) and ep + 1 < epochs and job.out_of_time():
                sys.stdout.flush(); sys.stderr.flush(); os._exit(evojob.PAUSE_EXIT)
        net = scored_net()
        if keep_best and best["state"] is not None: net.load_state_dict(best["state"])
        # ---- hand over to the fixed evaluator: save the one network that is scored, free the GPU, score it from the file
        saved_dir = job.path("saved"); os.makedirs(saved_dir, exist_ok=True)
        torch.save({"state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "model_py": open(M.__file__).read(), "recipe_py": open(R.__file__).read(),      # the files that were imported: base/ in a search folder, the top of the working copy in a search
                    "meta": {"dataset": name, "seed": int(job.seed), "training": T, "history": hist, "epochs_run": len(hist),
                             "scored_epoch": best["epoch"] if keep_best else len(hist), "stopped_by_rule": bool(stop), "hit_time_cap": bool(capped),
                             "train_seconds": round(train_s, 1), "steps": n_steps}}, saved_dir + "/saved.pt.tmp")
        os.replace(saved_dir + "/saved.pt.tmp", saved_dir + "/saved.pt")
        xb = one_hot(centre(torch.from_numpy(va[:512]).to(dev)))
        with torch.no_grad():                                                # forward passes per second: batch 512, warm-up, fastest of 5
            net.eval(); fastest = float("inf")
            for i in range(7):
                torch.cuda.synchronize(); t0 = time.time()
                with ctx(): net(xb)
                torch.cuda.synchronize(); fastest = min(fastest, time.time() - t0) if i >= 2 else fastest
        n_xb = int(xb.shape[0]); done = len(hist)
        del X, Y, Cn, xb, tr_t, prof; model.cpu(); net.cpu()
        if ema is not None: ema.cpu()
        torch.cuda.empty_cache()
        # ---- the GPU may allow one process only (compute mode Exclusive_Process, seen on the cluster on 2026-12-23): the evaluator
        # cannot open it while this process holds it. So: write down what the result needs, replace this process by a fresh one
        # (os.execv ends the GPU use of this one), and let that one run the evaluator and write the result (finish_stage).
        import platform
        gpu = torch.cuda.get_device_name(0); prec = "bf16 autocast" if amp else "fp32"
        versions = {"numpy": np.__version__}
        try:
            from importlib.metadata import version; versions["cherimoya"] = version("cherimoya")
        except Exception: pass
        describe = lambda o: {"class": type(o).__name__, "groups": [{k: v for k, v in g.items() if k != "params" and isinstance(v, (int, float, bool, str, tuple, list))}
                                                                      | {"n_parameters": sum(p.numel() for p in g["params"])} for g in o.param_groups]}
        captured = {"environment": {"python": platform.python_version(), "framework": "PyTorch %s" % torch.__version__, "packages": versions,
                                    "training_hardware": {"device": gpu, "count": 1, "precision": prec},
                                    "inference_hardware": {"device": gpu, "batch": n_xb, "precision": prec}},
                    "training": {"loss": {"kind": "loss_fn of base/recipe.py (stored in the recipe's script)", "terms": [{"output": "log1p(scaled count) per cell state", "weight": 1.0}],
                                          "reduction": "as loss_fn computes it"},
                                 "optimizers": [describe(o) for o in opts],
                                 "schedules": {"%d_%s" % (i, type(x).__name__): {"steps": "once per training step"} for i, x in enumerate(scheds)} or "none (see end_of_epoch in the script)",
                                 "early_stopping": {"metric": "deviation_r on 2,000 validation-fold peaks that are not scored", "split": "valid",
                                                    "rule": "end_of_epoch of base/recipe.py", "stopped": bool(stop)},
                                 "checkpoint": ("best_validation (progress peaks)" if keep_best else "last") + (", running average of the weights" if ema is not None else ""),
                                 "shuffle": True, "augmentation": "augment of base/recipe.py (stored in the recipe's script)", "init": "random"}}
        pend = {"saved_dir": saved_dir, "ck_path": ck_path, "started": started, "done": done, "epochs": epochs, "best_epoch": best["epoch"] if keep_best else done,
                "stop": bool(stop), "capped": bool(capped), "train_s": train_s, "n_steps": n_steps, "last_loss": last_loss, "in_len": in_len, "S": int(S), "name": name,
                "T": T, "smoke": smoke, "profile_mode": profile_mode, "n_params": n_params, "n_xb": n_xb, "fastest": fastest, "captured": captured}
        json.dump(pend, open(job.path("pending.json.tmp"), "w")); os.replace(job.path("pending.json.tmp"), job.path("pending.json"))
        os.environ["S2F_FINISH"] = job.path("pending.json"); sys.stdout.flush(); sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)])
    except SystemExit:
        raise
    except Exception as exc:
        traceback.print_exc(); fields = {"diagnostics": {"error": "%s: %s" % (type(exc).__name__, exc)}}
    finally:
        fields["diagnostics"]["seconds"] = round(time.time() - started, 2)
        job.finish(score, valid=valid, **fields); sys.stdout.flush(); sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
