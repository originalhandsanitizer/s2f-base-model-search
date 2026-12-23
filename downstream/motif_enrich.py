"""Motif enrichment in the cell-state-specific peaks of one atlas (2026-12-22): the data-derived ground truth for the motif
test, made the same way for all four atlases. No model is used. Only training states and training-fold peaks are read.

  specific peaks  for a state: among training-fold peaks at least as accessible in the state as the state's median peak, the
                  N_SPEC peaks with the largest (value in the state - mean over the other states).
  motif hit       a peak has a hit of a motif if the best log-odds score in its central 500 bp (both strands) is above the
                  level that 2 in 10,000 positions of dinucleotide-shuffled peaks reach (the rule of prep_downstream.py).
  enrichment      observed hits among the state's specific peaks against the number expected from all training-fold peaks
                  of the same GC content (10 GC bins): log2((obs + 1) / (exp + 1)) and a z value (binomial).
  output          motif_enrich/<atlas>.npz: ids, names, states, log2enr (motifs x states), z, obs, exp, hit_rate (motifs).
usage: python -I motif_enrich.py <atlas>"""
import os, sys, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import prep_downstream as P
N_SPEC, NBIN = 3000, 10


def main(atlas):
    z = np.load(f"{P.R0}/data/{atlas}.npz", allow_pickle=True); states = [str(s) for s in z["states"]]
    tr = np.where(z["role"] == 0)[0]; W = z["seq"].shape[1]; a = W // 2 - 250
    X = z["seq"][tr][:, a:a + 500]; Y = z["Y"][:, tr].astype(np.float32); S, N = Y.shape
    gc = ((X == 1) | (X == 2)).mean(1); edges = np.quantile(gc, np.linspace(0, 1, NBIN + 1)[1:-1]); gbin = np.searchsorted(edges, gc)
    spec = np.zeros((S, N), bool); tot = Y.sum(0)
    for s in range(S):
        d = Y[s] - (tot - Y[s]) / (S - 1); d[Y[s] < np.median(Y[s])] = -np.inf
        spec[s, np.argsort(-d)[:N_SPEC]] = True
    nsb = np.stack([np.bincount(gbin[spec[s]], minlength=NBIN) for s in range(S)])      # states x bins: specific peaks per GC bin
    nb = np.bincount(gbin, minlength=NBIN)
    rng = np.random.default_rng(1); null_X = np.stack([P.dinuc_shuffle(X[i], rng) for i in rng.choice(N, 1000, replace=False)])
    M = P.read_meme(P.MEME); ids, names, L2, Z, OBS, EXP, RATE = [], [], [], [], [], [], []; t0 = time.time()
    for k, ((mid, name), pwm) in enumerate(M.items()):
        thr = float(np.quantile(P.scan(null_X, pwm)[0], 1 - 2e-4)); hit = np.zeros(N, bool)
        for i in range(0, N, 20000): hit[i:i + 20000] = P.scan(X[i:i + 20000], pwm)[0].max(1) >= thr
        rate_b = np.bincount(gbin[hit], minlength=NBIN) / np.maximum(nb, 1)                # hit rate per GC bin, all training peaks
        obs = (spec & hit[None]).sum(1); exp = nsb @ rate_b; p = np.clip(exp / N_SPEC, 1e-9, 1 - 1e-9)
        ids.append(mid); names.append(name); OBS.append(obs); EXP.append(exp); RATE.append(hit.mean())
        L2.append(np.log2((obs + 1) / (exp + 1))); Z.append((obs - exp) / np.sqrt(N_SPEC * p * (1 - p)))
        if k % 50 == 0: print(k, mid, name, round(hit.mean(), 4), round(time.time() - t0), "s", flush=True)
    os.makedirs(f"{HERE}/motif_enrich", exist_ok=True)
    np.savez(f"{HERE}/motif_enrich/{atlas}.npz", ids=np.array(ids), names=np.array(names), states=np.array(states), log2enr=np.array(L2, np.float32),
             z=np.array(Z, np.float32), obs=np.array(OBS), exp=np.array(EXP, np.float32), hit_rate=np.array(RATE, np.float32), n_spec=N_SPEC)
    print("done", atlas, len(ids), "motifs", S, "states", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
