"""Does the motif test separate models? (2026-12-24) Reads the stored changes of motif_trial.py (96 baseline models) and the
map of motif_map_from_homer.py under several thresholds. Per model: for every motif of the map, the AUROC of the expected
states against the negative states on the change of the output (ambiguous states left out); the model's number is the mean.
Printed per atlas: the number per base model (mean and spread over 3 seeds), its Spearman correlation with deviation r over the
24 models, and the same for the old hand-made map (downstream_motif_auroc in the baselines' results).
usage: python -I motif_trial_score.py"""
import os, sys, json, glob, numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score as AUC
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.dirname(HERE); sys.path.insert(0, HERE)
import motif_map_from_homer as MM
VAR = {"main (1.5-fold, >=2 states)": dict(), "2-fold": dict(UP=2.0), ">=1 state": dict(MIN_EXP=1), "1.3-fold": dict(UP=1.3), "no cap of 40": dict(TOP=10**6)}
out = []
for A in MM.ATLASES:
    runs = sorted(glob.glob(f"{R0}/evaltest/motif_trial/*__{A}_s?.npz")); Z = {os.path.basename(f)[:-4]: np.load(f) for f in runs}
    if not Z: continue
    states = [str(s) for s in next(iter(Z.values()))["states"]]; names = [str(n) for n in next(iter(Z.values()))["names"]]; ix = {n: i for i, n in reversed(list(enumerate(names)))}
    print(f"\n==== {A}: {len(Z)} models")
    res = {}
    for v, kw in VAR.items():
        rows, _, _ = MM.build(A, states, **kw); st = np.array(states)
        for r, z in Z.items():
            a = []
            for x in rows:
                e = np.isin(st, x["states"].split(";")); amb = np.isin(st, x["ambiguous"].split(";")); use = ~amb | e
                a.append(AUC(e[use], z["change"][ix[x["motif"]]][use]))
            res[(v, r)] = (float(np.mean(a)), len(rows), float(np.mean(np.array(a) > 0.5)))
    dr = {r: float(z["deviation_r"]) for r, z in Z.items()}
    old = {}
    for r in Z:
        try: old[r] = json.load(open(f"{R0}/baselines2/{r}/saved/eval.json"))["downstream_summary"].get("motif_auroc")
        except Exception: old[r] = None
    models = sorted({r.split("__")[0] for r in Z}, key=lambda m: -np.mean([dr[r] for r in Z if r.startswith(m + "__")]))
    print("model".ljust(16) + "deviation r".rjust(12) + "old map".rjust(16) + "".join(v.split(" (")[0].rjust(18) for v in VAR))
    for m in models:
        rr = [r for r in Z if r.startswith(m + "__")]; f = lambda x: "%.3f +- %.3f" % (np.mean(x), np.std(x, ddof=1) if len(x) > 1 else 0)
        o = [old[r] for r in rr if old[r] is not None]
        print(m.ljust(16) + ("%.3f" % np.mean([dr[r] for r in rr])).rjust(12) + (f(o) if o else "-").rjust(16) + "".join(f([res[(v, r)][0] for r in rr]).rjust(18) for v in VAR))
        out.append(dict(atlas=A, model=m, deviation_r=np.mean([dr[r] for r in rr]), old=np.mean(o) if o else np.nan, **{v: np.mean([res[(v, r)][0] for r in rr]) for v in VAR}))
    R = list(Z); x = [dr[r] for r in R]
    ro = [r for r in R if old[r] is not None]
    print("motifs in the map".ljust(28) + "".rjust(16) + "".join(str(res[(v, R[0])][1]).rjust(18) for v in VAR))
    print("Spearman with deviation r".ljust(28) + ("%.2f" % spearmanr([dr[r] for r in ro], [old[r] for r in ro])[0]).rjust(16) + "".join(("%.2f" % spearmanr(x, [res[(v, r)][0] for r in R])[0]).rjust(18) for v in VAR))
pd.DataFrame(out).to_csv(f"{R0}/evaltest/motif_trial_summary.tsv", sep="\t", index=False)
