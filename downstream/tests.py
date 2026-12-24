"""Motif, attribution and transfer tests of one trained model (2026-12-21). Inputs are the fixed files written by
prep_downstream.py; nothing is chosen at scoring time. Every prediction is the mean of the sequence and its reverse
complement (plan 3.8, rule 3).
  predict(X)          uint8 codes (N, in_len), A C G T N = 0..4  ->  (N, n_states), the model's log1p(scaled count)
  attribute(X, cols)  same input -> (N, in_len): |input x gradient| of the mean output over the state columns `cols`
"""
import os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score as AUC, average_precision_score as AP
HERE = os.path.dirname(os.path.abspath(__file__)); FIX = f"{HERE}/fixed"
COMP = np.array([3, 2, 1, 0, 4], np.uint8)
rc = lambda X: COMP[X[:, ::-1]]


def crop(X, in_len):
    a = (X.shape[1] - in_len) // 2; assert a >= 0, "the model reads more bases than the stored sequences have"
    return np.ascontiguousarray(X[:, a:a + in_len]), a


_BATCH = {}
def chunked(fn, X, batch, *a):
    """fn over X in batches; on a GPU out-of-memory error the batch is halved and kept at that size for this function."""
    b = _BATCH.get(id(fn), batch); out = []; k = 0
    while k < len(X):
        try: out.append(fn(X[k:k + b], *a)); k += b
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or b == 1: raise
            b = max(1, b // 2); _BATCH[id(fn)] = b
            try:
                import torch; torch.cuda.empty_cache()
            except Exception: pass
    return np.concatenate(out)


def both(predict, X, batch=1024):
    return (chunked(predict, X, batch) + chunked(predict, rc(X), batch)) / 2


def boot(fn, n, k=200):
    rng = np.random.default_rng(0); v = []
    for _ in range(k):
        try: v.append(fn(rng.integers(0, n, n)))
        except Exception: pass
    return float(np.nanstd(v)) if len(v) > 10 else float("nan")


def motif_test(predict, atlas, states, in_len):
    """Put the most likely sequence of a motif into the centre of 200 shuffled backgrounds (both orientations) and take the
    mean change of the output per state. Score per motif: AUROC of the expected states against the negative states on that
    change (1 = the expected states rise most, 0.5 = no preference); states marked ambiguous are left out. Also the mean
    change in expected and in negative states. Map and motifs (2026-12-24): motif_state_map_homer.tsv, from HOMER's
    known-motif enrichment in each state's specific training-fold peaks (homer_enrich.py, motif_map_from_homer.py)."""
    z = np.load(f"{FIX}/{atlas}.motif_homer.npz"); mm = pd.read_csv(f"{HERE}/motif_state_map_homer.tsv", sep="\t", keep_default_na=False); mm = mm[mm.atlas == atlas]
    states = [str(s) for s in states]; bg, _ = crop(z["background"], in_len); y0 = both(predict, bg); out = []
    for r in mm.itertuples():
        m = z[f"motif_{r.key}"]; s = in_len // 2 - len(m) // 2; d = 0
        for mo in (m, COMP[m[::-1]]):
            X = bg.copy(); X[:, s:s + len(m)] = mo; d = d + (both(predict, X) - y0).mean(0) / 2
        exp = np.isin(states, r.states.split(";")); assert exp.sum() == len(r.states.split(";"))
        amb = np.isin(states, r.ambiguous.split(";")) if r.ambiguous else np.zeros(len(states), bool); neg = ~exp & ~amb
        out.append(dict(tf=r.tf, motif=r.motif, n_expected_states=int(exp.sum()), n_negative_states=int(neg.sum()), auroc=round(float(AUC(exp[exp | neg], d[exp | neg])), 4),
                        change_expected=round(float(d[exp].mean()), 4), change_other=round(float(d[neg].mean()), 4)))
    return out


def attribution_test(attribute, atlas, states, in_len, fold="fold0", batch=256):
    """For sites of a factor's motif inside accessible peaks: the share of the peak's attribution (central 500 bp, or the
    model's whole input if shorter) that falls on the site, read for the matched states. Score: AUROC and average precision
    of that share for sites inside a ChIP-seq peak of the factor against sites outside. pwm_auroc is the same with the
    motif match strength in place of the attribution: what the motif alone gives."""
    z = np.load(f"{FIX}/{atlas}.attr.{fold}.npz", allow_pickle=True); states = [str(s) for s in states]
    t = pd.DataFrame({c: z[c] for c in ("tf", "states", "row", "start", "width", "bound", "pwm_share")}); X, a = crop(z["seq"], in_len)
    half = min(250, in_len // 2); c0 = z["seq"].shape[1] // 2 - a; out = []
    for st, g in t.groupby("states", sort=False):
        cols = [states.index(s) for s in st.split(";")]; rows = np.unique(g.row.values); A = {}
        x = X[rows]; v = (chunked(attribute, x, batch, cols) + chunked(attribute, rc(x), batch, cols)[:, ::-1]) / 2
        A = {int(rr): v[i] for i, rr in enumerate(rows)}
        for tf, h in g.groupby("tf", sort=False):
            s0 = h.start.values - a; ok = (s0 >= c0 - half) & (s0 + h.width.values <= c0 + half); h = h[ok]; s0 = s0[ok]
            sh = np.array([A[int(r)][s:s + w].sum() / max(A[int(r)][c0 - half:c0 + half].sum(), 1e-12) for r, s, w in zip(h.row, s0, h.width)])
            b = h.bound.values.astype(bool); res = dict(tf=tf, states=st, n_sites=int(len(h)), n_bound=int(b.sum()))
            if b.sum() >= 20 and (~b).sum() >= 20:
                res.update(auroc=round(float(AUC(b, sh)), 4), auroc_se=round(boot(lambda j: AUC(b[j], sh[j]), len(b)), 4),
                           average_precision=round(float(AP(b, sh)), 4), chance=round(float(b.mean()), 4), pwm_auroc=round(float(AUC(b, h.pwm_share.values)), 4))
            out.append(res)
    return out


def transfer_test(predict, atlas, states, in_len, fold="fold0"):
    """The model of this atlas reads another atlas's peak sequences; its outputs for the matched states are compared with
    what the other atlas measured. deviation_r: Pearson r after removing each peak's mean over the matched states and each
    state's mean over peaks, on both sides. ceiling_*: the same numbers with this atlas's own measurements at the shared
    peaks in place of the model."""
    import glob
    dc = lambda M: (M - M.mean(0)) - (M - M.mean(0)).mean(1, keepdims=True)
    cr = lambda x, y: float(np.corrcoef(x.ravel(), y.ravel())[0, 1]); states = [str(s) for s in states]; out = []
    for f in sorted(glob.glob(f"{FIX}/{atlas}_to_*.{fold}.npz")):
        z = np.load(f, allow_pickle=True); X, _ = crop(z["seq"], in_len); cols = [states.index(str(s)) for s in z["statesA"]]
        P = both(predict, X)[:, cols].T.astype(np.float64); YB, YA = z["YB"].astype(np.float64), z["YA"].astype(np.float64)
        out.append(dict(to=os.path.basename(f).split("_to_")[1].split(".")[0], n_states=len(cols), n_peaks=int(X.shape[0]),
                        deviation_r=round(cr(dc(P), dc(YB)), 4), cross_peak_r=round(float(np.mean([cr(P[k], YB[k]) for k in range(len(cols))])), 4),
                        ceiling_deviation_r=round(cr(dc(YA), dc(YB)), 4), ceiling_cross_peak_r=round(float(np.mean([cr(YA[k], YB[k]) for k in range(len(cols))])), 4)))
    return out
