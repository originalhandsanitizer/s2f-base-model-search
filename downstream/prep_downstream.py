"""Fixed inputs of the motif, attribution and transfer tests for one atlas (2026-12-21). Run once per dataset file;
nothing here uses a model. Only training states and fold0 / fold1 peaks of data/<atlas>.npz are read.

  fixed/<atlas>.motif.npz        motif test: 200 background sequences (fold0 peak sequences, dinucleotide-shuffled,
                                 seed 0), and for every row of motif_state_map.tsv the motif's consensus sequence.
  fixed/<atlas>.attr.<fold>.npz  attribution test: for every row of attr_state_map.tsv, the 5,000 peaks of the fold with
                                 the highest measured accessibility in the matched states, every site of the factor's
                                 motif inside the central 500 bp (both strands, local maxima, PWM score above the level
                                 that 2 in 10,000 positions of dinucleotide-shuffled peaks reach), and whether the site lies in a ChIP-seq peak of that factor.
  fixed/<A>_to_<B>.<fold>.npz    transfer test (if transfer/match_*.tsv names this atlas as A or B): sequences of B's peaks
                                 that A also has (midpoints within 100 bp, same fold), B's measured values for the matched
                                 states and A's own measured values (the ceiling).
usage: python -I prep_downstream.py <atlas>"""
import os, sys, glob, gzip, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.dirname(HERE); OUT = f"{HERE}/fixed"
MEME = f"{HERE}/raw/motifs_jaspar2026/JASPAR2026_CORE_vertebrates_non-redundant_pfms_meme.txt"
ROLE = {"fold0": 1, "fold1": 2}
COMP = np.array([3, 2, 1, 0, 4], np.uint8)


def read_meme(path):
    M, cur = {}, None
    for line in open(path):
        w = line.split()
        if line.startswith("MOTIF"): cur = (w[1], w[2] if len(w) > 2 else w[1]); M[cur] = []
        elif cur and len(w) == 4 and w[0][0].isdigit(): M[cur].append([float(x) for x in w])
    return {k: np.array(v) for k, v in M.items()}


def motif_of(M, jid, name):
    """By JASPAR id; if that version is not in the file, by factor name (and say so)."""
    for (i, n), p in M.items():
        if i == jid: return p, i
    hits = [(i, p) for (i, n), p in M.items() if n.upper() == name.upper()]
    assert len(hits) == 1, f"motif {jid} {name}: {len(hits)} matches by name"
    print(f"note: {jid} not in the file, using {hits[0][0]} for {name}", flush=True); return hits[0][1], hits[0][0]


def dinuc_shuffle(s, rng):
    """Shuffle keeping every dinucleotide count (the usual Eulerian-walk method)."""
    chars, tok = np.unique(s, return_inverse=True); nxt = []
    for t in range(len(chars)):
        i = np.where(tok[:-1] == t)[0] + 1
        if len(i) > 1: k = np.arange(len(i)); k[:-1] = rng.permutation(len(i) - 1); i = i[k]
        nxt.append(i)
    cnt = [0] * len(chars); out = np.empty(len(s), tok.dtype); ind = 0; out[0] = tok[0]
    for j in range(1, len(s)):
        t = tok[ind]; ind = nxt[t][cnt[t]]; cnt[t] += 1; out[j] = tok[ind]
    return chars[out]


def scan(X, pwm):
    """Best-strand log-odds score at every start position. X: (N, L) codes 0..4 (4 = N scores as the worst base)."""
    lo = np.log2((pwm + 0.01) / 1.04 / 0.25); w = len(lo); N, L = X.shape; res = []
    for W in (lo, lo[::-1, ::-1]):
        Wn = np.concatenate([W, W.min(1, keepdims=True)], 1); s = np.zeros((N, L - w + 1), np.float32)
        for k in range(w): s += Wn[k][X[:, k:L - w + 1 + k]]
        res.append(s)
    return np.maximum(res[0], res[1]), (res[1] > res[0]), float(lo.max(1).sum())


def main(atlas):
    os.makedirs(OUT, exist_ok=True)
    z = np.load(f"{R0}/data/{atlas}.npz", allow_pickle=True); states = [str(s) for s in z["states"]]
    seq, Y, role, chrom, mid = z["seq"], z["Y"], z["role"], z["chrom"].astype(str), z["mid"].astype(np.int64)
    M = read_meme(MEME); W = seq.shape[1]

    # ---- motif test
    mm = pd.read_csv(f"{HERE}/motif_state_map.tsv", sep="\t"); mm = mm[mm.atlas == atlas]
    rng = np.random.default_rng(0); pick = np.sort(rng.choice(np.where(role == 1)[0], 200, replace=False))
    bg = np.stack([dinuc_shuffle(seq[i], rng) for i in pick]).astype(np.uint8)
    cons = {}
    for r in mm.itertuples():
        assert all(s in states for s in r.states.split(";")), (r.tf, r.states)
        p, used = motif_of(M, r.jaspar_id, r.tf); cons[r.tf] = p.argmax(1).astype(np.uint8)
    np.savez(f"{OUT}/{atlas}.motif.npz", background=bg, tfs=np.array(list(cons)), **{f"motif_{k}": v for k, v in cons.items()})
    print(atlas, "motif test:", len(cons), "factors, 200 backgrounds", flush=True)

    # ---- attribution test
    am = pd.read_csv(f"{HERE}/attr_state_map.tsv", sep="\t"); am = am[am.atlas == atlas]
    chip = {}
    for r in am.itertuples():
        if r.tf in chip: continue
        iv = {}
        for f in glob.glob(f"{HERE}/raw/chipseq_peaks/{r.tf}.*.bed.gz"):
            d = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], dtype=str); d = d[d[0].str.startswith("chr") & d[1].str.isdigit()]
            d[1] = d[1].astype(int); d[2] = d[2].astype(int)
            for c, g in d.groupby(0): iv.setdefault(c, []).append(g[[1, 2]].values)
        chip[r.tf] = {c: np.concatenate(v)[np.argsort(np.concatenate(v)[:, 0])] for c, v in iv.items()}
    for fold, rv in ROLE.items():
        idx = np.where(role == rv)[0]; rows = []; keep = set()
        for r in am.itertuples():
            cols = [states.index(s) for s in r.states.split(";")]
            top = idx[np.argsort(-Y[cols][:, idx].mean(0))[:5000]]
            p, used = motif_of(M, r.jaspar_id, r.tf); w = len(p); a = W // 2 - 250
            sc, rcs, best = scan(seq[top][:, a:a + 500], p)
            r2 = np.random.default_rng(1)                                          # threshold: exceeded at 2 in 10,000 positions of shuffled peaks
            null = scan(np.stack([dinuc_shuffle(seq[i, a:a + 500], r2) for i in top[:1000]]), p)[0]; thr = float(np.quantile(null, 1 - 2e-4))
            for n in range(len(top)):
                s = sc[n]; hit = np.where(s >= thr)[0]
                for h in hit:
                    lo_, hi_ = max(0, h - w + 1), min(len(s), h + w)
                    if s[h] < s[lo_:hi_].max(): continue                           # keep local maxima only
                    g0 = int(mid[top[n]]) - 250 + int(h); c = chrom[top[n]]; b = 0
                    if c in chip[r.tf]:
                        iv = chip[r.tf][c]; m_ = g0 + w // 2; j = np.searchsorted(iv[:, 0], m_, side="right")
                        b = int((iv[max(0, j - 50):j, 1] > m_).any())
                    rows.append((r.tf, r.states, int(top[n]), a + int(h), w, int(rcs[n, h]), b, round(float(s[h] / best), 4))); keep.add(int(top[n]))
        t = pd.DataFrame(rows, columns=["tf", "states", "peak", "start", "width", "minus_strand", "bound", "pwm_share"])
        ks = np.array(sorted(keep)); t["row"] = np.searchsorted(ks, t.peak.values)
        np.savez(f"{OUT}/{atlas}.attr.{fold}.npz", seq=seq[ks], peak_index=ks, **{c: t[c].values for c in t.columns})
        for (tf, st), g in t.groupby(["tf", "states"]):
            print(f"{atlas} attribution {fold} {tf:6s} sites {len(g):6d} bound {int(g.bound.sum()):6d} ({g.bound.mean():.2f}) in {g.peak.nunique()} peaks | {st[:60]}", flush=True)

    # ---- transfer test
    for mf in sorted(glob.glob(f"{R0}/transfer/match_*.tsv")):
        d = pd.read_csv(mf, sep="\t"); A0, B0 = d.columns[:2]
        v = lambda n: [n, n + "72"] if n == "Zhang2021Cell" else [n]           # the 72-sample version uses the same state names
        for A, B, ca, cb in ((A0, B0, 0, 1), (B0, A0, 1, 0)):
            for A_, B_ in [(x, y) for x in v(A) for y in v(B)]:
                if atlas not in (A_, B_) or not (os.path.exists(f"{R0}/data/{A_}.npz") and os.path.exists(f"{R0}/data/{B_}.npz")): continue
                za = z if A_ == atlas else np.load(f"{R0}/data/{A_}.npz", allow_pickle=True)
                zb = z if B_ == atlas else np.load(f"{R0}/data/{B_}.npz", allow_pickle=True)
                sa_, sb_ = [str(s) for s in za["states"]], [str(s) for s in zb["states"]]
                pr = [(x, y) for x, y in zip(d.iloc[:, ca], d.iloc[:, cb]) if x in sa_ and y in sb_]
                ca_, cb_ = za["chrom"].astype(str), zb["chrom"].astype(str); ma, mb = za["mid"].astype(np.int64), zb["mid"].astype(np.int64)
                for fold, rv in ROLE.items():
                    ia, ib = [], []
                    for c in np.unique(cb_):
                        xa = np.where((ca_ == c) & (za["role"] == rv))[0]; xb = np.where((cb_ == c) & (zb["role"] == rv))[0]
                        if len(xa) < 2 or not len(xb): continue
                        o = np.argsort(ma[xa]); y = ma[xa][o]; j = np.clip(np.searchsorted(y, mb[xb]), 1, len(y) - 1)
                        j = np.where(np.abs(mb[xb] - y[j - 1]) <= np.abs(mb[xb] - y[j]), j - 1, j)
                        ok = np.abs(mb[xb] - y[j]) <= 100; ib += list(xb[ok]); ia += list(xa[o][j[ok]])
                    ia, ib = np.array(ia), np.array(ib); _, f1 = np.unique(ia, return_index=True); ia, ib = ia[f1], ib[f1]
                    np.savez(f"{OUT}/{A_}_to_{B_}.{fold}.npz", seq=zb["seq"][ib], YB=zb["Y"][[sb_.index(y) for _, y in pr]][:, ib],
                             YA=za["Y"][[sa_.index(x) for x, _ in pr]][:, ia], statesA=np.array([x for x, _ in pr]), statesB=np.array([y for _, y in pr]))
                    print(f"transfer {A_} -> {B_} {fold}: {len(pr)} matched states, {len(ib)} shared peaks", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
