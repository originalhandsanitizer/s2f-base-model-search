"""Background (non-peak) regions of one atlas, read in one pass over the per-state insertion bigWigs. Two products:
 A. data/<D>.background.npz : one GC-matched background window per peak, in the peak's fold role (0 train, 1 fold0, 2 fold1),
    for training and scoring next to the peaks (decision of 2026-12-22, after the EvoLoop K562 ATAC searches).
      seq (N, 2178) codes; counts (S, N) uint32 = insertions in the central 500 bp per training state (same window as the peak
      counts; Y = log1p(counts * factor) with the factor of data/<D>.npz); role, chrom, mid, gc;
      profile, sparse: prof_idx (uint32, = region * 1064 + position in [mid-532, mid+532)), prof_val (uint8, clipped at 255),
      prof_ptr (S+1): the entries of state s are prof_idx[prof_ptr[s]:prof_ptr[s+1]].
 B. bias/<D>.bias_data.npz : the regions for the Tn5 bias model, now filtered over ALL candidate windows (ChromBPNet's rule:
    insertions in the central 1,000 bp, training states added, below 0.5 x the 1% quantile of the peaks; then the 0.01%
    extremes dropped), GC-matched to the peaks (2 per training peak, 1 per validation peak, as far as windows exist). fold1 unused.
Candidates: chr1-22 in windows of 2,178 bp every 1,000 bp, not overlapping the 2,178-bp window of any peak, a blacklist
region or an N. Folds as prep_data.py. Held-out states are not opened. Usage: prep_background.py <D> <bw_dir> [workers]"""
import sys, os, json, numpy as np, pandas as pd, pyBigWig, pyfaidx
from multiprocessing import Pool
D, BW = sys.argv[1], sys.argv[2]; NW = int(sys.argv[3]) if len(sys.argv) > 3 else 8
R = "/grid/koo/home/yuewu/evo_search/s2f"; FA = "/grid/koo/home/yuewu/bolero_work/ref_ucsc/hg38.fa"
FOLDS = "/grid/koo/home/yuewu/data_scrut/zemke_train/splits/sequences_human.bed.gz"; BL = "/grid/koo/home/yuewu/data_scrut/zemke_train/peaks/blacklist.bed.gz"
W, STRIDE, HP, FACTOR, OTH = 2178, 1000, 532, 0.5, 0.9999
d = np.load(f"{R}/data/{D}.npz", allow_pickle=True); states = [str(s) for s in d["states"]]; S = len(states)
pchrom = d["chrom"].astype(str); pmid = d["mid"].astype(np.int64); prole = d["role"]
CODE = np.full(256, 4, np.uint8)
for i, ch in enumerate("ACGT"): CODE[ord(ch)] = i; CODE[ord(ch.lower())] = i
CHROMS = [f"chr{i}" for i in range(1, 23)]; OFF = np.arange(-HP, HP)
TEST = os.environ.get("BG_TEST_OUT")                       # smoke test: two chromosomes, three states, output in another folder
if TEST: CHROMS = ["chr21", "chr22"]; states = states[:3]; S = 3
OD, OB = (TEST, TEST) if TEST else (f"{R}/data", f"{R}/bias")
CH = {}                                                    # chrom -> (candidate rows, centres, background rows, centres)


def one(s):
    tot = np.zeros(NC, np.int64); cnt = np.zeros(NB, np.uint32); I, V = [], []; clip = 0
    bw = pyBigWig.open(f"{BW}/{states[s]}.bw"); sizes = bw.chroms()
    for c in CHROMS:
        if c not in sizes or c not in CH: continue
        gi, cen, bi, bcen = CH[c]; v = np.nan_to_num(bw.values(c, 0, sizes[c], numpy=True)); cs = np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)])
        tot[gi] += np.rint(cs[cen + 500] - cs[cen - 500]).astype(np.int64); cnt[bi] = np.rint(cs[bcen + 250] - cs[bcen - 250]).astype(np.uint32); del cs
        for a in range(0, len(bi), 20000):
            m = v[bcen[a:a + 20000, None] + OFF[None, :]]; r, p = np.nonzero(m); x = m[r, p]; clip += int((x > 255).sum())
            I.append((bi[a:a + 20000][r].astype(np.int64) * (2 * HP) + p).astype(np.uint32)); V.append(np.minimum(x, 255).astype(np.uint8))
        del v
    bw.close(); I = np.concatenate(I) if I else np.zeros(0, np.uint32); V = np.concatenate(V) if V else np.zeros(0, np.uint8); o = np.argsort(I, kind="stable")
    return s, tot, cnt, I[o], V[o], clip


def read_pooled(part):                                     # per-base insertions of the bias regions, states of `part` added
    acc = np.zeros((len(Z_c), 1000), np.int64)
    for s in part:
        bw = pyBigWig.open(f"{BW}/{states[s]}.bw"); sizes = bw.chroms()
        for k in Z_order:
            if Z_ch[k] in sizes: acc[k] += np.nan_to_num(bw.values(Z_ch[k], int(Z_c[k]) - 500, int(Z_c[k]) + 500, numpy=True)).astype(np.int64)
        bw.close()
    return acc


def match(rng, cand_gc, rows_by_role, per):                # GC-matched draw without replacement: `per[r]` windows per peak of role r
    sel = []; short = 0
    for r, k in per.items():
        rows = rows_by_role[r]; pool = {}
        for g in np.unique(cand_gc[rows]): pool[float(g)] = list(rng.permutation(rows[cand_gc[rows] == g]))
        for gv in pgc[prole == r]:
            for _ in range(k):
                g = float(gv); tries = 0
                while (g not in pool or not pool[g]) and tries < 20:        # ChromBPNet: a neighbouring GC value when one is used up
                    g = round(min(1.0, max(0.0, g + (0.01 if rng.random() > 0.5 else -0.01))), 2); tries += 1
                if g not in pool or not pool[g]: short += 1; continue
                sel.append(int(pool[g].pop()))
    return np.array(sel, np.int64), short


if __name__ == "__main__":
    missing = [s for s in states if not os.path.exists(f"{BW}/{s}.bw")]; assert not missing, missing[:5]
    rng = np.random.default_rng(1234); fa = pyfaidx.Fasta(FA)
    f = pd.read_csv(FOLDS, sep="\t", header=None, names=["chrom", "s", "e", "fold"]); bl = pd.read_csv(BL, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "s", "e"])
    pgc = np.round(np.isin(d["seq"][:, 32:32 + 2114], (1, 2)).mean(1), 2)
    G = {k: [] for k in ("ch", "cen", "role", "gc")}; genome = {}; n_all = 0
    for c in CHROMS:
        s = CODE[np.frombuffer(str(fa[c][:]).encode(), np.uint8)]; L = len(s); genome[c] = s
        gcs = np.concatenate([[0], np.cumsum((s == 1) | (s == 2))]); nn = np.concatenate([[0], np.cumsum(s == 4)])
        st = np.arange(0, L - W + 1, STRIDE); cen = st + W // 2; n_all += len(st); ok = (nn[st + W] - nn[st]) == 0
        pm = np.sort(pmid[pchrom == c])
        if len(pm):
            j = np.searchsorted(pm, cen); ok &= np.minimum(np.abs(pm[np.clip(j, 0, len(pm) - 1)] - cen), np.abs(pm[np.clip(j - 1, 0, len(pm) - 1)] - cen)) >= W
        for _, b in bl[bl.chrom == c].iterrows(): ok &= ~((st < b.e) & (st + W > b.s))
        fc = f[f.chrom == c].sort_values("s"); fold = np.full(len(st), "none", dtype=object)
        if len(fc):
            j = np.searchsorted(fc.s.values, cen, side="right") - 1; inn = (j >= 0) & (fc.e.values[np.clip(j, 0, None)] > cen); fold[inn] = fc.fold.values[j[inn]]
        touch = np.zeros(len(st), bool)
        for _, h in fc[fc.fold.isin(["fold0", "fold1"])].iterrows(): touch |= (st < h.e) & (st + W > h.s)
        role = np.full(len(st), -1, np.int8); role[np.isin(fold, [f"fold{i}" for i in range(2, 8)]) & ~touch] = 0; role[fold == "fold0"] = 1; role[fold == "fold1"] = 2
        m = ok & (role >= 0); G["ch"].append(np.full(m.sum(), c)); G["cen"].append(cen[m]); G["role"].append(role[m])
        G["gc"].append(np.round((gcs[cen[m] + 1057] - gcs[cen[m] - 1057]) / 2114, 2))
    G = {k: np.concatenate(v) for k, v in G.items()}; NC = len(G["cen"]); by_role = {r: np.where(G["role"] == r)[0] for r in (0, 1, 2)}
    print(D, "states", S, "windows", n_all, "candidates by role", {r: len(v) for r, v in by_role.items()}, flush=True)
    bg, short = match(rng, G["gc"], by_role, {0: 1, 1: 1, 2: 1}); bg = np.sort(bg); NB = len(bg); print("background windows", NB, "not matched", short, flush=True)
    pos = np.full(NC, -1, np.int64); pos[bg] = np.arange(NB)
    for c in CHROMS:
        gi = np.where(G["ch"] == c)[0]; b = gi[pos[gi] >= 0]; CH[c] = (gi, G["cen"][gi], pos[b], G["cen"][b])
    tot = np.zeros(NC, np.int64); counts = np.zeros((S, NB), np.uint32); PI, PV = [None] * S, [None] * S; clip = 0
    with Pool(NW) as pool:
        for s, t, cnt, I, V, cl in pool.imap_unordered(one, range(S)):
            tot += t; counts[s] = cnt; PI[s], PV[s] = I, V; clip += cl; print(states[s], "insertions in background windows", int(V.sum(dtype=np.int64)), flush=True)
    ptr = np.concatenate([[0], np.cumsum([len(x) for x in PI])]).astype(np.int64)
    seq = np.stack([genome[c][x - W // 2:x + W // 2] for c, x in zip(G["ch"][bg], G["cen"][bg])])
    pk = np.load(f"{R}/data/{D}.profile.total.npy", mmap_mode="r"); ptot = np.zeros(pk.shape[1], np.int64)
    for s in range(S): ptot += pk[s]
    info = dict(dataset=D, states=S, windows=NB, by_role=[int((G["role"][bg] == r).sum()) for r in (0, 1, 2)], not_matched=short, profile_entries=int(ptr[-1]), clipped_positions=clip,
                insertions_1000bp_median_background=float(np.median(tot[bg])), insertions_1000bp_median_peaks=float(np.median(ptot)), gc_mean_background=float(G["gc"][bg].mean()), gc_mean_peaks=float(pgc[prole >= 0].mean()),
                insertions_500bp_all_states_median_background=float(np.median(counts.sum(0, dtype=np.int64))), zero_fraction_500bp_background=float((counts == 0).mean()))
    np.savez(f"{OD}/{D}.background.npz", seq=seq, counts=counts, role=G["role"][bg], chrom=G["ch"][bg], mid=G["cen"][bg], gc=G["gc"][bg], prof_idx=np.concatenate(PI), prof_val=np.concatenate(PV), prof_ptr=ptr, states=np.array(states), info=json.dumps(info))
    json.dump(info, open(f"{OD}/{D}.background.json", "w"), indent=1); print(json.dumps(info, indent=1), flush=True); del seq, PI, PV
    # B. regions for the bias model
    q01 = float(np.quantile(ptot[prole != 2], 0.01)); thr = q01 * FACTOR; assert thr > 0; low = tot < thr
    zs, zshort = match(rng, G["gc"], {r: by_role[r][low[by_role[r]]] for r in (0, 1)}, {0: 2, 1: 1})
    Z_ch, Z_c, Z_role = G["ch"][zs], G["cen"][zs], G["role"][zs]; Z_order = np.lexsort((Z_c, Z_ch))
    with Pool(NW) as pool: prof = sum(pool.map(read_pooled, [list(range(i, S, NW)) for i in range(NW)]))
    t2 = prof.sum(1); assert np.array_equal(t2, tot[zs]), "pooled profiles do not add up to the totals of the first pass"
    up, lo = float(np.quantile(t2, OTH)), float(np.quantile(t2, 1 - OTH)); keep = (t2 < up) & (t2 > lo); weight = float(np.median(t2[keep]) / 10); lowd = weight < 1.0; weight = max(weight, 1.0)
    params = dict(dataset=D, states=S, candidates=NC, candidates_train_valid=int(len(by_role[0]) + len(by_role[1])), below_threshold=int(low[np.concatenate([by_role[0], by_role[1]])].sum()), gc_matched=len(zs), wanted_but_missing=zshort,
                  kept=int(keep.sum()), kept_training=int((keep & (Z_role == 0)).sum()), kept_validation=int((keep & (Z_role == 1)).sum()), peak_insertions_1pct=q01, peak_insertions_median=float(np.median(ptot[prole != 2])),
                  threshold=thr, upper=up, lower=lo, median_insertions_kept=float(np.median(t2[keep])), counts_loss_weight=weight, low_depth_warning=bool(lowd), clipped_positions=int((prof > 65535).sum()),
                  gc_peaks_mean=float(pgc[prole != 2].mean()), gc_kept_mean=float(G["gc"][zs][keep].mean()), bias_threshold_factor=FACTOR, background="all candidate windows filtered")
    bseq = np.stack([genome[c][x - 1057:x + 1057] for c, x in zip(Z_ch[keep], Z_c[keep])])
    np.savez(f"{OB}/{D}.bias_data.npz", seq=bseq, prof=np.minimum(prof[keep], 65535).astype(np.uint16), role=Z_role[keep], chrom=Z_ch[keep], centre=Z_c[keep], gc=G["gc"][zs][keep], params=json.dumps(params))
    json.dump(params, open(f"{OB}/{D}.bias_data.json", "w"), indent=1); print(json.dumps(params, indent=1), flush=True)
