"""One data file per dataset for the step-1 base-model searches (2026-12-12): training cell states only.
  states   whole-body atlases: role == train in arch_pilot/splits/<D>_states.tsv (third hold-out proposal, confirmed by the
           person on 2026-12-12); HumanBrainDev: role == train in sandbox_data/states/hbd_states.tsv (59 states).
           Validation and test states are not read into the file.
  peaks    the 200,000 sampled 500-bp peaks, AlphaGenome FOLD_0: train = fold2-7 peaks whose 2,178-bp window touches no
           fold0 / fold1 interval; validation = fold0; test = fold1. chrX and windows off the chromosome end are dropped.
  target   Y = log1p(count * factor_s), factor_s = median training depth / depth_s, depth = insertions in training peaks.
Writes data/<D>.npz: seq (P x 2178 uint8, A C G T N = 0..4), counts (S x P float32, raw), Y (S x P float32),
role (P int8: 0 train, 1 validation, 2 test), valid_idx / test_idx (10,000 fixed peaks each, seed 0), states, factor,
chrom / mid. Same recipe as arch_pilot/pilot.py except for the states and the added fold1 peaks. Usage: prep_data.py D"""
import sys, numpy as np, pandas as pd, pyfaidx
B = "/grid/koo/home/yuewu/bolero_work"; AP = f"{B}/arch_pilot"; OUT = f"{B}/evo_search/s2f/data"
FOLDS = "/grid/koo/home/yuewu/data_scrut/zemke_train/splits/sequences_human.bed.gz"; FA = f"{B}/ref_ucsc/hg38.fa"
SEQ_W = 2114 + 64; D = sys.argv[1]
pre = f"{B}/sandbox_data/counts/bol_HumanBrainDev" if D == "HumanBrainDev" else f"{AP}/data/{D}"
g = pd.read_csv(pre + ".groups.tsv", sep="\t"); w = pd.read_csv(pre + ".windows.tsv", sep="\t"); C = np.load(pre + ".npz")["win"]
assert len(g) == C.shape[0] and len(w) == C.shape[1]
if D == "HumanBrainDev":
    g["state"] = g.state + "__" + g.cond
    st = pd.read_csv(f"{B}/sandbox_data/states/hbd_states.tsv", sep="\t").set_index("state")
else:
    st = pd.read_csv(f"{AP}/splits/{D}_states.tsv", sep="\t").set_index("state")
train = sorted(st.index[st.role == "train"]); held = sorted(st.index[st.role != "train"])
g = g[g.state.isin(train)]; si = g.state.map({s: i for i, s in enumerate(train)}).values
Cs = np.zeros((len(train), C.shape[1]), np.float64)
for row, s_ in zip(g.index.values, si): Cs[s_] += C[row]
del C
assert (Cs.sum(1) > 0).all()
f = pd.read_csv(FOLDS, sep="\t", header=None, names=["chrom", "s", "e", "fold"])
mid = ((w.start.values + w.end.values) // 2).astype(np.int64); chrom = w.chrom.values
fold = np.full(len(w), "none", dtype=object); touch = np.zeros(len(w), bool)
size = {l.split("\t")[0]: int(l.split("\t")[1]) for l in open(FA + ".fai")}
for c in np.unique(chrom):
    m = np.where(chrom == c)[0]; fc = f[f.chrom == c].sort_values("s")
    if not len(fc): continue
    j = np.searchsorted(fc.s.values, mid[m], side="right") - 1
    ok = (j >= 0) & (fc.e.values[np.clip(j, 0, None)] > mid[m]); fold[m[ok]] = fc.fold.values[j[ok]]
    hc = fc[fc.fold.isin(["fold0", "fold1"])]; lo, hi = mid[m] - SEQ_W // 2, mid[m] + SEQ_W // 2
    touch[m] = ((hc.s.values[None, :] < hi[:, None]) & (hc.e.values[None, :] > lo[:, None])).any(1) if len(hc) else False
inb = (mid - SEQ_W // 2 >= 0) & (mid + SEQ_W // 2 <= np.array([size[c] for c in chrom])) & (chrom != "chrX")
role = np.full(len(w), -1, np.int8)
role[inb & np.isin(fold, [f"fold{i}" for i in range(2, 8)]) & ~touch] = 0; role[inb & (fold == "fold0")] = 1; role[inb & (fold == "fold1")] = 2
keep = np.where(role >= 0)[0]; role = role[keep]; Cs = Cs[:, keep]
depth = Cs[:, role == 0].sum(1); factor = np.median(depth) / depth
Y = np.log1p(Cs * factor[:, None]).astype(np.float32)
rng = np.random.default_rng(0)
pick = lambda r: np.sort(rng.choice(np.where(role == r)[0], min(10000, int((role == r).sum())), replace=False))
valid_idx, test_idx = pick(1), pick(2)
LUT = np.full(256, 4, np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
fa = pyfaidx.Fasta(FA, sequence_always_upper=True); X = np.empty((len(keep), SEQ_W), np.uint8)
for i, p in enumerate(keep):
    X[i] = LUT[np.frombuffer(str(fa[chrom[p]][int(mid[p]) - SEQ_W // 2:int(mid[p]) + SEQ_W // 2]).encode(), np.uint8)]
np.savez(f"{OUT}/{D}.npz", seq=X, counts=Cs.astype(np.float32), Y=Y, role=role, valid_idx=valid_idx, test_idx=test_idx,
         states=np.array(train), factor=factor, chrom=chrom[keep].astype(str), mid=mid[keep])
print(D, "states", len(train), "held out and not written", len(held), "peaks train/valid/test", [int((role == r).sum()) for r in (0, 1, 2)],
      "depth min/median", f"{depth.min():.3g} {np.median(depth):.3g}", flush=True)
