"""The sequences of every variant set, extracted once (2026-12-21), so that the fixed evaluator does not read the genome
or parse the tables at every evaluation.
  output  fixed/var.<set>.<fold>.npz: seq (n, 2178) uint8 base codes of the reference genome with the variant at index 1089,
          a1, a2 (n,) codes of the two alleles, label, effect, ref_count_score: the rows of sets/<set>.tsv.gz with that fold
          and label >= 0, in file order.
score_variants.score_sets reads these when present and gives the same numbers as from the tables (checked on 2026-12-21).
usage: python prep_variants.py [set ...]"""
import os, sys, glob, numpy as np, pandas as pd, pyfaidx
HERE = os.path.dirname(os.path.abspath(__file__)); FA = "/grid/koo/home/yuewu/bolero_work/ref_ucsc/hg38.fa"; W = 2178
LUT = np.full(256, 4, np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
fa = pyfaidx.Fasta(FA, sequence_always_upper=True); os.makedirs(f"{HERE}/fixed", exist_ok=True)
for f in sorted(glob.glob(f"{HERE}/sets/*.tsv.gz")):
    name = os.path.basename(f)[:-7]
    if len(sys.argv) > 1 and name not in sys.argv[1:]: continue          # names given: only those sets (the others are left as they are)
    T = pd.read_csv(f, sep="\t")
    for fold in ("fold0", "fold1"):
        t = T[(T.fold == fold) & (T.label >= 0)].reset_index(drop=True); n = len(t); X = np.empty((n, W), np.uint8)
        for i, (c, p) in enumerate(zip(t.chrom, t.pos)):
            X[i] = LUT[np.frombuffer(str(fa[c][p - 1 - W // 2:p - 1 - W // 2 + W]).encode(), np.uint8)]
        code = lambda al: LUT[np.frombuffer("".join(al).encode(), np.uint8)]
        tmp = f"{HERE}/fixed/var.{name}.{fold}.tmp.npz"
        np.savez(tmp, seq=X, a1=code(t.a1), a2=code(t.a2), label=t.label.values, effect=t.effect.values.astype(float),
                 ref_count_score=t.ref_count_score.values.astype(float))
        os.replace(tmp, f"{HERE}/fixed/var.{name}.{fold}.npz"); print(name, fold, n, int((t.label == 1).sum()), flush=True)
