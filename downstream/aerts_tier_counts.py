"""Counts for choosing the relaxed tier of the Aerts brain sets (2026-12-22): for each cortex / substantia nigra cell type,
single-base variants inside the 500-bp peak on fold0 / fold1 under several rules. No model is used.
usage: python -I aerts_tier_counts.py > aerts_tier_counts.tsv"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import varsets as V
CH = V.load_chain(f"{V.RAW}/ucsc_chain/hs1ToHg38.over.chain.gz"); cs, sg = V.aerts_tables()
cs = cs[cs.pip >= 0.05].sort_values("pip", ascending=False).drop_duplicates(["region", "cell_type", "variant_id"])
w = cs.variant_id.str.split("_", expand=True); cs = cs[(w[2].str.len() == 1) & (w[3].str.len() == 1)].copy(); w = w.loc[cs.index]
L = [lift(c, int(p) - 1) for lift in [lambda c, p: V.lift(CH, c, p)] for c, p in zip(w[0], w[1])]
cs["hc"] = [x[0] for x in L]; cs["hp"] = [x[1] for x in L]; cs = cs[cs.hc.notna()].copy(); cs["fold"] = V.fold_of(cs.hc, cs.hp)
has = set(zip(sg.region, sg.cell_type, sg.variant_id)); cs["slope"] = [k in has for k in zip(cs.region, cs.cell_type, cs.variant_id)]
RULES = {"pip0.9": cs.pip >= 0.9, "pip0.5": cs.pip >= 0.5, "pip0.2_asca": (cs.pip >= 0.2) & (cs.asca_q < 0.05), "pip0.1_asca": (cs.pip >= 0.1) & (cs.asca_q < 0.05),
         "pip0.05_asca": (cs.pip >= 0.05) & (cs.asca_q < 0.05), "pip0.2": cs.pip >= 0.2, "pip0.1": cs.pip >= 0.1}
print("region\tcell_type\t" + "\t".join(f"{r} fold0/fold1 (with slope)" for r in RULES))
for (reg, ct), g in cs.groupby(["region", "cell_type"]):
    out = []
    for r, m in RULES.items():
        x = g[m.loc[g.index]]; out.append(f"{(x.fold == 'fold0').sum()}/{(x.fold == 'fold1').sum()} ({(x.slope & x.fold.isin(['fold0', 'fold1'])).sum()})")
    print(f"{reg}\t{ct}\t" + "\t".join(out), flush=True)
