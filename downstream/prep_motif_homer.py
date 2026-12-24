"""Fixed input of the motif test from HOMER's motifs (2026-12-24): fixed/<atlas>.motif_homer.npz with the same 200 background
sequences as fixed/<atlas>.motif.npz (fold0 peak sequences, dinucleotide-shuffled, seed 0) and, for every row of
motif_state_map_homer.tsv, the most likely base at each position of the HOMER motif (motif_<key>).
usage: python -I prep_motif_homer.py"""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); LIB = "/grid/koo/home/yuewu/evo_search/tools/homer/data/knownTFs/vertebrates/known.motifs"
pwm, name, rows = [], None, []
for l in open(LIB):
    if l.startswith(">"):
        if name: pwm.append((name, np.array(rows)))
        name, rows = l.rstrip("\n").split("\t")[1], []
    elif l.strip(): rows.append([float(x) for x in l.split()])
pwm.append((name, np.array(rows)))
mm = pd.read_csv(f"{HERE}/motif_state_map_homer.tsv", sep="\t", keep_default_na=False)
for A, g in mm.groupby("atlas"):
    bg = np.load(f"{HERE}/fixed/{A}.motif.npz")["background"]; d = {}
    for r in g.itertuples():
        n, p = pwm[int(r.key[1:])]; assert n == r.motif; d[f"motif_{r.key}"] = p.argmax(1).astype(np.uint8)
    np.savez(f"{HERE}/fixed/{A}.motif_homer.npz", background=bg, keys=np.array(list(g.key)), **d)
    print(A, len(d), "motifs; lengths", min(len(v) for v in d.values()), "to", max(len(v) for v in d.values()), flush=True)
