"""All-against-all similarity of the JASPAR motifs (TOMTOM p values, memelite), for grouping them into families (2026-12-22).
output: motif_enrich/tomtom.npz: ids, names, p (motifs x motifs).   usage: python motif_similarity.py"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import prep_downstream as P
from memelite import tomtom
M = P.read_meme(P.MEME); ids = [k[0] for k in M]; names = [k[1] for k in M]
Q = [np.ascontiguousarray(((v + 0.01) / 1.04).T) for v in M.values()]
out = tomtom(Q, Q, n_jobs=4); p = np.asarray(out[0])
os.makedirs(f"{HERE}/motif_enrich", exist_ok=True); np.savez(f"{HERE}/motif_enrich/tomtom.npz", ids=np.array(ids), names=np.array(names), p=p.astype(np.float64))
print(p.shape, float(np.median(p)), flush=True)
