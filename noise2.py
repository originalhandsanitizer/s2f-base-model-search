"""Rerun: run-to-run noise per search from s2f/baselines2/<search>_s<seed>/result.json (seeds 0-2): the sample standard
deviation of the score (validation deviation r) -> baselines2/noise.tsv (search, noise, seeds, mean), as in the first round.
A search with fewer than two scored seeds gets no line, so launch2.sh will not start it."""
import json, glob, os, numpy as np
R = "/grid/koo/home/yuewu/evo_search/s2f"; out = []
for d in sorted(os.listdir(R + "/searches2")):
    v = []
    for f in sorted(glob.glob(f"{R}/baselines2/{d}_s*/result.json")):
        s = json.load(open(f)).get("score")
        if isinstance(s, (int, float)) and np.isfinite(s): v.append(s)
    print(d, np.round(v, 4)); 
    if len(v) >= 2: out.append("%s\t%.4f\t%d\t%.4f" % (d, max(np.std(v, ddof=1), 0.0001), len(v), np.mean(v)))
open(R + "/baselines2/noise.tsv", "w").write("\n".join(out) + "\n")
