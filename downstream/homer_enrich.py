"""Known-motif enrichment in the cell-state-specific peaks of one atlas with HOMER (2026-12-24), the standard tool, in place of
the home-made count of motif_enrich.py. No model is used. Only training states and training-fold peaks are read.

  specific peaks  the same rule as motif_enrich.py: for a state, among training-fold peaks at least as accessible in the state
                  as the state's median peak, the 3,000 peaks with the largest (value in the state - mean over the other states).
  HOMER           findMotifsGenome.pl <specific peaks> hg38.fa <out> -size 200 -bg <background> -mset vertebrates -nomotif
                  i.e. HOMER's defaults: 200 bp around the peak centre, its library of 472 known vertebrate motifs, its own GC
                  matching of the background and its binomial test. The background is 50,000 of the atlas's own training-fold
                  peaks, drawn at random once per atlas (seed 1), so that what comes out is specific to the state and not
                  common to all open chromatin. 50,000 is the size HOMER itself uses for a background; with all ~190,000
                  peaks and all 1,049 motifs one state took more than 20 minutes.
  output          motif_homer/<atlas>.part<k>.tsv.gz, written state by state: one line per state and motif, HOMER's
                  knownResults.txt columns as they are (name, consensus, p, log p, q (Benjamini), targets with motif,
                  % targets, background with motif, % background).
HOMER writes many small files per run; they go to the node's local disk and only the table is kept.
usage: python -I homer_enrich.py <atlas> <local work dir> <n parallel> <part> <n parts>"""
import os, sys, subprocess, gzip, threading, numpy as np
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.dirname(HERE)
HOMER = "/grid/koo/home/yuewu/evo_search/tools/homer/bin"; GENOME = "/grid/koo/home/yuewu/bolero_work/ref_ucsc/hg38.fa"; N_SPEC, N_BG = 3000, 50000


def main(atlas, work, par, part, nparts):
    z = np.load(f"{R0}/data/{atlas}.npz", allow_pickle=True); states = [str(s) for s in z["states"]]
    tr = np.where(z["role"] == 0)[0]; Y = z["Y"][:, tr].astype(np.float32); S, N = Y.shape; chrom, mid = z["chrom"][tr], z["mid"][tr]
    os.makedirs(work, exist_ok=True); tot = Y.sum(0)
    bed = lambda idx, f: open(f, "w").write("".join("%s\t%d\t%d\tp%d\t.\t+\n" % (chrom[i], mid[i] - 100, mid[i] + 100, i) for i in idx))
    bed(np.sort(np.random.default_rng(1).choice(N, min(N_BG, N), replace=False)), f"{work}/all.bed")
    env = dict(os.environ, PATH=HOMER + ":" + os.environ["PATH"]); lock = threading.Lock()
    os.makedirs(f"{HERE}/motif_homer", exist_ok=True); out = f"{HERE}/motif_homer/{atlas}.part{part}.tsv.gz"
    with gzip.open(out, "wt") as f: f.write("state\tmotif\tconsensus\tp\tlog_p\tq\tn_target\tpct_target\tn_background\tpct_background\n")
    def one(s):
        d = Y[s] - (tot - Y[s]) / (S - 1); d[Y[s] < np.median(Y[s])] = -np.inf
        bed(np.argsort(-d)[:N_SPEC], f"{work}/s{s}.bed"); o = f"{work}/s{s}"
        r = subprocess.run(["findMotifsGenome.pl", f"{work}/s{s}.bed", GENOME, o, "-size", "200", "-bg", f"{work}/all.bed", "-mset", "vertebrates",
                            "-nomotif", "-p", "4", "-preparsedDir", f"{work}/pre"], env=env, capture_output=True, text=True)
        if not os.path.isfile(o + "/knownResults.txt"): raise RuntimeError("HOMER failed for %s: %s" % (states[s], r.stderr[-500:]))
        rows = open(o + "/knownResults.txt").read().rstrip("\n").split("\n"); subprocess.run(["rm", "-rf", o])
        with lock:
            with gzip.open(out, "at") as f:
                for x in rows[1:]: f.write(states[s] + "\t" + x + "\n")
            print(s, states[s], len(rows) - 1, "motifs; top:", rows[1].split("\t")[0][:50], rows[1].split("\t")[2], flush=True)
    with ThreadPoolExecutor(par) as ex: list(ex.map(one, [s for s in range(S) if s % nparts == part]))
    print("done", atlas, "part", part, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
