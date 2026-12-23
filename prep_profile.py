"""Per-base Tn5 insertion profiles for the peaks and training states of data/<D>.npz (2026-12-20).
  input    one insertion bigWig per state (both fragment ends, unstranded, no smoothing), <bw_dir>/<state>.bw.
           Only the states listed in data/<D>.npz are opened, so held-out states are never read.
  window   [mid - 532, mid + 532): the central 1,000 bp of a 2,114-bp input plus the +-32 bp of jitter that the
           2,178-bp stored sequence allows. For a crop starting at offset j (0..64) of the stored sequence the
           profile target is columns j .. j + 1000.
  output   data/<D>.profile.npy, uint8, shape (states, peaks, 1064), same state and peak order as data/<D>.npz.
           Counts above 255 are clipped; how many is printed. data/<D>.profile.check.tsv compares, per state, the
           insertions in the 500-bp peak with the count stored in the npz.
Usage: prep_profile.py <D> <bw_dir> [workers]"""
import sys, os, numpy as np, pyBigWig
from multiprocessing import Pool
D, BW = sys.argv[1], sys.argv[2]; NW = int(sys.argv[3]) if len(sys.argv) > 3 else 8
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/data/{D}.profile.npy"; HALF = 532
d = np.load(f"{HERE}/data/{D}.npz", allow_pickle=True)
states = [str(s) for s in d["states"]]; chrom = d["chrom"].astype(str); mid = d["mid"].astype(np.int64); counts = d["counts"]
S, P = len(states), len(mid)
order = np.lexsort((mid, chrom))


def one(si):
    bw = pyBigWig.open(f"{BW}/{states[si]}.bw"); sizes = bw.chroms()
    out = np.lib.format.open_memmap(OUT, mode="r+"); buf = np.zeros((P, 2 * HALF), np.uint8)
    clipped = 0; vmax = 0.0; peak500 = np.zeros(P, np.float64)
    for p in order:
        c = chrom[p]
        if c not in sizes: continue
        v = np.nan_to_num(bw.values(c, int(mid[p]) - HALF, int(mid[p]) + HALF, numpy=True))
        peak500[p] = v[HALF - 250:HALF + 250].sum(); m = v.max()
        if m > 255: clipped += int((v > 255).sum()); vmax = max(vmax, float(m))
        buf[p] = np.minimum(v, 255)
    out[si] = buf; out.flush(); del out; bw.close()
    r = float(np.corrcoef(np.log1p(peak500), np.log1p(counts[si]))[0, 1])
    return si, int(buf.sum(dtype=np.int64)), clipped, vmax, float(peak500.sum()), float(counts[si].sum()), r


if __name__ == "__main__":
    missing = [s for s in states if not os.path.exists(f"{BW}/{s}.bw")]
    assert not missing, missing[:5]
    np.lib.format.open_memmap(OUT, mode="w+", dtype=np.uint8, shape=(S, P, 2 * HALF)).flush()
    print(D, "states", S, "peaks", P, "file GB", round(S * P * 2 * HALF / 1e9, 1), flush=True)
    rows = []
    with Pool(NW) as pool:
        for r in pool.imap_unordered(one, range(S)):
            rows.append(r); print(states[r[0]], "insertions", r[1], "clipped", r[2], "r with stored count", round(r[6], 4), flush=True)
    rows.sort()
    with open(f"{HERE}/data/{D}.profile.check.tsv", "w") as f:
        f.write("state\tinsertions in 1064 bp\tpositions clipped at 255\tlargest value clipped\tinsertions in the 500-bp peaks\tstored count\tr of log1p, bigWig peak sum vs stored count\n")
        for r in rows: f.write("\t".join([states[r[0]]] + [f"{x:.6g}" for x in r[1:]]) + "\n")
    rr = np.array([r[6] for r in rows])
    print("done | clipped positions", sum(r[2] for r in rows), "| r with stored count min/median", round(rr.min(), 4), round(float(np.median(rr)), 4), flush=True)
