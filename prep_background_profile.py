"""Re-lays the sparse background profiles of data/<D>.background.npz by window, the order training reads them in.
Writes data/<D>.background.profile.npz: ptr (N+1 int64), col (int32, = state * 1064 + position), val (uint8), states.
The entries of window n are col[ptr[n]:ptr[n+1]], val[ptr[n]:ptr[n+1]]. Checks the totals against the stored counts.
Usage: prep_background_profile.py <D>"""
import sys, numpy as np
D = sys.argv[1]; R = "/grid/koo/home/yuewu/evo_search/s2f"; b = np.load(f"{R}/data/{D}.background.npz", allow_pickle=True)
ptr_s, I, V = b["prof_ptr"], b["prof_idx"], b["prof_val"]; S = len(ptr_s) - 1; N = b["seq"].shape[0]
win = (I // 1064).astype(np.int64); n_per = np.bincount(win, minlength=N); ptr = np.concatenate([[0], np.cumsum(n_per)]).astype(np.int64)
col = np.empty(len(I), np.int32); val = np.empty(len(I), np.uint8); fill = ptr[:-1].copy()
for s in range(S):                                         # states in order, so entries of a window end up sorted by state, then position
    a, e = ptr_s[s], ptr_s[s + 1]; w = win[a:e]; first = np.r_[True, w[1:] != w[:-1]]; start = np.where(first)[0]
    rank = np.arange(len(w)) - np.repeat(start, np.diff(np.r_[start, len(w)])); dst = fill[w] + rank
    col[dst] = s * 1064 + (I[a:e] % 1064).astype(np.int32); val[dst] = V[a:e]; fill += np.bincount(w, minlength=N)
assert np.array_equal(fill, ptr[1:])
# check: insertions in the central 500 bp per state and window equal the stored counts (where nothing was clipped at 255)
pos = col % 1064; st = col // 1064; inner = (pos >= 282) & (pos < 782); wn = np.repeat(np.arange(N), n_per)
got = np.zeros((S, N), np.int64); np.add.at(got, (st[inner], wn[inner]), val[inner].astype(np.int64)); diff = int((got != b["counts"]).sum())
np.savez(f"{R}/data/{D}.background.profile.npz", ptr=ptr, col=col, val=val, states=np.int64(S))
print(D, "windows", N, "states", S, "entries", len(col), "GB", round((col.nbytes + val.nbytes + ptr.nbytes) / 1e9, 2), "state-window counts that differ from the stored 500-bp counts:", diff, "of", S * N, flush=True)
