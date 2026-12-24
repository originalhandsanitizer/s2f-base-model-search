"""The motif test's expected states from the enrichment (motif_enrich.py), per atlas and per motif (2026-12-23).
Three tiers per motif and state, from that motif's own enrichment in the state's specific peaks:
  expected   log2 enrichment >= UP (2-fold) and z >= 5
  negative   log2 enrichment <= LOW
  ambiguous  everything between: not scored
A motif is kept if it has at least 1 expected state, at most a quarter of the states expected, and at least half negative.
Duplicates: of motifs that are similar in sequence (TOMTOM p < 1e-4) and have correlated enrichment over states (r > 0.7),
only the one with the highest mean enrichment in its expected states is kept. At most TOP motifs per atlas, by that mean.
output: motif_state_map_enrich.tsv (atlas, tf, jaspar_id, states, ambiguous, mean_log2_expected) and a comparison with the
hand-made motif_state_map.tsv on stdout.   usage: python -I motif_map_from_enrich.py"""
import os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); UP, LOW, TOP = 1.0, 0.3, 40
T = np.load(f"{HERE}/motif_enrich/tomtom.npz"); P = np.minimum(T["p"], T["p"].T); tid = {str(x): i for i, x in enumerate(T["ids"])}
old = pd.read_csv(f"{HERE}/motif_state_map.tsv", sep="\t"); rows = []
for A in ("HumanBrainDev", "EncodeHumanAtlas", "Zhang2021Cell72", "HumanBodyDev"):
    z = np.load(f"{HERE}/motif_enrich/{A}.npz"); L, Z = z["log2enr"], z["z"]; ids = [str(x) for x in z["ids"]]; names = [str(x) for x in z["names"]]; st = np.array([str(s) for s in z["states"]]); S = len(st)
    exp = (L >= UP) & (Z >= 5); neg = L <= LOW
    ok = np.where((exp.sum(1) >= 1) & (exp.sum(1) <= S / 4) & (neg.sum(1) >= S / 2))[0]
    score = {i: float(L[i][exp[i]].mean()) for i in ok}; kept = []
    for i in sorted(ok, key=lambda i: -score[i]):
        if any(P[tid[ids[i]], tid[ids[j]]] < 1e-4 and np.corrcoef(L[i], L[j])[0, 1] > 0.7 for j in kept): continue
        kept.append(i)
    print(f"\n== {A}: {S} states; motifs passing {len(ok)}, after removing duplicates {len(kept)}, written {min(len(kept), TOP)}")
    for i in kept[:TOP]:
        rows.append(dict(atlas=A, tf=names[i], jaspar_id=ids[i], states=";".join(st[exp[i]]), ambiguous=";".join(st[~exp[i] & ~neg[i]]), mean_log2_expected=round(score[i], 3)))
        print(f"  {names[i]:16s} {ids[i]:10s} expected {exp[i].sum():2d} ambiguous {(~exp[i] & ~neg[i]).sum():3d} negative {neg[i].sum():3d}  {'; '.join(s[:26] for s in st[exp[i]][:5])}")
    print(f"  -- hand-made map of {A}, read against the enrichment of the same motif:")
    for r in old[old.atlas == A].itertuples():
        i = ids.index(r.jaspar_id); h = np.isin(st, r.states.split(";")); top = st[np.argsort(-L[i])[:3]]
        print(f"  {r.tf:8s} hand-made expected {h.sum():2d}: enriched {int((h & exp[i]).sum())}, ambiguous {int((h & ~exp[i] & ~neg[i]).sum())}, not enriched {int((h & neg[i]).sum())}; enriched states missing from the hand-made list {int((exp[i] & ~h).sum())}; in new map: {'yes' if i in kept[:TOP] else 'no'}")
pd.DataFrame(rows).to_csv(f"{HERE}/motif_state_map_enrich.tsv", sep="\t", index=False)
