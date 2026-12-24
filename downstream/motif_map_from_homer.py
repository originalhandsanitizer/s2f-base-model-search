"""The motif test's expected states from HOMER's known-motif enrichment (homer_enrich.py), per atlas and motif (2026-12-24).
Three tiers per motif and state, from HOMER's own numbers for that motif in the state's specific peaks:
  expected   q (Benjamini) <= 0.05 and fold (% of target peaks with the motif / % of background peaks) >= UP
  negative   not enriched: p > 0.05, or fold <= LOW
  ambiguous  everything between: not scored
A motif is kept if it has at least MIN_EXP expected states, at most a quarter of the states expected and at least half negative.
Duplicates: of motifs of the same HOMER family (the name in brackets, e.g. bZIP, Homeobox) whose log2 fold over states
correlates above 0.7, only the one with the highest mean log2 fold in its expected states is kept. At most TOP per atlas.
output: motif_state_map_homer.tsv (atlas, key (h + position in HOMER's library), tf, motif, family, states, ambiguous, mean_log2_fold_expected)
usage: python -I motif_map_from_homer.py"""
import os, re, glob, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); LIB = "/grid/koo/home/yuewu/evo_search/tools/homer/data/knownTFs/vertebrates/known.motifs"; ATLASES = ("HumanBrainDev", "EncodeHumanAtlas", "Zhang2021Cell72", "HumanBodyDev")


def table(A):
    t = pd.concat([pd.read_csv(f, sep="\t") for f in sorted(glob.glob(f"{HERE}/motif_homer/{A}.part*.tsv.gz"))])
    t = t.drop_duplicates(["state", "motif"])      # two library entries share a name; the first is used
    t["fold"] = t.pct_target.str.rstrip("%").astype(float).clip(lower=0.01) / t.pct_background.str.rstrip("%").astype(float).clip(lower=0.01)
    piv = lambda c: t.pivot(index="motif", columns="state", values=c)
    return piv("fold"), piv("q"), piv("log_p")


def build(A, states, UP=1.5, LOW=1.1, MIN_EXP=2, TOP=40):
    F, Q, LP = table(A); F, Q, LP = F[states], Q[states], LP[states]; names = list(F.index); S = len(states); L = np.log2(F.values)
    exp = (Q.values <= 0.05) & (F.values >= UP); neg = (LP.values > np.log(0.05)) | (F.values <= LOW); neg &= ~exp
    ok = np.where((exp.sum(1) >= MIN_EXP) & (exp.sum(1) <= S / 4) & (neg.sum(1) >= S / 2))[0]
    fam = [(re.search(r"\(([^)]*)\)", n) or [None, "?"])[1] for n in names]; score = {i: float(L[i][exp[i]].mean()) for i in ok}; kept = []
    for i in sorted(ok, key=lambda i: -score[i]):
        if any(fam[i] == fam[j] and np.corrcoef(L[i], L[j])[0, 1] > 0.7 for j in kept): continue
        kept.append(i)
    st = np.array(states)
    lib = {}
    for k, l in enumerate(x for x in open(LIB) if x.startswith(">")): lib.setdefault(l.rstrip("\n").split("\t")[1], k)      # position in HOMER's library; first entry of a repeated name
    return [dict(atlas=A, key="h%03d" % lib[names[i]], tf=names[i].split("(")[0].split("/")[0], motif=names[i], family=fam[i], states=";".join(st[exp[i]]), ambiguous=";".join(st[~exp[i] & ~neg[i]]),
                 mean_log2_fold_expected=round(score[i], 3)) for i in kept[:TOP]], len(ok), len(kept)


if __name__ == "__main__":
    rows = []
    for A in ATLASES:
        states = [str(s) for s in np.load(f"{os.path.dirname(HERE)}/data/{A}.npz", allow_pickle=True)["states"]]
        r, n_ok, n_kept = build(A, states); rows += r
        print(f"\n== {A}: {len(states)} states; motifs passing {n_ok}, after removing duplicates {n_kept}, written {len(r)}")
        for x in r: print(f"  {x['tf']:16s} {x['family']:12s} expected {len(x['states'].split(';')):2d} ambiguous {len([a for a in x['ambiguous'].split(';') if a]):3d}  log2 fold {x['mean_log2_fold_expected']:.2f}  {'; '.join(s[:26] for s in x['states'].split(';')[:4])}")
    pd.DataFrame(rows).to_csv(f"{HERE}/motif_state_map_homer.tsv", sep="\t", index=False)
