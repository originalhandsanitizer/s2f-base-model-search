"""Variant sets in one common layout (2026-12-20). Each raw set is read once and written as sets/<name>.tsv.gz:
  chrom, pos (1-based, hg38), a1, a2, label (1 significant, 0 control, -1 neither), effect (measured, a2 against a1;
  empty if the set has none), fold (fold0 = development, fold1 = final test; other folds are not written),
  a1_is_ref (the hg38 base at pos equals a1), ref_count_score (the ChromBPNet count score stored in the file, if any).
Rules: single-base variants only; a row whose hg38 base is neither a1 nor a2 is dropped and counted.
usage: python -I varsets.py [name ...]     (no name: all sets defined below)"""
import os, sys, glob, numpy as np, pandas as pd, pyfaidx
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = f"{HERE}/raw"; OUT = f"{HERE}/sets"
FA = "/grid/koo/home/yuewu/bolero_work/ref_ucsc/hg38.fa"
FOLDS = "/grid/koo/home/yuewu/data_scrut/zemke_train/splits/sequences_human.bed.gz"
rd = lambda p: pd.read_csv(p, sep="\t", low_memory=False, compression="zip" if open(p, "rb").read(2) == b"PK" else "gzip")


def fold_of(chrom, pos0):
    f = pd.read_csv(FOLDS, sep="\t", header=None, names=["chrom", "s", "e", "fold"]); by = {c: g.sort_values("s") for c, g in f.groupby("chrom")}
    chrom = np.asarray(chrom).astype(str); pos0 = np.asarray(pos0).astype(np.int64); out = np.full(len(chrom), "none", dtype=object)
    for c in pd.unique(chrom):
        if c not in by: continue
        m = np.where(chrom == c)[0]; fc = by[c]; j = np.searchsorted(fc.s.values, pos0[m], side="right") - 1
        ok = (j >= 0) & (fc.e.values[np.clip(j, 0, None)] > pos0[m]); out[m[ok]] = fc.fold.values[j[ok]]
    return out


def finish(name, t):
    """t: chrom, pos, a1, a2, label, effect, ref_count_score. Keeps single-base variants on fold0 / fold1 whose hg38 base is an allele."""
    n0 = len(t); t = t[(t.a1.str.len() == 1) & (t.a2.str.len() == 1) & t.a1.isin(list("ACGT")) & t.a2.isin(list("ACGT"))].copy()
    t["fold"] = fold_of(t.chrom, t.pos - 1); t = t[t.fold.isin(["fold0", "fold1"])].copy()
    fa = pyfaidx.Fasta(FA, sequence_always_upper=True)
    base = np.array([str(fa[c][p - 1]) for c, p in zip(t.chrom, t.pos)])
    ok = (base == t.a1.values) | (base == t.a2.values); t["a1_is_ref"] = (base == t.a1.values).astype(int)
    dropped = int((~ok).sum()); t = t[ok].sort_values(["chrom", "pos"]).drop_duplicates(["chrom", "pos", "a1", "a2"])
    os.makedirs(OUT, exist_ok=True); t.to_csv(f"{OUT}/{name}.tsv.gz", sep="\t", index=False)
    for fo in ("fold0", "fold1"):
        m = t.fold == fo
        print(f"{name:28s} {fo}: significant {int((m & (t.label == 1)).sum()):6d} control {int((m & (t.label == 0)).sum()):6d}"
              f" | rows read {n0}, hg38 base is neither allele {dropped}, a1 is the hg38 base {t.a1_is_ref.mean():.3f}", flush=True)


def lcl_african():
    d = rd(glob.glob(RAW + "/african_lcl_caqtl/*.tsv.gz")[0]); d = d[d["var.isused"] == True]
    cs = [c for c in d.columns if c.startswith("pred.chrombpnet") and c.endswith("logfc")]
    finish("lcl_caqtl_african", pd.DataFrame(dict(chrom=d["var.chr"].astype(str), pos=d["var.pos_hg38"].astype(int), a1=d["var.allele1"].astype(str),
           a2=d["var.allele2"].astype(str), label=d["obs.label"].astype(bool).astype(int), effect=d["obs.beta"].astype(float),
           ref_count_score=d[cs].apply(pd.to_numeric, errors="coerce").mean(1))))


def lcl_european():
    d = rd(glob.glob(RAW + "/eu_lcl_caqtl/*.tsv.gz")[0]); d = d[d["var.isused"] == True]
    lab = np.where(d["obs.pval"] < 1e-6, 1, np.where(d["obs.pval"] > 1e-3, 0, -1))      # no label column in the file; cut-offs as in section 4.2 of the plan
    cs = [c for c in d.columns if c.startswith("pred.chrombpnet") and "encsr637xsc." in c and c.endswith("logfc")]
    finish("lcl_caqtl_european", pd.DataFrame(dict(chrom=d["var.chr"].astype(str), pos=d["var.pos_hg38"].astype(int), a1=d["var.allele1"].astype(str),
           a2=d["var.allele2"].astype(str), label=lab, effect=d["obs.beta"].astype(float),
           ref_count_score=d[cs].apply(pd.to_numeric, errors="coerce").mean(1) if cs else np.nan)))


def liver():
    """Currin 2025. Significant = the lead variant of a caQTL peak that lies inside a peak (not its LD proxies);
    control = background variants in peaks without a caQTL. effect = beta of the alternative allele (a2) against the reference (a1)."""
    L = f"{RAW}/liver_caqtl"
    lead = pd.read_csv(f"{L}/liver_significant_caQTL_leadVariants_1kb_analysis_with_populationAlleleFrequencies.bed.gz", sep="\t").drop_duplicates("lead_variant_ID").set_index("lead_variant_ID")
    px = pd.read_csv(f"{L}/caQTL_variants_overlappingPeaks_LD-r2-0.8_withLead.bed.gz", sep="\t"); px = px[px.proxy_ID == px.lead_ID].drop_duplicates("proxy_ID")
    px = px[px.proxy_ID.isin(lead.index)]; v = px.proxy_ID.str.split(":", expand=True)
    # beta is for the alternative allele of the variant ID (chr:pos:ref:alt). The EA column is the allele that raises
    # accessibility (allele_flip = yes exactly when beta < 0), so it cannot be used as the allele beta refers to.
    pos = pd.DataFrame(dict(chrom=v[0].values, pos=v[1].astype(int).values, a1=v[2].values, a2=v[3].values,
                            label=1, effect=lead.beta.reindex(px.proxy_ID).astype(float).values, ref_count_score=np.nan))
    bg = pd.read_csv(f"{L}/background_variants_overlapping_non-caPeaks.bed.gz", sep="\t").drop_duplicates("variant_ID"); v = bg.variant_ID.str.split(":", expand=True)
    neg = pd.DataFrame(dict(chrom=v[0].values, pos=v[1].astype(int).values, a1=v[2].values, a2=v[3].values, label=0, effect=np.nan, ref_count_score=np.nan))
    finish("liver_caqtl", pd.concat([pos, neg], ignore_index=True))


MUSCLE = {"muscle_type1": "Type_1", "muscle_type2a": "Type_2a", "muscle_type2x": "Type_2x", "muscle_fap": "FAP"}
def muscle():
    """Varshney 2026. Lead variant of each tested peak, within 250 bp of the peak centre. Significant: q < 0.05; control: q > 0.5.
    effect = beta of the effect allele (a2) against the other allele (a1)."""
    import tarfile
    t = tarfile.open(f"{RAW}/muscle_caqtl_varshney2026/caqtl_permute.tar.gz")
    for m in t:
        cell = os.path.basename(m.name).split(".")[0]
        for name, c in MUSCLE.items():
            if not (m.isfile() and c == cell): continue
            d = pd.read_csv(t.extractfile(m), sep="\t"); d = d[d["distance_var_pheno"].abs() <= 250]; v = d["variant"].str.split(":", expand=True)
            lab = np.where(d["qvalue"] < 0.05, 1, np.where(d["qvalue"] > 0.5, 0, -1))
            finish(name, pd.DataFrame(dict(chrom=v[0].values, pos=v[1].astype(int).values, a1=d["other_allele"].astype(str).values, a2=d["effect_allele"].astype(str).values,
                                           label=lab, effect=d["beta"].astype(float).values, ref_count_score=np.nan)))


AERTS = {"aerts_sn_oligo": ("SN", "Oligo"), "aerts_cc_oligo": ("CC", "Oligo"), "aerts_sn_astro": ("SN", "Astro"), "aerts_cc_astro": ("CC", "Astro"),
         "aerts_sn_opc": ("SN", "OPC"), "aerts_cc_opc": ("CC", "OPC"), "aerts_cc_l23_it": ("CC", "L23_IT"), "aerts_cc_l5_it": ("CC", "L5_IT"),
         "aerts_cc_l6_it": ("CC", "L6_IT"), "aerts_sn_microglia": ("SN", "Micro-PVM"), "aerts_cc_microglia": ("CC", "Micro-PVM")}
AERTS_MORE = {"aerts_cc_l4_it": ("CC", "L4_IT"), "aerts_cc_l6_ct": ("CC", "L6_CT"), "aerts_cc_sst": ("CC", "Sst"), "aerts_cc_vip": ("CC", "Vip")}   # added 2026-12-22
RELAXED_PIP = 0.1                                          # the relaxed tier: PIP at least this and allele-specific accessibility at the same peak (q < 0.05)


def load_chain(path):
    import gzip
    B = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            w = line.split()
            if not w: continue
            if w[0] == "chain": score, tn, ts, qn, qsize, qstr, qs = int(w[1]), w[2], int(w[5]), w[7], int(w[8]), w[9], int(w[10]); t_, q = ts, qs
            else:
                sz = int(w[0]); B.setdefault(tn, []).append((t_, t_ + sz, qn, qstr, q, qsize, score)); t_ += sz; q += sz
                if len(w) == 3: t_ += int(w[1]); q += int(w[2])
    return {c: (np.array([x[0] for x in sorted(L)]), sorted(L)) for c, L in B.items()}


def lift(CH, c, p):
    best = None
    if c in CH:
        st, L = CH[c]; j = np.searchsorted(st, p, side="right") - 1
        while j >= 0 and p - L[j][0] < 1_000_000:
            b = L[j]
            if b[0] <= p < b[1] and (best is None or b[6] > best[6]): best = b
            j -= 1
    if best is None: return None, -1
    q = best[4] + (p - best[0]); return best[2], (q if best[3] == "+" else best[5] - 1 - q)


def aerts_tables():
    """The fine-mapping table restricted to variants inside the 500-bp peak, with the q value of allele-specific accessibility
    (ASCA) of the same variant at the same peak (Benjamini-Hochberg within region and cell type over the in-peak single-base
    variants the ASCA file lists; NaN if the variant is not in that file), and the slopes of the significant-caQTL table."""
    A = f"{RAW}/brain_caqtl_aerts2026"
    cs = pd.read_csv(f"{A}/caQTL_credible_set_variants_combined.tsv.gz", sep="\t", usecols=["region", "cell_type", "phenotype_id", "variant_id", "pip", "inside_500bp"])
    cs = cs[cs.inside_500bp.astype(str).str.lower() == "true"]
    a = pd.read_csv(f"{A}/ASCA_combined.region2500_peak1000.caqtl_1kb_30PCs_fdr0.05.tsv.gz", sep="\t",
                    usecols=["pos", "variant_id", "TEST.SNP.REF.ALLELE", "TEST.SNP.ALT.ALLELE", "P.VALUE", "peak_id", "brain_region", "cell_type"])
    a = a[(a["TEST.SNP.REF.ALLELE"].str.len() == 1) & (a["TEST.SNP.ALT.ALLELE"].str.len() == 1)]
    pk = a.peak_id.str.extract(r":(\d+)-(\d+)").astype(int); a = a[(a.pos > pk[0]) & (a.pos <= pk[1])]
    a = a.sort_values("P.VALUE").drop_duplicates(["brain_region", "cell_type", "variant_id", "peak_id"])
    def bh(p):
        p = np.asarray(p); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]; return q
    a["asca_q"] = a.groupby(["brain_region", "cell_type"])["P.VALUE"].transform(bh)
    cs = cs.merge(a.rename(columns={"brain_region": "region", "peak_id": "phenotype_id"})[["region", "cell_type", "variant_id", "phenotype_id", "asca_q"]],
                  on=["region", "cell_type", "variant_id", "phenotype_id"], how="left")
    sg = pd.read_csv(f"{A}/caQTL_significant_1kb_30PCs_fdr0.05.tsv.gz", sep="\t", usecols=["region", "cell_type", "variant_id", "slope"])
    return cs, sg


def aerts(names=None):
    """Aerts lab 2026 brain caQTL (T2T-CHM13, converted to hg38). From the fine-mapping table, variants inside the 500-bp peak.
    Two tiers, reported separately (the person, 2026-12-22):
      <name>          strict: significant = PIP >= 0.5, control = PIP < 0.01 (unchanged definition)
      <name>_relaxed  relaxed: significant = PIP >= RELAXED_PIP and allele-specific accessibility at the same peak with q < 0.05,
                      control = PIP < 0.01. Weaker evidence: the allele-specific reads are shared by the variants of one peak.
    effect = slope of the significant-caQTL table where the variant is listed (alternative allele a2 against reference a1), empty otherwise."""
    CH = load_chain(f"{RAW}/ucsc_chain/hs1ToHg38.over.chain.gz"); cs0, sg = aerts_tables()
    comp = str.maketrans("ACGT", "TGCA")
    for name, (reg, ct) in {**AERTS, **AERTS_MORE}.items():
        for tier in ("", "_relaxed"):
            if names and name + tier not in names: continue
            g = cs0[(cs0.region == reg) & (cs0.cell_type == ct)]
            if tier: sig = (g.pip >= RELAXED_PIP) & (g.asca_q < 0.05); g = g[sig | (g.pip < 0.01)].assign(sig=sig)
            else: g = g[(g.pip >= 0.5) | (g.pip < 0.01)]; g = g.assign(sig=g.pip >= 0.5)
            g = g.sort_values(["sig", "pip"], ascending=False).drop_duplicates("variant_id")
            sl = sg[(sg.region == reg) & (sg.cell_type == ct)].drop_duplicates("variant_id").set_index("variant_id").slope
            rows = []
            for vid, s_ in zip(g.variant_id, g.sig):
                c, p, r, a = vid.split("_"); hc, hp = lift(CH, c, int(p) - 1)
                if hc is None or len(r) != 1 or len(a) != 1: continue
                rows.append((hc, hp + 1, r, a, int(s_), float(sl.get(vid, np.nan)), np.nan, vid))
            t = pd.DataFrame(rows, columns=["chrom", "pos", "a1", "a2", "label", "effect", "ref_count_score", "vid"])
            # a variant on a minus-strand chain block has its alleles complemented in hg38
            minus = np.array([lift_strand(CH, v) for v in t.vid]) if len(t) else np.zeros(0, bool)
            t.loc[minus, "a1"] = t.loc[minus, "a1"].str.translate(comp); t.loc[minus, "a2"] = t.loc[minus, "a2"].str.translate(comp)
            finish(name + tier, t.drop(columns="vid"))


def lift_strand(CH, vid):
    c, p = vid.split("_")[:2]; p = int(p) - 1; st, L = CH[c]; j = np.searchsorted(st, p, side="right") - 1; best = None
    while j >= 0 and p - L[j][0] < 1_000_000:
        b = L[j]
        if b[0] <= p < b[1] and (best is None or b[6] > best[6]): best = b
        j -= 1
    return best is not None and best[3] == "-"


UDACHA = {"udacha_b_cells": "dnase/B-cells.tsv", "udacha_cd8_t": "atac/CD8+_T-cells.tsv", "udacha_cd4_t": "atac/CD4+_T-cells.tsv",
          "udacha_cd14_monocytes": "dnase/CD14+_monocytes.tsv", "udacha_macrophages": "atac/MDM_monocyte_derived_macrophages_.tsv",
          "udacha_islets": "atac/pancreatic_islets.tsv"}
def udacha():
    """UDACHA allele-specific accessibility (hg38; a1 = reference, a2 = alternative). Significant: FDR < 0.05; control: FDR > 0.5.
    effect = the combined effect size, positive if the alternative allele is preferred."""
    import zipfile, io
    z = zipfile.ZipFile(f"{RAW}/udacha_allele_specific/UDACHA_IceKing_May2023_release.zip")
    for name, f in UDACHA.items():
        d = pd.read_csv(io.BytesIO(z.read(f)), sep="\t")
        lab = np.where(d["fdr_comb_pval"] < 0.05, 1, np.where(d["fdr_comb_pval"] > 0.5, 0, -1))
        eff = np.where(d["pref_allele"] == "alt", 1.0, -1.0) * d["comb_es"].astype(float).values
        finish(name, pd.DataFrame(dict(chrom=d["#chr"].astype(str).values, pos=d["end"].astype(int).values, a1=d["ref"].astype(str).values, a2=d["alt"].astype(str).values,
                                       label=lab, effect=eff, ref_count_score=np.nan)))


SETS = {"lcl_caqtl_african": lcl_african, "lcl_caqtl_european": lcl_european, "liver": liver, "muscle": muscle, "aerts": aerts, "udacha": udacha}
if __name__ == "__main__":
    for n in (sys.argv[1:] or list(SETS)): SETS[n]()
