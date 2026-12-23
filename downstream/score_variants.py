"""Variant-effect scores of one trained model on the variant sets matched to its atlas (2026-12-20).
  input     sets/<name>.tsv.gz (varsets.py) and set_state_map.tsv (atlas, set, states joined by ';'), fixed beforehand.
  sequence  in_len bases with the variant at index in_len // 2; allele a1 and allele a2 are written into it in turn.
  predict   every sequence and its reverse complement, mean of the two (plan 3.8, rule 3).
  score     count score = mean over the matched states of (Y_a2 - Y_a1) / ln 2, Y = the model's log1p(scaled count).
  metrics   average precision of |score| for significant against control variants (with the chance level);
            Pearson r of score with the measured effect on the significant variants;
            r with the ChromBPNet count score stored in the file (same sign convention, a check);
            each with a bootstrap standard error over variants (200 resamples, seed 0).
  folds     fold0 by default. fold1 is the final test and is scored only with --final.
score_sets(predict, atlas, states, in_len, fold) is the function the fixed evaluator calls; predict takes a uint8
array (N, in_len) of base codes (A C G T N = 0..4) and returns (N, n_states).
Test on a saved first-round model:  python score_variants.py <search> <run> [--final]"""
import os, sys, json, glob, re, numpy as np, pandas as pd, pyfaidx
from sklearn.metrics import average_precision_score as AP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tests as TS
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.dirname(HERE)
FA = "/grid/koo/home/yuewu/bolero_work/ref_ucsc/hg38.fa"
LUT = np.full(256, 4, np.uint8)
for i, c in enumerate("ACGT"): LUT[ord(c)] = i
COMP = np.array([3, 2, 1, 0, 4], np.uint8)


def boot(fn, n, k=200):
    rng = np.random.default_rng(0); v = []
    for _ in range(k):
        try: v.append(fn(rng.integers(0, n, n)))
        except Exception: pass
    return float(np.nanstd(v)) if len(v) > 10 else float("nan")


def score_sets(predict, atlas, states, in_len, fold="fold0", batch=2048, predict_profile=None):
    m = pd.read_csv(f"{HERE}/set_state_map.tsv", sep="\t"); m = m[m.atlas == atlas]
    fa = None; states = [str(s) for s in states]; out = []
    for _, row in m.iterrows():
        cols = [states.index(s) for s in row.states.split(";")]                 # fails loudly if a mapped state is missing
        h = in_len // 2; pre = f"{HERE}/fixed/var.{row['set']}.{fold}.npz"
        if os.path.exists(pre):                                                 # extracted once by prep_variants.py
            v = np.load(pre); n = len(v["label"]); X = v["seq"][:, 1089 - h:1089 - h + in_len]; alleles = (v["a1"], v["a2"])
            t = pd.DataFrame(dict(label=v["label"], effect=v["effect"], ref_count_score=v["ref_count_score"]))
        else:
            if fa is None: fa = pyfaidx.Fasta(FA, sequence_always_upper=True)
            t = pd.read_csv(f"{HERE}/sets/{row['set']}.tsv.gz", sep="\t"); t = t[(t.fold == fold) & (t.label >= 0)].reset_index(drop=True)
            n = len(t); X = np.empty((n, in_len), np.uint8)
            for i, (c, p) in enumerate(zip(t.chrom, t.pos)):
                X[i] = LUT[np.frombuffer(str(fa[c][p - 1 - h:p - 1 - h + in_len]).encode(), np.uint8)]
            alleles = tuple(LUT[np.frombuffer("".join(al).encode(), np.uint8)] for al in (t.a1, t.a2))
        y, pr = [], []
        for al in alleles:
            Xa = X.copy(); Xa[:, h] = al
            f = TS.chunked(predict, Xa, batch); r = TS.chunked(predict, COMP[Xa[:, ::-1]], batch)
            y.append((f[:, cols].mean(1) + r[:, cols].mean(1)) / 2)
            if predict_profile is not None:                                     # (N, matched states, positions), each row sums to 1
                pr.append(((TS.chunked(predict_profile, Xa, 256, cols) + TS.chunked(predict_profile, COMP[Xa[:, ::-1]], 256, cols)[:, :, ::-1]) / 2).astype(np.float64))
        s = (y[1] - y[0]) / np.log(2); lab = t.label.values == 1; eff = t.effect.values.astype(float); ref = t.ref_count_score.values.astype(float)
        res = dict(set=row["set"], atlas=atlas, states=row.states, fold=fold, n=int(n), n_significant=int(lab.sum()), small=bool(lab.sum() < 150))
        if pr and lab.any() and (~lab).any():                                   # profile score: Jensen-Shannon distance between the two alleles
            m_ = (pr[0] + pr[1]) / 2; kl = lambda a_, b_: (a_ * np.log(np.clip(a_, 1e-12, None) / np.clip(b_, 1e-12, None))).sum(-1)
            js = np.sqrt(np.clip((kl(pr[0], m_) + kl(pr[1], m_)) / 2, 0, None)).mean(1)
            res["profile_average_precision"] = round(float(AP(lab, js)), 4); res["profile_average_precision_se"] = round(boot(lambda j: AP(lab[j], js[j]), n), 4)
        if lab.any() and (~lab).any():
            a = np.abs(s); res["average_precision"] = round(float(AP(lab, a)), 4); res["chance"] = round(float(lab.mean()), 4)
            res["average_precision_se"] = round(boot(lambda j: AP(lab[j], a[j]), n), 4)
        ok = lab & np.isfinite(eff)
        if ok.sum() > 10:
            x, e = s[ok], eff[ok]; res["effect_r"] = round(float(np.corrcoef(x, e)[0, 1]), 4)
            res["effect_r_se"] = round(boot(lambda j: np.corrcoef(x[j], e[j])[0, 1], len(x)), 4)
        ok = np.isfinite(ref)
        if ok.sum() > 10: res["r_with_stored_chrombpnet_score"] = round(float(np.corrcoef(s[ok], ref[ok])[0, 1]), 4)
        out.append(res)
    return out


def load_first_round(search, run):
    """A model of the first round, rebuilt the way pair_scores.py does it. Only for testing this script."""
    import copy, torch, torch.nn.functional as F
    S = f"{R0}/searches/{search}/runs/r1"; atlas = search.split("__")[1]
    z = np.load(f"{R0}/data/{atlas}.npz", allow_pickle=True); states = [str(s) for s in z["states"]]; n_train = int((z["role"] == 0).sum())
    T = json.load(open(f"{S}/out/{run}/result.json"))["diagnostics"]["training"]; ckd = None
    for f in sorted(glob.glob(f"{S}/out/{run}/job*/taken")):
        mm = re.search(r"EVO_CHECKPOINT_DIR=(\S+)", open(f).read())
        if mm: ckd = mm.group(1)
    ck = torch.load(f"{ckd}/checkpoint.pt", map_location="cpu", weights_only=False)
    wd = f"{S}/work/{run}"; os.chdir(wd); sys.path.insert(0, os.path.join(wd, "base")); sys.path.insert(0, wd)
    import recipe as R, model as M
    dev = torch.device("cuda"); model = M.build_model().to(dev); L = int(model.backbone.in_len)
    opts = list(R.make_optimizers(model)); list(R.make_schedulers(opts, n_train // int(round(T["batch_size"])), int(round(T["epochs"]))))
    ema = copy.deepcopy(model).eval() if float(T.get("ema_decay") or 0) > 0 else None
    model.load_state_dict(ck["model"])
    if ema is not None: ema.load_state_dict(ck["ema"])
    net = ema if ema is not None else model
    if T.get("keep_best") and ck["best"].get("state") is not None: net.load_state_dict(ck["best"]["state"])
    net.eval()

    def predict(X):
        with torch.no_grad():
            x = F.one_hot(torch.from_numpy(np.ascontiguousarray(X)).to(dev).long(), 5)[..., :4].transpose(1, 2).float()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(T.get("amp"))): return net(x).float().cpu().numpy()

    def attribute(X, cols):
        """|input x gradient| of the mean output over the state columns, with the gradient centred over the four bases."""
        x = F.one_hot(torch.from_numpy(np.ascontiguousarray(X)).to(dev).long(), 5)[..., :4].transpose(1, 2).float().requires_grad_(True)
        with torch.backends.cudnn.flags(enabled=False):                        # the cuDNN recurrent layers give no gradient in evaluation mode
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(T.get("amp"))): o = net(x).float()[:, cols].mean(1).sum()
            g, = torch.autograd.grad(o, x); g = g.float()
        return ((g - g.mean(1, keepdim=True)) * x).sum(1).abs().detach().cpu().numpy()
    predict.attribute = attribute
    return predict, atlas, states, L


if __name__ == "__main__":
    search, run = sys.argv[1], sys.argv[2]; fold = "fold1" if "--final" in sys.argv else "fold0"
    predict, atlas, states, L = load_first_round(search, run)
    res = score_sets(predict, atlas, states, L, fold)
    os.makedirs(f"{HERE}/test_out", exist_ok=True)
    json.dump(res, open(f"{HERE}/test_out/{search}.{run}.{fold}.json", "w"), indent=1)
    print(pd.DataFrame(res).fillna("").to_string(index=False))
