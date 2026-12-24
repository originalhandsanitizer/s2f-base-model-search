"""All downstream tests of one trained model, in one call (2026-12-21). This is what the fixed evaluator runs after
every training.
  run_all(predict, atlas, states, in_len, fold="fold0", attribute=None, predict_profile=None) -> dict
    variants     score_variants.score_sets   (count score; profile score too if predict_profile is given)
    motifs       tests.motif_test
    attribution  tests.attribution_test      (only if attribute is given)
    transfer     tests.transfer_test         (only for atlases with a matched partner)
    summary      the few numbers shown to the search agent
fold0 is the development fold and the default. fold1 is the final test: scored once, at the end, and never shown to the agent.
The fixed inputs (sets/, fixed/, the three *_state_map.tsv) must not change during a round of searches.
Test on a saved first-round model:  python run_downstream.py <search> <run> [--final]"""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import score_variants as SV, tests as TS


def run_all(predict, atlas, states, in_len, fold="fold0", attribute=None, predict_profile=None):
    t0 = time.time(); res = dict(atlas=atlas, fold=fold, in_len=int(in_len)); took = {}; lap = [t0]
    def mark(k): took[k] = round(time.time() - lap[0], 1); lap[0] = time.time()
    res["variants"] = SV.score_sets(predict, atlas, states, in_len, fold, predict_profile=predict_profile)
    mark("variants"); res["motifs"] = TS.motif_test(predict, atlas, states, in_len) if os.path.exists(f"{HERE}/fixed/{atlas}.motif_homer.npz") else []
    mark("motifs"); res["attribution"] = []
    if attribute is not None:
        try: res["attribution"] = TS.attribution_test(attribute, atlas, states, in_len, fold)
        except RuntimeError as e: res["attribution_error"] = str(e)[:200]      # e.g. a model whose forward pass blocks gradients
    mark("attribution"); res["transfer"] = TS.transfer_test(predict, atlas, states, in_len, fold); mark("transfer"); res["seconds_by_test"] = took
    # two tiers of variant sets, summarised apart (2026-12-22): strict (the sets as before) and relaxed (set names ending in _relaxed:
    # weaker evidence that the variant is causal, more variants)
    big = [v for v in res["variants"] if not v["small"] and not v["set"].endswith("_relaxed")]; m = lambda L: round(float(np.mean(L)), 4) if len(L) else None
    rel = [v for v in res["variants"] if not v["small"] and v["set"].endswith("_relaxed")]
    res["summary"] = dict(
        variant_relaxed_sets_used=len(rel),
        variant_relaxed_average_precision_over_chance=m([v["average_precision"] - v["chance"] for v in rel if "average_precision" in v]),
        variant_relaxed_effect_r=m([v["effect_r"] for v in rel if "effect_r" in v]),
        variant_relaxed_profile_average_precision_over_chance=m([v["profile_average_precision"] - v["chance"] for v in rel if "profile_average_precision" in v]),
        variant_sets_used=len(big),
        variant_average_precision_over_chance=m([v["average_precision"] - v["chance"] for v in big if "average_precision" in v]),
        variant_effect_r=m([v["effect_r"] for v in big if "effect_r" in v]),
        variant_profile_average_precision_over_chance=m([v["profile_average_precision"] - v["chance"] for v in big if "profile_average_precision" in v]),
        motif_auroc=m([x["auroc"] for x in res["motifs"]]), motif_factors=len(res["motifs"]),
        transfer_deviation_r=m([x["deviation_r"] for x in res["transfer"]]), transfer_ceiling=m([x["ceiling_deviation_r"] for x in res["transfer"]]),
        seconds=round(time.time() - t0, 1))
    return res


if __name__ == "__main__":
    import pandas as pd
    search, run = sys.argv[1], sys.argv[2]; fold = "fold1" if "--final" in sys.argv else "fold0"
    t0 = time.time(); predict, atlas, states, L = SV.load_first_round(search, run); print("model loaded in", round(time.time() - t0, 1), "s", flush=True)
    res = run_all(predict, atlas, states, L, fold, attribute=predict.attribute)
    os.makedirs(f"{HERE}/test_out", exist_ok=True); json.dump(res, open(f"{HERE}/test_out/{search}.{run}.{fold}.all.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    for k in ("variants", "motifs", "attribution", "transfer"):
        if res[k]: print(f"-- {k}"); print(pd.DataFrame(res[k]).drop(columns=["atlas", "fold", "states"], errors="ignore").fillna("").to_string(index=False), flush=True)
    print("-- summary"); print(json.dumps(res["summary"], indent=1))
