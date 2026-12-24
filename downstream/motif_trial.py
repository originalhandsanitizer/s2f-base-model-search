"""Trial of the motif test with HOMER's motifs on one saved model (2026-12-24): the mean change of every state's output when
the most likely sequence of each of HOMER's 472 known vertebrate motifs is put into the centre of the 200 fixed background
sequences (both orientations; every prediction is the mean of the sequence and its reverse complement), as tests.motif_test
does. No expected states are used here: the changes (motifs x states) are stored, so that maps and thresholds can be compared
afterwards without running the models again.   output: evaltest/motif_trial/<run>.npz (names, states, change, deviation_r)
usage: python motif_trial.py <run folder with saved/saved.pt>"""
import os, sys, json, tempfile, importlib, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R0 = os.path.dirname(HERE); sys.path.insert(0, HERE)
import tests as TS
HOMER = "/grid/koo/home/yuewu/evo_search/tools/homer/data/knownTFs/vertebrates/known.motifs"


def homer_motifs():
    out, name, rows = [], None, []
    for l in open(HOMER):
        if l.startswith(">"):
            if name: out.append((name, np.array(rows).argmax(1).astype(np.uint8)))
            name, rows = l.rstrip("\n").split("\t")[1], []
        elif l.strip(): rows.append([float(x) for x in l.split()])
    out.append((name, np.array(rows).argmax(1).astype(np.uint8))); return out


def main(run):
    import torch, torch.nn.functional as F
    run = os.path.abspath(run); saved = torch.load(f"{run}/saved/saved.pt", map_location="cpu", weights_only=False); atlas = saved["meta"]["dataset"]
    tmp = tempfile.mkdtemp(prefix="s2f_trial_"); open(f"{tmp}/model.py", "w").write(saved["model_py"]); sys.path.insert(0, tmp); M = importlib.import_module("model")
    dev = torch.device("cuda"); net = M.build_model(); net.load_state_dict(saved["state"], strict=True); net = net.to(dev).eval(); in_len = int(net.backbone.in_len)
    one_hot = lambda X: F.one_hot(torch.from_numpy(np.ascontiguousarray(X)).to(dev).long(), 5)[..., :4].transpose(1, 2).float()
    def predict(X):
        with torch.no_grad():
            o = net(one_hot(X)); return (o[0] if isinstance(o, (tuple, list)) else o).float().cpu().numpy()
    states = [str(s) for s in np.load(f"{R0}/data/{atlas}.npz", allow_pickle=True)["states"]]
    bg, _ = TS.crop(np.load(f"{HERE}/fixed/{atlas}.motif.npz")["background"], in_len); y0 = TS.both(predict, bg); names, D = [], []
    for name, m in homer_motifs():
        s = in_len // 2 - len(m) // 2; d = 0
        for mo in (m, TS.COMP[m[::-1]]):
            X = bg.copy(); X[:, s:s + len(m)] = mo; d = d + (TS.both(predict, X) - y0).mean(0) / 2
        names.append(name); D.append(d)
    e = f"{run}/saved/eval.json"; dr = json.load(open(e)).get("validation_deviation_r") if os.path.isfile(e) else None
    os.makedirs(f"{R0}/evaltest/motif_trial", exist_ok=True)
    np.savez(f"{R0}/evaltest/motif_trial/{os.path.basename(run)}.npz", names=np.array(names), states=np.array(states), change=np.array(D, np.float32), deviation_r=np.float64(dr if dr is not None else np.nan))
    print(os.path.basename(run), atlas, len(names), "motifs", dr, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
