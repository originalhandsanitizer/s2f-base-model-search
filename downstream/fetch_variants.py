"""Download the five variant sets of base_model_plan.md section 4.2 into downstream/raw/<set>/ (one new folder each).
usage: python -I fetch_variants.py
Synapse files are fetched through the REST interface with the token in ~/.synapseConfig; the token is read here, sent
only to the Synapse servers, and never printed or written. The other sets are public and fetched without any login.
Nothing downloaded is executed. Writes raw/MANIFEST.tsv (set, file, bytes, md5, source)."""
import configparser, hashlib, json, os, sys, urllib.request, urllib.error

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "raw")
UA = {"User-Agent": "python-urllib"}
man = []


def get(url, headers=None, data=None):
    req = urllib.request.Request(url, headers={**UA, **(headers or {})}, data=data)
    return urllib.request.urlopen(req, timeout=300)


def save(setname, fname, url, source, headers=None):
    d = os.path.join(RAW, setname); os.makedirs(d, exist_ok=True); out = os.path.join(d, os.path.basename(fname))
    h = hashlib.md5(); n = 0
    with get(url, headers) as r, open(out + ".part", "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b); h.update(b); n += len(b)
    os.replace(out + ".part", out); man.append((setname, os.path.basename(fname), n, h.hexdigest(), source))
    print(f"  {setname}/{os.path.basename(fname)}  {n / 1e6:.2f} MB", flush=True)


# ---- Synapse: the ChromBPNet benchmark folder syn64126763
SYN = "https://repo-prod.prod.sagebase.org"
WANT = {"african_lcl_caqtl": ["caqtls.african.lcls.benchmarking"], "microglia_caqtl": ["caqtls.microglia.benchmarking"],
        "smc_caqtl": ["caqtls.smc.benchmarking"]}
try:
    cfg = configparser.ConfigParser(); cfg.read(os.path.expanduser("~/.synapseConfig"))
    tok = None
    for s in cfg.sections():
        if cfg[s].get("authtoken"): tok = cfg[s]["authtoken"].strip()
    assert tok, "no authtoken in ~/.synapseConfig"
    AUTH = {"Authorization": "Bearer " + tok, "Content-Type": "application/json", "Accept": "application/json"}

    def children(parent):
        out, nxt = [], None
        while True:
            body = {"parentId": parent, "includeTypes": ["file", "folder"]}
            if nxt: body["nextPageToken"] = nxt
            r = json.load(get(SYN + "/repo/v1/entity/children", AUTH, json.dumps(body).encode()))
            out += r.get("page", []); nxt = r.get("nextPageToken")
            if not nxt: return out

    listing = []
    def walk(parent, path, depth=0):
        for c in children(parent):
            isdir = c["type"].endswith("Folder"); listing.append((path + c["name"] + ("/" if isdir else ""), c["id"]))
            if isdir and depth < 2: walk(c["id"], path + c["name"] + "/", depth + 1)
    walk("syn64126763", "")
    print("Synapse folder syn64126763 holds:"); [print("   ", n, i) for n, i in listing]
    for name, sid in listing:
        if name.endswith("/"): continue
        base = os.path.basename(name); sets = [k for k, pats in WANT.items() if any(base.startswith(p) and ".asb." not in base for p in pats)]
        if "readme" in base.lower() and not sets: sets = ["synapse_readme"]
        for st in sets:
            ent = json.load(get(f"{SYN}/repo/v1/entity/{sid}", AUTH)); fh = ent["dataFileHandleId"]
            url = get(f"{SYN}/file/v1/file/{fh}?fileAssociateType=FileEntity&fileAssociateId={sid}&redirect=false", AUTH).read().decode().strip()
            save(st, name.replace("/", "__"), url, f"Synapse {sid} (folder syn64126763)")
except urllib.error.HTTPError as e:
    print("Synapse failed:", e.code, e.reason, e.read()[:300].decode("utf8", "replace"))
except Exception as e:
    print("Synapse failed:", type(e).__name__, str(e)[:300])

# ---- Hugging Face: Zeng 2024 brain caQTL as packaged with Bolero (public)
try:
    tree = json.load(get("https://huggingface.co/api/datasets/arcinstitute/bolero-data/tree/main/qtl/zeng2024?recursive=true"))
    for t in tree:
        if t.get("type") == "file":
            save("zeng2024_brain_caqtl", t["path"].replace("qtl/zeng2024/", "").replace("/", "__"),
                 "https://huggingface.co/datasets/arcinstitute/bolero-data/resolve/main/" + t["path"], "Hugging Face arcinstitute/bolero-data " + t["path"])
except Exception as e:
    print("Hugging Face failed:", type(e).__name__, str(e)[:300])

# ---- Zenodo: Currin 2025 liver caQTL (public); the small tables only
try:
    rec = json.load(get("https://zenodo.org/api/records/15025748"))
    for f in rec["files"]:
        if f["size"] < 20e6:
            save("liver_caqtl", f["key"], f["links"]["self"], "Zenodo record 15025748")
except Exception as e:
    print("Zenodo failed:", type(e).__name__, str(e)[:300])

with open(os.path.join(RAW, "MANIFEST.tsv"), "w") as f:
    f.write("set\tfile\tbytes\tmd5\tsource\n")
    for m in man: f.write("\t".join(str(x) for x in m) + "\n")
print(len(man), "files")
