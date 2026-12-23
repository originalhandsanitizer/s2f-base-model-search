"""Second batch of variant sets into downstream/raw/<set>/: the rest of the ChromBPNet benchmark folder on Synapse and
the PBMC caQTL of Mu 2025 on Zenodo (small tables only). usage: python -I fetch_more.py
The Synapse token is read from ~/.synapseConfig, sent only to Synapse, never printed. Appends to raw/MANIFEST.tsv."""
import configparser, hashlib, json, os, urllib.request, urllib.error
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "raw"); UA = {"User-Agent": "python-urllib"}; man = []


def get(url, headers=None, data=None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(headers or {})}, data=data), timeout=300)


def save(setname, fname, url, source):
    d = os.path.join(RAW, setname); os.makedirs(d, exist_ok=True); out = os.path.join(d, os.path.basename(fname)); h = hashlib.md5(); n = 0
    with get(url) as r, open(out + ".part", "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b: break
            f.write(b); h.update(b); n += len(b)
    os.replace(out + ".part", out); man.append((setname, os.path.basename(fname), n, h.hexdigest(), source)); print(f"  {setname}/{os.path.basename(fname)}  {n / 1e6:.2f} MB", flush=True)


SYN = "https://repo-prod.prod.sagebase.org"
IDS = {"eu_lcl_caqtl": ["syn64126772", "syn64126780"], "yoruba_lcl_dsqtl": ["syn64126774", "syn64126779"],
       "pu1_lcl_bqtl": ["syn64126771", "syn64126782"], "blood_traits_gwas": ["syn64126770", "syn64126783"],
       "african_lcl_asb": ["syn64126769", "syn64126777"]}
try:
    cfg = configparser.ConfigParser(); cfg.read(os.path.expanduser("~/.synapseConfig")); tok = None
    for s in cfg.sections():
        if cfg[s].get("authtoken"): tok = cfg[s]["authtoken"].strip()
    AUTH = {"Authorization": "Bearer " + tok, "Content-Type": "application/json", "Accept": "application/json"}
    for st, ids in IDS.items():
        for sid in ids:
            ent = json.load(get(f"{SYN}/repo/v1/entity/{sid}", AUTH)); fh = ent["dataFileHandleId"]
            url = get(f"{SYN}/file/v1/file/{fh}?fileAssociateType=FileEntity&fileAssociateId={sid}&redirect=false", AUTH).read().decode().strip()
            save(st, ent["name"], url, f"Synapse {sid} (folder syn64126763)")
except urllib.error.HTTPError as e:
    print("Synapse failed:", e.code, e.reason)
except Exception as e:
    print("Synapse failed:", type(e).__name__, str(e)[:200])
try:
    rec = json.load(get("https://zenodo.org/api/records/14652965")); m = rec.get("metadata", {})
    print("Zenodo 14652965:", m.get("title"), "| licence", m.get("license"), "| access", m.get("access_right"))
    for f in rec["files"]:
        print("   ", f["key"], round(f["size"] / 1e6, 2), "MB")
        if f["size"] < 60e6: save("pbmc_caqtl_mu2025", f["key"], f["links"]["self"], "Zenodo record 14652965")
except Exception as e:
    print("Zenodo failed:", type(e).__name__, str(e)[:200])
with open(os.path.join(RAW, "MANIFEST.tsv"), "a") as f:
    for m in man: f.write("\t".join(str(x) for x in m) + "\n")
print(len(man), "files")
