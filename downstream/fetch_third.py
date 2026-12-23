"""Third batch of variant sets into downstream/raw/<set>/, all public, no login: skeletal muscle caQTL (Varshney 2026),
brain caQTL of the Aerts lab (2026 preprint), UDACHA allele-specific accessibility, and the UCSC chain T2T -> hg38.
usage: python -I fetch_third.py     Archives are kept packed (not extracted). Appends to raw/MANIFEST.tsv."""
import hashlib, json, os, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, "raw"); UA = {"User-Agent": "python-urllib"}


def get(url): return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600)


def save(setname, fname, url, source):
    d = os.path.join(RAW, setname); os.makedirs(d, exist_ok=True); out = os.path.join(d, os.path.basename(fname)); h = hashlib.md5(); n = 0
    with get(url) as r, open(out + ".part", "wb") as f:
        while True:
            b = r.read(1 << 22)
            if not b: break
            f.write(b); h.update(b); n += len(b)
    os.replace(out + ".part", out); print(f"  {setname}/{os.path.basename(fname)}  {n / 1e6:.2f} MB", flush=True)
    with open(os.path.join(RAW, "MANIFEST.tsv"), "a") as f: f.write(f"{setname}\t{os.path.basename(fname)}\t{n}\t{h.hexdigest()}\t{source}\n")


def zenodo(rec, setname, want):
    r = json.load(get(f"https://zenodo.org/api/records/{rec}")); m = r.get("metadata", {})
    print(f"Zenodo {rec}: {m.get('title')} | licence {(m.get('license') or {}).get('id')} | {m.get('publication_date')}", flush=True)
    for f in r["files"]:
        take = want(f["key"], f["size"]); print("   ", "take" if take else "skip", f["key"], round(f["size"] / 1e6, 2), "MB", flush=True)
    for f in r["files"]:
        if want(f["key"], f["size"]):
            try: save(setname, f["key"], f["links"]["self"], f"Zenodo record {rec}")
            except Exception as e: print("   FAILED", f["key"], type(e).__name__, str(e)[:150], flush=True)


for job in (lambda: zenodo(24847835, "muscle_caqtl_varshney2026", lambda k, s: k in ("caqtl_permute.tar.gz", "caqtl_credible_sets.tar.gz", "README.txt", "README_mash_12_2026.md")),
            lambda: zenodo(24400300, "brain_caqtl_aerts2026", lambda k, s: s < 100e6 and ("caqtl" in k.lower() or "readme" in k.lower() or "asca" in k.lower())),
            lambda: save("ucsc_chain", "hs1ToHg38.over.chain.gz", "https://hgdownload.soe.ucsc.edu/goldenPath/hs1/liftOver/hs1ToHg38.over.chain.gz", "UCSC goldenPath hs1 liftOver"),
            lambda: zenodo(23475779, "udacha_allele_specific", lambda k, s: True)):
    try: job()
    except Exception as e: print("FAILED", type(e).__name__, str(e)[:200], flush=True)
print("done")
