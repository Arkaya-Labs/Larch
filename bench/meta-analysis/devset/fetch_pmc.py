"""Fetch open-access papers (PDF, JATS XML, metadata) from the PMC Open Access copy on AWS S3
(https://pmc-oa-opendata.s3.amazonaws.com/, no key). Usage:
    python3 -I fetch_pmc.py <out_dir> <pmcid> [<pmcid> ...]   (ids with or without "PMC")
    python3 -I fetch_pmc.py <out_dir> --yun <annotated_rct_dataset.json>
Writes <out_dir>/PMC<id>/{meta.json,paper.pdf,paper.xml} and prints one line per paper. Papers
stay local: never commit them."""
import json, os, sys, time, urllib.request, urllib.error

BASE = "https://pmc-oa-opendata.s3.amazonaws.com/"

def get(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 * (i + 1))
        except Exception:
            time.sleep(2 * (i + 1))
    return None

def fetch(out, pmcid):
    pmcid = pmcid if str(pmcid).startswith("PMC") else f"PMC{pmcid}"
    meta = None
    for v in range(1, 6):
        raw = get(f"{BASE}metadata/{pmcid}.{v}.json")
        if raw is None:
            break
        meta, ver = json.loads(raw), v
    if meta is None:
        return f"{pmcid}\tmissing"
    d = os.path.join(out, pmcid)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "meta.json"), "w").write(json.dumps(meta, indent=1))
    got = []
    for kind, name in (("pdf", "paper.pdf"), ("xml", "paper.xml")):
        p = os.path.join(d, name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            got.append(kind)
            continue
        body = get(f"{BASE}{pmcid}.{ver}/{pmcid}.{ver}.{kind}")
        if body:
            open(p, "wb").write(body)
            got.append(kind)
    return f"{pmcid}\tv{ver}\t{meta.get('license_code')}\t{'+'.join(got) or 'none'}\t{meta.get('title','')[:70]}"

if __name__ == "__main__":
    out, rest = sys.argv[1], sys.argv[2:]
    if rest and rest[0] == "--yun":
        ids = sorted({x["pmcid"] for x in json.load(open(rest[1]))})
    else:
        ids = rest
    for i in ids:
        print(fetch(out, i), flush=True)
