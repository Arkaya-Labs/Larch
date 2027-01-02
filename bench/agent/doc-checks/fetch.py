#!/usr/bin/env python3
"""Documents and contract rows for `larch-agent doc-checks` (tier 0 of the accuracy bench).

  fetch.py fetch [--cache DIR]      downloads the documents into DIR (default data/cache, git-ignored)
  fetch.py cuad-rows [--cache DIR]  prints the CUAD rows of questions.jsonl, made from the cached test.json

CUAD v1 (The Atticus Project, CC BY 4.0) is fetched from its GitHub repository at a pinned commit; its
contracts are written as plain text, one file each. IRS Publication 590-A is a US government work.
Nothing fetched is committed.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CUAD_URL = "https://raw.githubusercontent.com/TheAtticusProject/cuad/67faa0e6023b04fcaae6cc09497ab00e5d63a2a2/data.zip"
CUAD_SHA256 = "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"

# Contracts of CUAD's test split, by the start of their title: long ones with many clause spans.
CONTRACTS = {
    "cuad-soupman": "SoupmanInc_20150814_8-K_EX-10.1_9230148_EX-10.1_Franchise Agreement",
    "cuad-dova": "DovaPharmaceuticalsInc_20181108_10-Q_EX-10.2_11414857_EX-10.2_Promotion Agreement",
    "cuad-harpoon": "HarpoonTherapeuticsInc_20200312_10-K_EX-10.18_12051356_EX-10.18_Development Agreement",
    "cuad-cobrand": "PaperexchangeComInc_20000322_S-1A_EX-10.4_5202103_EX-10.4_Co-Branding Agreement",
}

# A clause type of CUAD and the question a person asks about it.
QUESTIONS = {
    "Governing Law": "Which state's law governs this agreement?",
    "Non-Compete": "Is there a non-compete, and what does it stop a party from doing?",
    "Exclusivity": "Does this agreement give anyone exclusive rights?",
    "Termination For Convenience": "Can a party end this agreement without cause?",
    "Cap On Liability": "Is there a limit on how much a party can owe for damages?",
    "Expiration Date": "When does this agreement end?",
    "Renewal Term": "Does the agreement renew, and for how long?",
    "Notice Period To Terminate Renewal": "How much notice is needed to stop it from renewing?",
    "Anti-Assignment": "Can a party hand this agreement over to another company?",
    "Insurance": "What insurance does a party have to carry?",
    "Audit Rights": "Can a party check the other party's books and records?",
    "License Grant": "What license does this agreement grant?",
    "Minimum Commitment": "Is there a minimum amount a party must buy or sell?",
    "Change Of Control": "What happens if a party is bought by another company?",
    "Ip Ownership Assignment": "Who owns the intellectual property made under this agreement?",
    "Warranty Duration": "How long does the warranty last?",
    "Post-Termination Services": "What must a party still do after the agreement ends?",
    "Revenue/Profit Sharing": "How are revenue or profits shared?",
    "Liquidated Damages": "Are there fixed damages for a breach?",
    "Non-Disparagement": "Are the parties barred from saying bad things about each other?",
}

# Gold spans shorter than this match too many places to say which part holds the answer.
MIN_GOLD = 40


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "larch-bench"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def cuad_test(cache):
    """CUAD's test split, from the cache or fetched once."""
    path = os.path.join(cache, "cuad-test.json")
    if not os.path.exists(path):
        data = get(CUAD_URL)
        if hashlib.sha256(data).hexdigest() != CUAD_SHA256:
            raise SystemExit("CUAD data.zip: sha256 differs from the pinned one")
        with zipfile.ZipFile(io.BytesIO(data)) as z, open(path, "wb") as f:
            f.write(z.read("test.json"))
    with open(path, encoding="utf-8") as f:
        return json.load(f)["data"]


def contracts(cache):
    """Each chosen contract: its id, text and CUAD questions."""
    out = {}
    for doc in cuad_test(cache):
        for cid, title in CONTRACTS.items():
            if doc["title"].startswith(title):
                p = doc["paragraphs"][0]
                out[cid] = (p["context"], p["qas"])
    missing = set(CONTRACTS) - set(out)
    if missing:
        raise SystemExit(f"not in CUAD's test split: {sorted(missing)}")
    return out


def fetch(cache):
    os.makedirs(cache, exist_ok=True)
    with open(os.path.join(HERE, "docs.json"), encoding="utf-8") as f:
        docs = json.load(f)["docs"]
    texts = contracts(cache)
    problems = []
    for d in docs:
        out = os.path.join(cache, d["file"])
        if d["id"] in texts:
            with open(out, "w", encoding="utf-8") as f:
                f.write(texts[d["id"]][0])
            continue
        if os.path.exists(out):
            continue
        try:
            data = get(d["url"])
        except Exception as e:  # a blocked host: the Mac fetches it
            problems.append(f"{d['id']}: {d['url']}: {e}")
            continue
        if hashlib.sha256(data).hexdigest() != d["sha256"]:
            problems.append(f"{d['id']}: sha256 differs: the publisher changed the file; check its gold rows")
        with open(out, "wb") as f:
            f.write(data)
    for p in problems:
        print(p, file=sys.stderr)
    return 1 if problems else 0


def norm(s):
    return " ".join(s.split())


def cuad_rows(cache):
    """One row per chosen contract and clause type with a gold span of `MIN_GOLD` or more characters
    found once in its contract, in docfollow's schema; any one span read is enough (`need`)."""
    for cid, (text, qas) in sorted(contracts(cache).items()):
        flat = norm(text)
        for qa in qas:
            kind = qa["id"].split("__")[-1]
            if kind not in QUESTIONS:
                continue
            gold = []
            for a in qa["answers"]:
                t = norm(a["text"])
                if len(t) >= MIN_GOLD and flat.count(t) == 1 and t not in [g["text"] for g in gold]:
                    gold.append({"doc": cid, "text": t})
            if gold:
                slug = kind.lower().replace(" ", "-").replace("/", "-")
                row = {"id": f"{cid}-{slug}", "docs": [cid], "kind": "contract-clause",
                       "question": QUESTIONS[kind], "gold": gold, "need": "any",
                       "source": f"CUAD v1 test, {kind}"}
                print(json.dumps(row, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fetch", "cuad-rows"])
    ap.add_argument("--cache", default=os.path.join(HERE, "data", "cache"))
    a = ap.parse_args()
    if a.cmd == "fetch":
        sys.exit(fetch(a.cache))
    cuad_rows(a.cache)


if __name__ == "__main__":
    main()
