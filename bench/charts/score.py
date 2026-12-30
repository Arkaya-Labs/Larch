"""Score read_chart on synthetic charts. Usage: python score.py <dir> [--vector]"""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import read_chart

def main(d, vector=False):
    rows = []
    charts = {"n": 0, "refused": 0}
    falsepos = 0
    for jf in sorted(glob.glob(os.path.join(d, "*.json"))):
        if jf.endswith(".ocr.json") or jf.endswith(".read.json"):
            continue
        meta = json.load(open(jf))
        img = os.path.join(d, meta["image"])
        charts["n"] += 1
        if vector:
            import read_vector
            out = read_vector.read(jf.replace(".json", ".pdf"))
        else:
            oc = jf.replace(".json", ".ocr.json")
            if os.path.exists(oc):
                texts = json.load(open(oc))
            else:
                import cv2
                texts = read_chart.ocr(cv2.imread(img)[:, :, ::-1].copy())
                json.dump(texts, open(oc, "w"))
            out = read_chart.read(img, texts)
        json.dump(out, open(jf.replace(".json", ".read.json" if not vector else ".vread.json"), "w"), default=float, indent=1)
        span = meta["ylim"][1] - meta["ylim"][0]
        if out.get("refused"):
            charts["refused"] += 1
            for t in meta["marks"]:
                rows.append(dict(chart=meta["image"], kind=meta["kind"], found=False, refused=True))
            continue
        ms = out["marks"]
        used = set()
        pxs = sorted(t["px"] for t in meta["marks"])
        tol = 0.45 * (min(np.diff(pxs)) if len(pxs) > 1 else 20)
        for t in meta["marks"]:
            cand = [(abs(m["px"] - t["px"]), i) for i, m in enumerate(ms) if i not in used and abs(m["px"] - t["px"]) < tol]
            if not cand:
                rows.append(dict(chart=meta["image"], kind=meta["kind"], found=False, refused=False))
                continue
            _, i = min(cand)
            used.add(i)
            m = ms[i]
            e = m["value"] - t["value"]
            row = dict(chart=meta["image"], kind=meta["kind"], found=True, refused=False, status=m["status"],
                       rel=e / t["value"], span=e / span, unc=m["value_unc"], z=abs(e) / max(m["value_unc"], 1e-12),
                       style=meta["palette"], caps=meta["caps"], dpi=meta["dpi"])
            if m.get("err_up") is not None:
                te = t["err_up"]
                row["err_rel"] = (m["err_up"] - te) / te if te > 0 else None
                row["err_z"] = abs(m["err_up"] - te) / max(m.get("err_unc", 1e-12), 1e-12)
            else:
                row["err_rel"] = None
            rows.append(row)
        falsepos += len(ms) - len(used)
    f = [r for r in rows if r["found"]]
    ok = [r for r in f if r["status"] == "ok"]
    n = len(rows)
    print(f"charts {charts['n']}, refused {charts['refused']}; marks {n}, found {len(f)} ({len(f)/n:.1%}), ok {len(ok)} ({len(ok)/n:.1%}), extra marks {falsepos}")
    if ok:
        rel = np.abs([r["rel"] for r in ok]); sp = np.abs([r["span"] for r in ok]); z = np.array([r["z"] for r in ok])
        print(f"value |err|/value: median {np.median(rel):.3%}  p95 {np.percentile(rel,95):.3%}  max {rel.max():.3%}")
        print(f"value |err|/axis span: median {np.median(sp):.3%}  p95 {np.percentile(sp,95):.3%}")
        print(f"truth inside stated range: {np.mean(z<=1):.1%}; inside 2x: {np.mean(z<=2):.1%}")
        bad = [r for r in ok if r["z"] > 2 and abs(r["rel"]) > 0.01]
        print(f"ok but wrong (>2x range and >1%): {len(bad)}")
        for r in bad[:15]:
            print("   ", r["chart"], r["kind"], f"rel {r['rel']:.2%} z {r['z']:.1f}")
        er = [r for r in ok if r.get("err_rel") is not None]
        if er:
            a = np.abs([r["err_rel"] for r in er]); ez = np.array([r["err_z"] for r in er])
            print(f"error bars measured on {len(er)}/{len(ok)}: |err|/true median {np.median(a):.2%} p95 {np.percentile(a,95):.2%}; inside range {np.mean(ez<=1):.1%}, 2x {np.mean(ez<=2):.1%}")
            badE = [r for r in er if r["err_z"] > 2 and abs(r["err_rel"]) > 0.1]
            print(f"error bars off >2x range and >10%: {len(badE)}")
            for r in badE[:10]:
                print("   ", r["chart"], f"err_rel {r['err_rel']:.1%} z {r['err_z']:.1f}")
    nf = [r for r in rows if not r["found"]]
    by = {}
    for r in nf:
        by[r["chart"]] = by.get(r["chart"], 0) + 1
    print("missed by chart:", dict(list(sorted(by.items(), key=lambda x: -x[1]))[:15]))

if __name__ == "__main__":
    main(sys.argv[1], "--vector" in sys.argv)
