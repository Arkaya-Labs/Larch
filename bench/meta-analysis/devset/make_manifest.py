"""Build the development-set manifest that Larch's meta_extract example reads.

One JSON line per paper: {"pdf", "question", "gold": [...]}. Data stays local (other people's
papers and values; never commit it).

usage: python3 -I make_manifest.py <devset dir> <yun annotated_rct_dataset.json> <out.jsonl>

Medicine part (Yun et al. 2024): continuous outcomes marked complete; the question lists the
comparisons the annotators extracted, as a review protocol would. Gold SDs are the annotators'
(some back-calculated from SE or CI), so code's SD is compared with them.
Crop part (Li et al. 2022 biostimulant meta-analysis): fresh yield pairs from its data sheet, kept
as <devset>/crop/gold-li2022.csv (columns pmcid, crop, product, method, dose, replicates, location,
control_mean, control_sd, treatment_mean, treatment_sd); units may be converted in the gold, so only
ln(treatment/control) and the replicates are compared.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

JATS = Path(__file__).with_name("jats_text.py")


def clean(pdf):
    """The publisher's clean text beside pdf (paper.txt from paper.xml), made once."""
    xml, txt = pdf.with_name("paper.xml"), pdf.with_name("clean.txt")
    if xml.exists() and not txt.exists():
        subprocess.run([sys.executable, "-I", str(JATS), str(xml), str(txt)], check=True)
    return str(txt) if txt.exists() else None


def num(v):
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def yun(devset, data):
    by = {}
    for r in data:
        if r["outcome_type"] != "continuous" or r["is_data_complete"] != "TRUE":
            continue
        by.setdefault(f"PMC{r['pmcid']}", []).append(r)
    for pmc, rows in sorted(by.items()):
        pdf = devset / "yun" / pmc / "paper.pdf"
        if not pdf.exists():
            continue
        asks, gold = [], []
        for r in rows:
            ask = f"{r['intervention']} vs {r['comparator']}: {r['outcome']}"
            if ask not in asks:
                asks.append(ask)
            gold.append({
                "treatment": r["intervention"], "control": r["comparator"],
                "outcome": r["outcome"], "compare": "values",
                "t_mean": num(r["intervention_mean"]), "t_sd": num(r["intervention_standard_deviation"]),
                "t_n": num(r["intervention_group_size"]), "c_mean": num(r["comparator_mean"]),
                "c_sd": num(r["comparator_standard_deviation"]), "c_n": num(r["comparator_group_size"]),
            })
        question = ("Extract the results of each arm for these comparisons (treatment vs control: "
                    "outcome), at the final time point unless the comparison names another:\n"
                    + "\n".join(f"{i + 1}. {a}" for i, a in enumerate(asks)))
        yield {"part": "medicine", "paper": pmc, "pdf": str(pdf), "clean": clean(pdf),
               "question": question, "gold": gold}


def crop(devset):
    gold = []
    with open(devset / "crop" / "gold-li2022.csv", newline="") as f:
        for g in csv.DictReader(f):
            for k in ("control_mean", "control_sd", "treatment_mean", "treatment_sd"):
                g[k] = num(g[k])
            g["replicates"] = int(g["replicates"])
            g["location"] = g["location"] or None
            gold.append(g)
    by = {}
    for g in gold:
        by.setdefault(g["pmcid"], []).append(g)
    for pmc, rows in sorted(by.items()):
        pdf = devset / "crop" / pmc / "paper.pdf"
        if not pdf.exists():
            continue
        name = lambda g: g["product"] if g["product"] not in (None, "None", "") else "biostimulant"
        products = sorted({f"{name(g)} ({g['method'].lower()})" for g in rows})
        # "Fresh yield" is the meta-analysis's word; a paper says "yield", "grain yield" or
        # "marketable yield", and a literal reading of "fresh yield" finds none.
        question = (f"Biostimulant treatments ({', '.join(products)}) vs the control without "
                    "biostimulant (untreated, or given water only): "
                    f"yield of {rows[0]['crop']}, the harvested yield the paper reports (such as "
                    "grain, fruit, bulb, root or cane yield, in the paper's own unit). Give one row "
                    "for each product, dose, site and year the paper reports.")
        yield {"part": "crop", "paper": pmc, "pdf": str(pdf), "clean": clean(pdf),
               "question": question, "gold": [{
            "treatment": f"{name(g)} {g['dose']}", "control": "untreated control",
            "outcome": "fresh yield", "site": g.get("location"), "compare": "lnrr",
            "t_mean": g["treatment_mean"], "t_sd": g["treatment_sd"], "t_n": g["replicates"],
            "c_mean": g["control_mean"], "c_sd": g["control_sd"], "c_n": g["replicates"],
        } for g in rows]}


def main():
    devset, yun_json, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]), Path(sys.argv[3])
    lines = list(crop(devset)) + list(yun(devset, json.load(open(yun_json))))
    with open(out, "w") as f:
        for line in lines:
            f.write(json.dumps(line) + "\n")
    parts = {}
    for line in lines:
        p = parts.setdefault(line["part"], [0, 0])
        p[0] += 1
        p[1] += len(line["gold"])
    for part, (papers, rows) in parts.items():
        print(f"{part}: {papers} papers, {rows} gold rows")


if __name__ == "__main__":
    main()
