# Development set tools for the meta-analysis checks

These scripts build the manifest that `crates/larch-agent/examples/meta_extract.rs` scores. The
set picks per-model settings for the checks (on or off, thinking, text source). It is not a
final test of the product.

Papers and gold values are other people's work. They stay on the machine that fetched them.
Do not commit them.

1. `fetch_pmc.py` gets open-access papers (PDF, JATS XML, metadata) from the PMC Open Access
   copy on AWS S3, which needs no key.
2. `jats_text.py` turns a paper's JATS XML into clean text. That text stands in for a perfect
   PDF reader, so a run can tell errors of the PDF reading from errors of the model.
3. `make_manifest.py` writes one JSON line per paper: the PDF, the clean text, the question
   and the gold rows.

Sources:

- Medicine: Yun et al. 2024 (github.com/hyesunyun/llm-meta-analysis,
  `evaluation/data/annotated_rct_dataset.json`), continuous outcomes marked complete.
- Crop: Li et al. 2022, "A Meta-Analysis of Biostimulant Yield Effectiveness in Field Trials"
  (Front. Plant Sci., PMC9047501, CC BY), Data_Sheet_2. Six of its studies are open access:
  PMC5078835, PMC6160664, PMC7571039, PMC7575559, PMC8124151 and PMC8189154. Their pairs go in
  `<devset>/crop/gold-li2022.csv`. Li et al. may have converted units and spreads, so the
  runner compares only the log response ratio and the replicates for crop rows.

```sh
python3 -I fetch_pmc.py devset/yun --yun yun-src/evaluation/data/annotated_rct_dataset.json
python3 -I fetch_pmc.py devset/crop PMC5078835 PMC6160664 PMC7571039 PMC7575559 PMC8124151 PMC8189154
python3 -I make_manifest.py devset yun-src/evaluation/data/annotated_rct_dataset.json manifest.jsonl
```
