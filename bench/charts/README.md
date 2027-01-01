# Reading means and error bars from charts (prototype)

Some papers print their means and error bars only in a bar or point chart. This folder holds a
prototype that reads those values from the chart, with a stated range for every value, and leaves a
value out when it can't read it reliably. It is a prototype for the meta-analysis feature: nothing in
the app calls it yet.

## How it reads a chart

`read_chart.py` reads one picture. It doesn't use a learned model, except OCR for the axis numbers.

1. It runs OCR on all the text. A column of 3 or more numbers at the same right edge, evenly spaced,
   is a y axis. A picture can hold several charts, and each axis gives one panel.
2. It moves each axis number to its tick mark or grid line, to a fraction of a pixel. Then it fits a
   straight line (or a log line) from row to value. The fit is refused when an axis number doesn't fit
   the others (for example rounded labels such as 0.01, 0.01, 0.02) or when a number repeats.
3. Bars are solid regions that stand on the baseline. Points are small compact marks. Outlined white
   bars are found from their edges. Each bar top or point centre is measured to a fraction of a pixel.
4. Error bars are thin lines that leave the mark at its centre column. The error bar's end is the
   centre line of its cap, or else the end of the line.
5. Series names come from the legend, matched by colour. Group names come from the x-axis labels under
   each mark.
6. Every value gets a range: `RANGE_K` (2) times the error from pixel size, edge disagreement and the
   axis fit. A value is left out, with the reason, when:
   - its range is wider than 2% of the value;
   - the bar seems partly hidden (its colour goes on past the top);
   - something touches the bar top;
   - it touches the legend.

   The reader refuses a whole panel when it holds boxes or floating bars, because box plots are not
   supported yet.

`chart_text.py` reads a whole PDF. It reads every large embedded picture at the picture's own
resolution. A page with drawn charts is rendered at 300 dpi, with those pictures painted white, so a
drawn chart on a page that also holds a photo is read too. It prints one line per
value, which the model can quote:

```
[p3.c0.0 chart] Values below were READ FROM A CHART (picture on page 3), not printed. ...
[p3.c0.0.m1] 2016 | LSS: 319.8 (read to within 1.9); error bar half-length 7.3 (read to within 1.8)
```

How closely a value was read is written in words, not as "±", so the model does not take it for
the paper's SD or SE.
The first line of each chart ends with its figure's caption as the page prints it
("Its figure's caption, printed on the page: Figure 4. Activities of superoxide dismutase (SOD) (a),
..."), found by PDFFigures 2.0's caption rule: the nearest "Figure N" or "Fig. N" line across from the
chart, under it first, with the lines just under it in the same column.

## Measured (30 Dec 2026, cloud, Linux)

**Generated charts with known values.** `synth.py` generates them with matplotlib. The set varies the
chart type (bars or points), the colours (bright, Excel-like, grey or white with an edge), grid
lines, error-bar caps, upper-only error bars and letters over the bars. It also varies the resolution
(100 to 300 dpi), the file type (JPEG quality 60 to 90, or PNG) and the legend. Seed 1 (40 charts)
was used to build the reader. Seed 2 (80 charts) was a first test, and 3 faults were fixed after it.
Seed 3 (100 charts) was the final test: nothing was changed after it.

| Seed 3, 100 charts, 1,145 values | Result |
|---|---|
| Charts refused | 12 |
| Values kept (status ok) | 759 (66%) |
| Value error, median / 95th percentile | 0.14% / 0.70% of the value |
| Truth inside the stated range | 97.1% (99.6% inside twice the range) |
| Kept values wrong by more than 1% and outside twice the range | 3 (0.4%); the worst is 10.4% |
| Error bars read on kept values | 726; median error 1.5%, 96.1% inside the range |
| Error bars wrong by more than 10% and outside twice the range | 4 |

**Real charts with printed numbers.** Two Excel bar charts in an open-access crop paper (PMC7575559,
CC BY, page 7) print each bar's mean above it. All 30 readings fall inside the stated range. The
largest difference is 1.7 on an axis that runs 0 to 1,100. On a weather chart (page 9, first
panel), the bars match their printed one-decimal numbers to within 0.15.

**Real chart that people digitised.** The seed-yield chart in PMC7575559 (page 3) is the chart the
Li et al. 2022 review digitised by hand. The reader keeps all 40 bars. Its readings sit on average
1.1 g/m² below the people's values (at most 2.5, on bars of 250 to 410). The people's values come in
steps of 3 g/m², their pixel size. On the control bar, a check by eye at the pixel level agrees with
the reader (247.5 against 248.3; the people have 248.5). The error-bar half-lengths are 0.6 to 0.9
times the people's SDs divided by the square root of 3, so the people likely turned SE bars into SDs.

**Speed and memory.** About 1 to 2 s per picture on 4 CPU cores, most of it OCR. Peak memory is under
0.5 GB. The reader runs before the 35B loads, like Docling.

## Known limits

- Box plots, floating bars, stacked bars, horizontal bars, line charts without markers, scatter
  plots and log axes with gaps are not read. Box plots are refused. Some of the others may give
  wrong marks, which is why the model has to treat chart values as "read from a chart".
- A legend marker inside the plot can be taken for a data point when the legend frame is not found.
  This happened once in a run of 6 charts (250% error).
- A picture that was scaled up (Excel charts saved at screen resolution) has grid lines off by 1 or
  2 pixels. The reader then widens the range from the axis fit, and doesn't narrow it.
- The prototype doesn't read what the error bar means (SD, SE or CI). The model must take that from
  the caption or the methods, as it does for tables.
- Vector charts are rendered and read as pictures. The PDF drawing itself is exact (the FIGVERIFY
  paper reports about 0.1% on real figures). Reading it directly is a later upgrade, worth doing only
  if drawn charts turn out to be common. In the 6 crop development papers, every chart is a picture.

## Running

**Grouped bars (31 Dec 2026).** In a group of bars (one per variant, groups per year) each bar is
matched to one legend entry. Flat fills match by colour, as in ReVision (Savva et al. 2011) and
ChartOCR (Luo et al. 2021). Hatched bars (white with dots or lines, common in black-and-white
journals) match by template matching (normalised cross-correlation, OpenCV `TM_CCOEFF_NORMED`) of
the legend swatch in the bar and back, plus the direction of the hatch lines. A bar is found from
its frame lines, whatever its fill. A match needs a clear margin over the next legend name. A bar
that no entry matches, or two bars in one group that match one entry, keep their value but get no
series name and are flagged for a person. `grouped.py` makes grouped charts with known values
(colours, greys, white with an edge, hatches only) and scores them. Charts made after the change,
never used to build it (seeds 5 and 6, 36 charts, 377 bars): 198 values kept, 0 with a wrong series,
0 with the truth outside the range and more than 1% off. The reader before the change kept 143,
with 71 under a wrong series name and 12 off by more than 1%.

The axis range now covers the offset between an axis number's box and its tick when no tick marks
are found (measured on generated charts: median 0.04, at most 0.18 of the label height; the old
1.5-pixel allowance was too small). Such values get a wider range and more are left out.

The reader needs numpy, opencv-python-headless, pillow, pypdfium2 and rapidocr 3.10 with
onnxruntime. These are the same packages, at the same versions, as the table-readers runtime
(crates/larch-setup/release/tables). The PP-OCR models ship inside the rapidocr wheel.

```
python -I synth.py /tmp/charts 40 3          # 40 charts, seed 3 (picture + .json truth + .pdf)
python -I score.py /tmp/charts               # read them all and score against the truth
python -I grouped.py /tmp/grp 5 20 [--hatch]  # 20 grouped bar charts, seed 5
python -I grouped.py /tmp/grp --score        # read and score them
python -I read_chart.py picture.png          # one picture -> JSON
python -I chart_text.py paper.pdf            # whole paper -> lines for the prompt
```

Licenses: everything here is new code. The packages are numpy (BSD), OpenCV (Apache 2.0),
pypdfium2/PDFium (Apache 2.0 / BSD), RapidOCR (Apache 2.0), PP-OCR models (Apache 2.0) and
matplotlib (PSF-style, used only to make test charts).

## The chart folder for the app (`build-charts.sh`)

`bash build-charts.sh <out>` builds `<out>/charts` on an Apple-silicon Mac: python-build-standalone
3.12.13+20260718 (the table readers' build), the reader's 21 wheels pinned by hash, RapidOCR's three
models fetched once into it, `chart_text.py` and `read_chart.py`, then a smoke test with
`PATH=/usr/bin:/bin` on a chart it carries. The script holds those files inline (base64, SHA-256
checked); run from a checkout, it takes `chart_text.py` and `read_chart.py` from beside itself instead. Copy the folder to
`~/Library/Application Support/larch/charts`: `/meta-analysis` then reads charts with no settings
(`meta_analysis::charts`), and each run's `runs.jsonl` names the reader under `charts`.

## Uncertain values (`LARCH_CHARTS_UNCERTAIN=1`, off by default)

With this switch `chart_text.py` also gives a left-out value when every reason it was left out is "value range too
wide", "axis placed from label centres" or "bar top uneven". Its mean is mark `m3u` and its error bar a separate mark
`m3e`, both marked UNCERTAIN; Larch flags each value quoted from one (`from_chart_uncertain`) for a person to check by
eye. Other left-out values (a bar that seems hidden, no error bar seen, touching the legend) stay left out.

| Generated set | rule-pass means within 2% | error bars within 20% |
|---|---|---|
| seeds 77 + 91 (rule chosen here) | 57 of 58 (one 93% off) | 53 of 58 |
| seed 123 (fresh, rule unchanged) | 67 of 67 (worst 2.0%) | 64 of 67 (worst 31%) |

Left-out values failing the rule: 50 of 104 within 2% (seeds 77 + 91). Real practice charts with known values (drawn
charts measured from the PDF's own paths, numbers printed over bars, review values): 17 of 17 left-out values within 2%.
