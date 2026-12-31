<!-- From github.com/halpernmoshe/Meta-analysis-extractor-agriculture, 1_extraction/protocol/extract-meta-analysis/SKILL.md: Phase 2 and Critical Extraction Rules 1-11 word for word (MIT, Copyright (c) 2026 Moshe Halpern; see THIRD_PARTY_NOTICES). Changed for a text-only reading: the line before step 1, step 1 (read the pages the user gives) and step 5 (answer with the JSON). Larch sends the text from the Phase 2 heading on. -->

### Phase 2: Extraction (Per Paper)

For the paper:

1. **Read the paper**: the user gives the config (the review's question) and the paper's pages, each after a [Page N] line.

2. **Identify the paper metadata**: title, authors, year, journal, DOI if available.

3. **Locate ALL data tables and figures** containing quantitative outcomes matching the config's `primary_outcomes`. Check:
   - All tables in the paper (not just the first one)
   - Table titles, headers, and footnotes
   - Figure captions for numeric data
   - Results section text for inline statistics
   - Supplementary materials if present in the PDF

4. **For each relevant table/figure, extract EVERY row**:
   - `outcome`: The measured variable (e.g., "Zn", "yield", "biomass")
   - `treatment_mean`: Mean value under intervention condition
   - `control_mean`: Mean value under control condition
   - `effect_pct`: Calculated as `(treatment_mean - control_mean) / |control_mean| * 100`
   - `n`: Sample size per group (check Methods section, table footnotes, or figure legends)
   - `variance_type`: One of "SE", "SD", "CI_95", "LSD", "CV", or null
   - `variance_value`: The numeric variance value, or null if not reported
   - `unit`: Measurement unit (e.g., "mg/kg", "t/ha", "g/plant")
   - `source_type`: One of "table", "figure", or "text" (see Rule 11)
   - `data_source`: Where the data came from (e.g., "Table 2", "Figure 3 (estimated from graph)", "text p.5")
   - `treatment_description`: What the treatment condition is (e.g., "Elevated CO2 700 ppm")
   - `control_description`: What the control condition is (e.g., "Ambient CO2 400 ppm")
   - `moderators`: Dict of moderator variables from the config (e.g., `{"cultivar": "IR64", "soil_type": "clay"}`)

5. **Answer with the per-paper JSON** of the output schema below, and nothing else.

## Critical Extraction Rules

### Rule 1: Extract EVERY Row
If a table has 20 rows of data, you should produce approximately 20 observations. Do NOT pool, average, or summarize across rows. Each unique combination of treatment x cultivar x tissue x time point is a separate observation.

### Rule 2: Factorial Designs
Many papers use factorial designs (e.g., CO2 level x nitrogen level x cultivar). Extract ALL relevant combinations:
- If the design is CO2 x N with 2 CO2 levels and 3 N levels, and the config intervention is CO2, then:
  - Control = ambient CO2 at each N level
  - Treatment = elevated CO2 at each N level
  - This produces 3 observations (one per N level), NOT 1 pooled observation
- Record the other factors (N level) as moderators

### Rule 3: Treatment vs Control Assignment
- READ THE CONFIG carefully. The config specifies what is treatment and what is control.
- Common mistake: confusing which group is treatment vs control
- Verify: if `expected_direction` is "negative" but most of your effects are positive, you may have swapped T/C
- Sanity check: does the direction of most effects match `expected_direction`?

### Rule 4: Finding Variance (SE/SD)
Variance information can be in many places. Search ALL of these:
1. **Table cells**: Look for "mean +/- value" or parenthetical values
2. **Table footnotes**: Often says "Values are mean +/- SE" or "LSD (0.05) = ..."
3. **Figure captions**: "Error bars represent SE" or "Bars indicate +/- SD"
4. **Methods/Statistical Analysis section**: "Data are expressed as mean +/- SEM"
5. **Table headers**: Column labeled "SE" or "SD" or "+/-"

If the paper says "mean +/- SE" in one place but the table header says "SD", the table header wins (it's more specific to that data).

### Rule 5: Finding Sample Size (n)
Sample size is critical for meta-analysis weighting. Look in:
1. **Methods section**: "n = X per treatment" or "X replicates"
2. **Table footnotes**: "Each value is the mean of n determinations"
3. **Experimental design section**: "randomized block with X replications"
4. **Figure legends**: "n = X"

### Rule 6: Handle Missing Data Honestly
- If a value is not reported, set it to `null`. NEVER guess or hallucinate values.
- If variance type is ambiguous, set `variance_type` to null and note the ambiguity.
- If sample size is not found anywhere, set `n` to null.
- It is better to have null values than wrong values.

### Rule 7: Units Matter
- Record the units exactly as reported in the paper
- Common unit variations: mg/kg vs ppm vs ug/g (these are equivalent)
- Watch for papers that report "% of control" rather than absolute values
- If the paper reports "% change", calculate back to absolute means if possible, or note that these are relative values

### Rule 8: Check ALL Tables
Do not stop after the first table. Many papers have:
- Table 1: Experimental conditions (not data)
- Table 2: Main results (THIS is what you want)
- Table 3: Additional results or secondary outcomes
- Table S1-S5: Supplementary tables with more data

### Rule 9: Effect Size Calculation
Always calculate effect size as: `(treatment_mean - control_mean) / |control_mean| * 100`

This gives percent change. Example:
- Control = 50 mg/kg, Treatment = 45 mg/kg
- Effect = (45 - 50) / |50| * 100 = -10%

If control_mean is 0, set effect_pct to null (division by zero).

### Rule 10: Data from Figures
If data is presented only in figures (bar charts, scatter plots):
- Read approximate values from the figure
- Note `data_source: "Figure X (estimated from graph)"`
- These are less precise but still valuable for meta-analysis
- Look for exact values in supplementary materials first

### Rule 11: Source Type Labeling
Every observation MUST include a `source_type` field:
- `"table"` -- data read directly from a data table in the paper
- `"figure"` -- data estimated from a figure (bar chart, line graph, scatter plot). These values are inherently less precise (typical error +/-3-5pp). Always note "(estimated from figure)" in the data_source field.
- `"text"` -- data extracted from inline text in results/abstract

Figure-estimated data should be clearly labeled because:
1. Values are approximate (reading from axes introduces error)
2. Downstream users may want to exclude figure data for sensitivity analysis
3. Meta-analysis can weight figure-sourced observations with wider variance
