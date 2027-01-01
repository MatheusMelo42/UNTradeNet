# Reproducing the reviewed results

[Findings](README.md) · [Page guide](revisions.md)

Read the [tables](tables/), [plots](figures/) and [compact numerical results](results/) directly if you only need to check a claim. To rebuild them, work from the **repository root** on the branch containing this review. Use a fresh checkout if you have changed the interim data. No notebooks, raw ingestion or Overleaf access are required.

## 1. Set up Python

Tested on Linux with Python 3.12.13. The [requirements](requirements.txt) pin the direct dependencies used here. Package versions matter for tie breaking, random starts and access to the PPML scores.

```bash
python3.12 -m venv "$HOME/.venvs/untradenet-review"
source "$HOME/.venvs/untradenet-review/bin/activate"
python -m pip install -r thesis/review/requirements.txt
export PYTHONDONTWRITEBYTECODE=1
python -m pytest -q
```

The 55 tests include comparisons with scikit-learn for weighted kappa and the permutation statistics, direct enumeration of score pairs for the covariance matrix, and checks of currency units, fixed samples, missing votes and the product split. A small [gravity example](../../tests/test_thesis_regressions.py) checks the estimated slope and shared-country standard error against a model with an explicit column for every fixed effect. The exploratory PPML tests emit warnings about an unregistered `slow` mark and older fixed-effect syntax.

## 2. Locate the data

The network analysis reads the [checked-in interim data](../../data/interim/). It uses the HS02 dyads, country ideal points and individual ballots, including abstentions. The lagged regressions also use the master panel, the dyadic voting file and the annual and last-available geographic controls. Keep the [geographic lookup](../experiments/regions.csv) beside the scripts.

**One additional input is needed for the regressions.** Obtain `AgreementScores.Rdata` from [Voeten, United Nations General Assembly Ideal Points, V39](https://doi.org/10.7910/DVN/LEJUQZ). The master panel alone loses the preceding year's score when a pair has a gap in trade. Set `AGREEMENT` to the file, or use the original location below.

```bash
export AGREEMENT="data/raw/UN/dataverse_files/AgreementScores.Rdata"
```

The primary download was inaccessible during the review. The rerun used [this archived copy](https://github.com/ayushman1712/NS-Project/blob/f3195ab9aeac4598c02c404d22078420b19c2341/dataverse_files/AgreementScores.Rdata). The following fallback retrieves the same file into a new temporary directory and verifies the bytes. The [preparation step](../../src/regressions/thesis/prep.py) separately compares agreement and its missing values with `agree_fp` throughout the merged panel. This cross-check covers observed rows. It cannot authenticate values absent from that panel.

```bash
export AGREEMENT="$(mktemp -d)/AgreementScores.Rdata"
curl --fail --location --output "$AGREEMENT" \
  'https://media.githubusercontent.com/media/ayushman1712/NS-Project/f3195ab9aeac4598c02c404d22078420b19c2341/dataverse_files/AgreementScores.Rdata'
python - <<'PY'
import hashlib, os
from pathlib import Path
digest = hashlib.sha256(Path(os.environ["AGREEMENT"]).read_bytes()).hexdigest()
assert digest == "6c4ea08a3fac839f6791bde0bb0a8b121cb313cc95e0d6c081ca37817c36523c", digest
PY
```

**Two optional inputs** are available from [CEPII](https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/baci_webpage.html). Leave both archives compressed. They are large and need only be downloaded once.

| Variable | Release | Purpose |
| --- | --- | --- |
| `BACI` | [BACI_HS02_V202601.zip](https://www.cepii.fr/DATA_DOWNLOAD/baci/data/BACI_HS02_V202601.zip) | Sum the 23 annual product files, reconcile every directed total with the master panel and isolate chapter 27. |
| `BACI_PREVIOUS` | [BACI_HS02_V202501.zip](https://www.cepii.fr/DATA_DOWNLOAD/baci/legacy/202501/BACI_HS02_V202501.zip) | Read the country codes and the 2022 and 2023 files for the release comparison. |

## 3. Rebuild and compare

The [runner](reproduce.sh) uses 49,999 country permutations per annual regression and 9,999 shuffles for the main geographic tests. It can take tens of minutes. Intermediate files, including the constructed panels, stay in the output directory. Use a different `OUT` for each experiment to avoid mixing old and new results.

**With agreement only**, the run omits the two matched product rows in Table 22 and the release comparison.

```bash
bash thesis/review/reproduce.sh
python -m thesis.review.verify
```

**With both optional archives**, set the paths to their actual locations. Keep `AGREEMENT` from step 2.

```bash
export BACI="$HOME/Downloads/BACI_HS02_V202601.zip"
export BACI_PREVIOUS="$HOME/Downloads/BACI_HS02_V202501.zip"
export OUT="data/processed/thesis_review/full"
bash thesis/review/reproduce.sh
python -m thesis.review.verify "$OUT" --products --previous
```

[Verification](verify.py) compares CSV values with a numerical tolerance and LaTeX source as text. Include `--products` if using `BACI` and `--previous` if using `BACI_PREVIOUS`. A complete run checks 16 CSV files and 15 tables. An agreement-only run checks 15 CSV files and 14 tables, including the estimates for the shorter Table 22 in `event.csv`. It also refits the 26 main partial correlations with and without the exporter's own shipment in importer size. The largest absolute change was 0.000631.

**For the network results alone**, the interim data suffice. The selection search is separate so that the main runner always evaluates the fixed settings. These commands write only to the specified directory.

```bash
export OUT="data/processed/thesis_review/networks"
python -m thesis.experiments.cross --train-only "$OUT/training"
python -m thesis.experiments.nmi_ari_appendix --review-dir "$OUT" --draws 9999
python -m thesis.experiments.descriptives "$OUT"
python -m thesis.experiments.sensitivity "$OUT" --draws 9999
```

The highest admissible mean training AMI should be approximately 0.28152. The historical name `kappa, 10 nearest` in the training output denotes the annual-margins score S in the [page guide](revisions.md). Inspect `members.csv` for the annual partitions, `overlap.csv` for adjacent-year results, `pooled.csv` for the common-country comparisons and `timing.csv` for trade in year t against votes in t + offset. Community labels can be renumbered without changing the partition.

**For the regressions alone**, run the following with `AGREEMENT` set. Use `--workers 1` if memory is limited. To test the workflow with fewer permutations, replace 49999 with a smaller positive number and use a separate output folder.

```bash
python src/regressions/thesis/run_all.py 49999 --agreement "$AGREEMENT" \
  --out data/processed/thesis_review/regressions
```

In [mrqap.csv](results/mrqap.csv), `base` controls for geography and `size` adds log imports. `exceed` counts absolute correlations at least as large as the observed one. `p_holm` adjusts within the 13 years for a fixed measure and control set. In [ppml.csv](results/ppml.csv), `D1` and `A1` denote one-year lags, `dyad1` the alternative dyadic series and `calendar1` agreement on adopted resolutions in the preceding calendar year. The shared-country error is `se_dyad`. The unordered-pair error from the package is `se_pair_pkg`.

In [event.csv](results/event.csv), `Bp` interacts the absolute gap in mean positions with 2018–24. The `trend` model estimates a continuous line with a change of slope after 2017. In the separate `break` model, `Bp` is the step in 2018 relative to the old trend. `B2024` in the `years` model compares 2024 with 2017. `low` and `high` are pointwise 95% bounds.

## 4. Insert the exhibits into LaTeX

Copy the contents of [tables](tables/) and [figures](figures/) into folders with those names in a working copy of the manuscript. Each TeX file includes its own `table` environment, caption, label and notes. Replace the old environment with, for example, `\input{tables/geography}`. With `\graphicspath{{figures/}}` use `\includegraphics[width=\linewidth]{overlap.pdf}` inside a figure environment. Use the PDF for print. The two PNG files in this directory are previews for GitHub.

| Draft table | File in `tables/` | Figure | File in `figures/` |
| --- | --- | --- | --- |
| 8 | `topology.tex` | 1 | `positions.pdf` |
| 9 | `centrality.tex` | 3 | `example.pdf` |
| 10 | `overlap.tex` | 4 | `networks.pdf` |
| 11 | `geography.tex` | 5 | `distributions.pdf` |
| 12 | `mrqap_primary.tex` | 6 | `pairs.pdf` |
| 13 | `gravity_ppml_main.tex` | 7 | `clustering.pdf` |
| 14 | `coverage.tex` | 8 | `regions.pdf` |
| 15 | `correlations.tex` | 9 | `stability.pdf` |
| 16 | `members.tex` | 10 | `overlap.pdf` |
| 17 | `annual.tex` | 11 | `dispersion.pdf` |
| 18 | `dense.tex` | 12 | `gradient.pdf` |
| 19 | `resolution.tex` | | |
| 20 | `alternatives.tex` | | |
| 21 | `gravity_robustness.tex` | | |
| 22, new | `gradient.tex` | | |

The source uses `booktabs`, `makecell`, `amsmath`, `graphicx` and `natbib`. Table labels follow `tab:` plus the file stem, except `tab:mrqap`. Check references after replacing existing tables. Incorporate the [BibTeX entries](../references.bib) and [style](../lmuecon.bst), then compile with pdfLaTeX, BibTeX and pdfLaTeX twice. Keep any other entries already cited in your working copy. The local manuscript template predates the draft.

## What was reproduced and what was reconstructed?

- **Original regressions.** In a separate checkout of [the original revision](https://github.com/MatheusMelo42/UNTradeNet/tree/8980788d0eed11ee10d5867c1bb72737f3d63397), the 38 original PPML specifications and 52 annual permutation results reproduced the [stored outputs](../../data/processed/thesis_regressions/). The three regression TeX files matched byte for byte. The reviewed run reports 45 PPML specifications in `ppml.csv` and 78 annual tests, including the calendar-year comparison. The baseline-distance models are stored separately.
- **Independent numerical check.** A separate calculation balanced fitted exports to the observed exporter-year, importer-year and directed-pair totals, then solved for the political coefficients. The two main within-pair slopes, the period interaction, the initial trend and its change, together with their shared-country errors, matched the package estimates to within 0.000000001. This checks estimation on the same samples. It does not address possible confounding.
- **Fresh runs.** Both sets of commands in step 3 passed verification in fresh checkouts. The full run also matched the 16 CSV files, 15 TeX tables and 11 vector figures byte for byte. The shorter run produced identical figures and omitted the optional estimates as intended.
- **Main networks.** The code reads the tracked interim files in place of local compressed extracts. The training search, annual overlaps and 2024 memberships reproduce the central comparison. Geographic benchmarks use explicit areas, seeds and draw counts. The gravity benchmark is a documented reconstruction. Its differences from p. 28 are set out in the [page guide](revisions.md).
- **Appendix.** Table 18 reads the [earlier dense-graph summary](../../reports/tables/leiden_resolution_sensitivity_summary.csv). A separate rerun of [its generator](../../scripts/export_leiden_resolution_sensitivity.py) reproduced the numbers to rounding. Run it only in a separate checkout if you want to rebuild that input, since it writes to `reports/tables/`. Tables 19 and 20 use ten and twenty starts respectively. For the three-year variant, the reconstruction stacks current and two preceding years of ballots on the current country list, respecting each year's participation cutoff. It keeps the resolutions printed in the draft. The original pooling and tuning code was unavailable.
- **Data provenance.** The raw BACI aggregation matched all 691,915 positive exporter–importer–year totals to within one US cent. For the earlier archive the review retrieved the two relevant years and the country codes. No raw archive is redistributed here. The [CEPII documentation](https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/baci_webpage.html), [Gravity database](https://www.cepii.fr/CEPII/en/bdd_modele/bdd_modele_item.asp?id=8), [UN Library record](https://digitallibrary.un.org/record/4060887) and [UNGA data record](https://doi.org/10.7910/DVN/LEJUQZ) identify the underlying sources.
