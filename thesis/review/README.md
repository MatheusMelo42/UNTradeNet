# Has world trade split along political lines?

A review of *The Structural Fragmentation of Global Trade*, 2012–24

**Keep the distinction between trading groups and trade volumes.** Countries that vote alike tend to belong to the same trading groups more often than a geographic comparison would predict. That relationship was already present in 2012. There is little evidence that the groups moved closer together after 2017. Over the same period, exports between politically distant countries lost ground relative to exports between closer ones. The decline was under way before the 2018 tariffs.

Imagine an exporter that still sells most to the same ten markets. Its sales to a distant political partner can grow more slowly than its sales elsewhere without changing that list. The network and the gravity model can both describe this exporter accurately.

## What the three questions tell us

| Question in the draft | Answer from the rerun | Where to check |
| --- | --- | --- |
| RQ1. Do trade and voting groups coincide? | Among 159 countries present throughout, mean adjusted mutual information (AMI) was **0.252**. Exchanging voting histories within subregions gave **0.193** on average. None of 9,999 shuffles reached the observed mean. | [Table 11](tables/geography.tex) · [Counts and means](results/pooled.csv) |
| RQ2. Does alignment predict exports? | Once market size is included, the annual correlations with export shares are small. Within a directed pair, a larger lagged political distance is associated with lower exports, with substantial uncertainty. The estimate is **−0.173** (SE 0.100) and becomes **+0.012** (0.019) when China, the US, Russia and Ukraine are omitted. | [Annual tests](tables/mrqap_primary.tex) · [Main estimates](tables/gravity_ppml_main.tex) · [Exclusions](tables/gravity_robustness.tex) |
| RQ3. Which groups persist? | Mean AMI with the preceding year was **0.830** for trade and **0.548** for voting. Splitting each year's resolutions into two halves gave just **0.429** between voting partitions. Changes in the agenda can look like changes in political alignment. | [Annual series](results/overlap.csv) · [Repeated splits](results/reliability.csv) |

AMI measures how much one grouping tells us about another, allowing for chance agreement given group sizes. A value of 0.252 cannot be read as a percentage of countries. It also matters which countries enter the comparison. The test above follows the same 159 countries. The figure below lets coverage vary from year to year, as in the draft.

## What changed after 2017?

![Annual NMI and AMI for trade and voting groups against three shuffled benchmarks. The observed AMI peaks in 2018 within the evaluation period and is lowest in 2024.](figures/overlap.png)

**Figure 10.** Grey shading marks 2002–11, used to choose the settings. The dotted vertical line separates 2012–17 from 2018–24. The lower panel adjusts for chance. The subregional comparison preserves the mix of voting groups inside each area. [Vector figure](figures/overlap.pdf) · [Annual benchmarks](results/shuffles.csv)

Mean annual AMI moved from **0.247 to 0.241**. With conventional paired voting scores, the change is **+0.001**. Ending the original series in 2023 also gives **+0.001**. These estimates support a conclusion of little systematic change. They give no precise bound on how large a change could have gone undetected. [Period comparisons](results/changes.csv)

![Estimated export gradient by year relative to 2017. The series begins above zero, falls before 2018 and finishes below zero. Bars show pointwise 95% intervals.](figures/gradient.png)

**Figure 12.** The political distance of each pair is held fixed at the absolute gap between the countries' mean ideal points in 2012–17. Each dot shows how the export gradient per unit of that gap differs from 2017, conditional on exporter-year, importer-year and directed pair effects. The 2017 point is zero by construction. [Vector figure](figures/gradient.pdf) · [Estimates and intervals](results/event.csv)

The period comparison gives **−0.0708** (SE 0.0202). For each extra unit of baseline political distance, the fitted ratio of exports in 2018–24 to exports in 2012–17 is about 6.8% lower, since `100 × (exp(−0.0708) − 1) ≈ −6.8`. For example, a growth factor of 1.20 would become about 1.12. Both pairs could still have increased trade.

A separate regression asks whether the downward trend accelerated after 2017. The estimated annual change in slope is **−0.0027** (SE 0.0056). The evidence for a period difference is stronger than the evidence for a break. Neither comparison identifies the effect of the tariffs. [New appendix Table 22](tables/gradient.tex)

## How to revise the draft

1. **Revise the framing and methods first.** The [page guide](revisions.md) explains the substantive corrections, gives replacement wording and links the primary sources. Page and table numbers refer to the draft with the conclusion on pp. 37–38.
2. **Update the text and exhibits together.** The [tables](tables/) contain complete LaTeX floats for Tables 8–21 plus the new Table 22. The [figures](figures/) contain print-ready PDFs for Figure 1 and Figures 3–12. Figure 2 is a conceptual diagram. The [file map and build instructions](replication.md) explain how to use these with the [bibliography](../references.bib) and [style](../lmuecon.bst).
3. **Check the argument against the evidence.** The [result files](results/) are small enough to read on GitHub. The [replication guide](replication.md) also gives commands to regenerate them, including the optional product and data revision checks.

The live manuscript is maintained separately in Overleaf. The files here leave that project and the original results intact. Review the proposed wording, verify the submission details and update the tools disclosure for the work actually used.
