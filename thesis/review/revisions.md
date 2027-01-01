# Revision guide by printed page

[Findings](README.md) · [Files and replication](replication.md)

The page numbers below are the numbers printed in the draft. The first page of the introduction is p. 1. The new tables retain the original numbering through Table 21. The passages in block quotes are suggested wording for the author to adapt. The **first priorities** are the contribution on p. 12, the voting measure on p. 13, the annual tests on p. 31 and the interpretation of Figure 12 on p. 34.

## pp. 1–3 and 37–38 · Ask the same question at both ends

Keep the two meanings of fragmentation in the opening. Both concern **change**. An above-chance match in a single year could persist for decades without countries sorting further into blocs. Conversely, existing trading partners can move apart in value without changing group. Carry both ideas into Table 1 and the conclusion.

> I ask whether trading communities came to resemble voting communities more closely between 2012 and 2024. I also ask whether exports between politically distant partners grew more slowly than exports between closer partners. A country can redirect some purchases without changing its main suppliers, so the two comparisons need not give the same answer.

RQ2 on p. 1 asks about a change followed by a change. Only some of the regressions track a given pair. Suggested wording for Table 1 is “How does political alignment relate to exports across pairs and within a given pair over time?” Put the comparison of **growth by initial distance** on its own line. Give the date cut as 2012–17 versus **2018–24**, including 2018. For Figure 1, identify the shaded band as the central half of *countries*. It describes dispersion across states.

## pp. 4–12 and 35–36 · Narrow the claim of novelty

[Magu and Mateos (2018), Section 6 and Table 5](https://doi.org/10.1007/978-3-319-72150-7_95) already constructed a trade network and a UN voting network, detected communities in both and compared memberships. Add their row to Table 6 with ticks in its first three columns. The distinctive contribution is the annual comparison, the geographic benchmark and the link to a separate comparison of directed export values.

> Magu and Mateos (2018) pool observations for 1990–2014, identify communities with Louvain and compare particular groups using the Jaccard index. I estimate two partitions for each year and compare them as a whole. I ask how much of the match remains when countries exchange voting histories within their own subregion. I then examine whether the relative growth of bilateral exports changed over the same period.

A short addition to the existing review is enough. The following studies resolve specific ambiguities.

| Location | Change and reason |
| --- | --- |
| pp. 6–7, Table 3 | Read [Morrow, Siverson and Tabares (1998)](https://doi.org/10.2307/2585487) with their [1999 correction](https://doi.org/10.2307/2586123). The correction changes estimates, standard errors and interpretation. Remove the unqualified inference about alliances based on the original table. |
| pp. 7 and 36 | [Gopinath et al. (2025)](https://doi.org/10.1016/j.jinteco.2024.104042) compare trade across predetermined blocs, including a narrower and a broader classification. Their percentage comparison of bloc pairs has a different denominator from a coefficient per unit of political distance. |
| pp. 9–11 | [Cho et al. (2023)](https://doi.org/10.1038/s41598-023-32686-2) motivate checking resolution. [Tsai and Lin (2026)](https://doi.org/10.1007/s41109-026-00797-0) study supply chains and subsequent diplomatic alignment. These help distinguish the scale of the groups from the direction of influence. |
| pp. 11–12 and 36 | [Bosone and Stamato (2024), Table 1](https://doi.org/10.2866/540886) compare all goods and non-energy trade. [Bonadio et al. (2025), equation 3.11 and Figure 6](https://doi.org/10.5089/9798229034029.001) interact UN agreement with year. Explain the different periods, outcome, political measure and reference year before comparing signs. |

## pp. 8, 13–14 and 21–25 · Give each voting measure its own name

The draft calls the network weight Cohen's weighted kappa. The [code](../experiments/clusters.py) uses different sets of ballots for the observed and expected disagreements. The distinction affects which links survive.

> I code no, abstain and yes as 0, ½ and 1. For a pair of countries I average the absolute difference on resolutions where both voted. For expected disagreement I draw independently from each country's own annual distribution of votes. My score S equals one minus the ratio of observed to expected disagreement. If both countries always cast the same constant vote I assign one, following the original implementation.

For example, Comoros and Saint Kitts and Nevis cast 16 joint votes in 2013. The observed mean disagreement was 1/16. Using the two annual distributions gives 1/37 in the denominator and hence **S = −1.3125**. Using only the 16 joint votes for both distributions gives **κ = 0**. Do not impose a lower bound of −1 on S.

Use “voting score” throughout Table 4, equation (2), Tables 8–9, Figures 5–6 and the surrounding prose. Reserve [weighted kappa](https://doi.org/10.1037/h0026256) for the check that estimates both margins on the joint observations and leaves zero denominators undefined. In 2024 the check removed 198 links and added 184. Nevertheless, the pooled gap over the subregional benchmark remained **0.055**, close to **0.059** with S. [Link counts by year](results/descriptives.csv) · [Paired benchmark](results/paired_pooled.csv)

Keep the regressors distinct from both network weights. **D** is an absolute distance between ideal points, so larger values indicate greater separation. **A** is the published agreement score, where larger values indicate greater alignment. The [author's agreement code](https://github.com/evoeten/United-Nations-General-Assembly-Votes-and-Ideal-Points/blob/master/DyadicAgreementScores.R) drops unanimous votes and gives half credit for an abstention against a yes or no. Describing A as the fraction of identical votes loses this distinction.

## pp. 13–17, 20–27 and 39–42 · Describe exactly which graph is being measured

- **Trade intensity.** Compute two-way trade and country strengths on the common annual network sample. In equation (1), total strength counts each bilateral sum twice. Trading at twice the size benchmark gives a rescaled score of 1/3. The benchmark alone says nothing about physical distance.
- **Edges.** Keep a link if either country picks the other among its ten closest partners. That is why mean degree can exceed ten. Subtract the smallest finite off-diagonal score in that layer and year, then add a small positive constant to retained links. A uniform shift preserves the ordering and can change weighted modularity. Including every tie at the cutoff leaves a 0.058 subregional gap.
- **Selection.** Use ten starts in the 2002–11 search. Apply the three filters to *training-year averages* for each setting. Require at least two groups of three or more, at most 10% of countries alone and mean AMI between starts of at least 0.80. Of 9,216 combinations, 4,848 qualify. Mean AMI is 0.28152 at trade resolution 2.25 and voting resolution 2.75, versus 0.28054 at voting resolution 2.50. Preserve the p. 16 disclosure that exploratory results were already visible. Use 100 starts for the main estimates.
- **Different graphs answer different questions.** In [Table 8](tables/topology.tex), separate directed density and full trade strength from statistics for the ten-partner network. [Table 9](tables/centrality.tex) excludes self-comparisons and separates eigenvector centrality on all two-way trade from unweighted betweenness on retained links. Specify the graph in every caption. A force layout does not establish membership.
- **Concrete example.** China and Japan share a trade group and belong to different voting groups in 2024. China and Russia show the reverse pattern. Readers can check [Table 16](tables/members.tex) before interpreting the charts. The 53-country set on pp. 20–21 is the union of the three voting groups with the highest mean ideal points, a descriptive summary of twelve groups.
- **Uncertainty.** Agreement between solutions from two batches of starts is high. Agreement between independent halves of a year's agenda is much lower. Across 20 random splits per year, the mean is 0.429. Avoid inferring whether trade drives alignment or alignment drives trade from the stability ranking alone.

## pp. 18–20, 39 and 43 · Show how the samples change

Use the following counts as a reconciliation. Several restrictions overlap. Subtracting the number missing each variable separately will double-count some rows.

| Sample | Directed pair-years | What the count measures |
| --- | ---: | --- |
| BACI HS02 V202601, 2002–24 | 691,915 | Recorded positive exports, summed across products |
| Complete geography | 666,800 | 11,521 lack all three controls and 13,594 more lack only common language |
| Also require contemporaneous country ideal points | 582,336 | Before the primary exclusions |
| After the [country exclusions](../../src/features/samples.py) | 574,967 | Descriptive sample, 2002–24 |
| Lagged D, 2012–24 | 344,964 | Political information joined independently by source year |
| Lagged A, 2012–24 | 344,960 | One fewer observation in 2021 and three fewer in 2022 |
| With directed pair effects | 343,540 or 343,536 | D or A respectively, after removing singletons |
| Baseline distance × period | 343,960 | A separate sample requiring pre-2018 averages |

**Check the political series.** The [country file](../../data/interim/metadata_unga.json) and the supplied dyadic distances differ. On the 574,967 common observations, the mean absolute difference is 0.030 units. Compute D from the country estimates throughout. Report the alternative dyadic series in [Table 21](tables/gravity_robustness.tex). The pair estimate moves from −0.173 to −0.152.

**Clarify the lag.** The [published series](https://doi.org/10.7910/DVN/LEJUQZ) labels agreement years as session number plus 1945. Of 1,102 recorded votes on adopted resolutions in the [UN Library extract](https://digitallibrary.un.org/record/4060887) in regular sessions beginning in 2011–23, 73 fall in the following calendar year. This shows why a lagged session label cannot guarantee temporal ordering. The two collections need not cover the same ballots. Rebuilding agreement strictly from the preceding calendar year gives 0.824 (SE 0.417) with pair effects, compared with 1.081 (0.502) for published agreement.

**Treat the last year cautiously.** [CEPII's BACI documentation, FAQ 3](https://www.cepii.fr/DATA_DOWNLOAD/baci/doc/baci_webpage.html) explains why later releases can revise the most recent year. The [two-release check](results/revisions.csv) gives 30,856 positive flows for 2023 in V202501 and 32,286 in V202601. In the same 184-country network, AMI against voting moves from 0.233 to 0.234.

> Of 32,286 positive flows in 2023, 4,229 were absent in 2024. They represented 0.74% of the previous year's trade value. A further 1,818 flows appeared or returned, bringing the 2024 total to 29,875. Some disappearances may reflect delays in reporting. I therefore repeat the main comparisons through 2023.

## pp. 27–30 and 34–35 · Separate the geographic comparison from the change over time

The [annual table](tables/overlap.tex) uses the countries present in each year. For [Table 11](tables/geography.tex), restrict the fitted partitions to the same 159 countries and move whole voting histories together in every shuffle. Use five regions and, for the finer comparison, the [UN M49](https://unstats.un.org/unsd/methodology/m49/overview/) intermediate region where available, otherwise the subregion. The [lookup](../experiments/regions.csv) also assigns historical Serbia and Montenegro to Southern Europe.

> I observed a mean AMI of 0.252 on the common sample. Exchanging voting histories within regions gave 0.165 on average. Within smaller areas it gave 0.193. The 0.059 gap in the second comparison measures how much larger the observed overlap is than under this particular reassignment of partners. Common borders, trade agreements and other shared characteristics could contribute to the gap.

This replaces “region alone accounts for about two thirds”. A ratio of two AMIs cannot decompose the causes of the observed overlap. The test is one-sided. With no exceedances in 9,999 draws, the [finite-draw p-value](https://doi.org/10.2202/1544-6115.1585) is 0.0001. For the four regional comparisons, Europe's unadjusted 0.0375 becomes 0.075 after Holm adjustment. The Americas and Asia remain below 0.05. Omitting the EU and UK **after fitting** assesses membership on the remaining countries. Those excluded still helped form the original groups.

The gravity-based row in the draft could not be recovered exactly. The [documented reconstruction](../experiments/sensitivity.py) fits annual directed PPML including unrecorded pairs as zeros, adds fitted values in both directions and compares them with two-way trade in the same currency units. It gives **0.170 versus 0.127**, a difference of **0.043** for subregions. The draft gives 0.179 versus 0.129 and reports a gap of 0.049. Use the new specification and its numbers together or retain the earlier figures only with the corresponding estimator.

For the time comparison, avoid the standard error of 0.014 on p. 28 unless the original group deletion rule and scaling can be recovered. The geographic permutations test the level of overlap. They do not test equality of two non-zero means. Report [the change across samples](results/changes.csv), the [169 resolution combinations](results/resolution_summary.csv) and the [alternative networks](results/alternatives_summary.csv). The change in AMI ranges from about −0.022 to +0.028 across the resolution grid. At voting resolutions 1.25 **and 1.50** it is positive for all thirteen trade resolutions. At 2.50 it is always negative. Table 20 holds the draft's settings fixed and uses 20 starts. Its first row can differ slightly from the 100-start main estimate.

## pp. 17, 30–31 · Correct the annual permutation tests

The [old calculation](https://github.com/MatheusMelo42/UNTradeNet/blob/8980788d0eed11ee10d5867c1bb72737f3d63397/src/regressions/thesis/mrqap.py) can be inspected at commit `8980788`. It filled the political residual matrix only where trade was observed. After permuting both country axes, it intersected the moved cells with the original observations. That changes the sample being compared with the observed statistic. For 2018 agreement with importer size, the observed sample contains 27,172 ordered pairs. The original procedure retained about 20,560 on average in a draw.

| 2018 agreement, with size | Observed partial r | Draws | Two-sided p |
| --- | ---: | ---: | ---: |
| Original, changing sample | −0.03096 | 5,000 | 0.03499 |
| Original, changing sample | −0.03096 | 49,999 | 0.03502 |
| Revised, fixed sample | −0.03096 | 5,000 | 0.05299 |
| Revised, fixed sample | −0.03096 | 49,999 | 0.05406 |

The difference survives increasing the number of draws. The revised procedure changes both the first projection and the set of observations retained after shuffling. Report it as a **modification** of [Dekker, Krackhardt and Snijders (2007)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2798974/). Country exchangeability remains an assumption, especially with geographically clustered outcomes and selection into positive trade.

> I first removed the association between the political measure and the controls on all eligible pairs with political data. I applied the same random permutation to rows and columns of these residuals. I then used the original positive-flow observations, projected the permuted variable on the controls again and calculated the partial correlation with the export share. Where agreement was missing I fixed the countries on both sides of each affected pair.

This fixes seven countries in 2021 and four in 2022. [The results](results/mrqap.csv) identify them in `fixed` and give the counts of exceedances. [Table 12](tables/mrqap_primary.tex) reports separate counts for D and A. With importer size, the agreement correlations are below the 5% threshold in **2012–15 and 2019** before multiple testing adjustment. None passes it after applying [Holm's procedure](https://www.jstor.org/stable/4615733) to the 13 years for that measure and specification. The smallest adjusted p is 0.343. No annual distance estimate with importer size passes even the unadjusted threshold.

The importer's total purchases include the very flow being explained. Removing it from the size control changes all 26 main partial correlations by less than 0.001. The [replication guide](replication.md) gives the calculation. This checks one mechanical relationship. It cannot establish exogeneity.

## pp. 18, 31–33 and 43 · Put the gravity coefficients on a useful scale

In equation (7) write the conditional mean as an exponential. PPML permits heteroskedasticity under a correctly specified conditional mean. This leaves open omitted influences on the mean and [finite-sample bias with three sets of fixed effects](https://doi.org/10.1016/j.jinteco.2021.103513).

- In [Table 13](tables/gravity_ppml_main.tex), compare columns (1) and (2) on the **same 250,934 observations**. The draft's 265,271 in (1) mixed the addition of a regressor with a change of sample. Both GDP elasticities in the revised first column round to 0.83.
- Pair effects absorb the fixed component of geography. Population-weighted distance can change over time. Keeping its log alongside pair effects gives −0.191 (0.103). Use a different label for the separate model that allows the coefficient on geographic distance to vary by year.
- Report the errors allowing for [shared countries](https://doi.org/10.1093/pan/mpv018) first. Sum PPML scores over both roles of each country, subtract one contribution for each unordered pair counted twice and use the factor G/(G−1) for G countries. The t reference with G−1 degrees of freedom is an approximation. [Estimator](../../src/regressions/thesis/ppml_errors.py) · [Estimates](results/ppml.csv)

> With exporter-year and importer-year effects I estimate a coefficient of −0.032 (SE 0.037) on lagged political distance. With directed pair effects the estimate is −0.173 (0.100). A change of 0.19 units, about one within-pair standard deviation, corresponds to 3.2% lower fitted exports. For a one-unit change, the 95% interval runs from 31.0% lower to 2.4% higher exports.

The pair estimate for agreement is 1.081 (0.502). Five percentage points of agreement correspond to `100 × (exp(0.05 × 1.081) − 1)`, about 5.6%. Report both measures' sensitivity to the end year and country exclusions. Positive-flow results condition on recorded trade. The zero check assigns zero to eligible unrecorded flows, which can include missing reports.

## pp. 18, 32–38 and new Table 22 · Explain why the two gravity results differ

The distinction is easiest to see after removing China, the United States, Russia and Ukraine.

| Regressor | What varies | Estimate without those four |
| --- | --- | ---: |
| Lagged D, Table 13 model | A pair's political distance over time | +0.012 (0.019) |
| Baseline distance × 2018–24, Table 22 | The relative growth of pairs at different initial distances | −0.0475 (0.0166) |

Even on **the same 324,829 observations with both terms included**, the estimates are −0.0282 (0.0240) and −0.0507 (0.0179), respectively. See the `joint` rows in [event.csv](results/event.csv). Compute baseline distance as the **absolute difference of the two 2012–17 means**. Averaging annual absolute differences would give another measure.

Suggested caption for [Figure 12](figures/gradient.pdf) and interpretation for pp. 34–35 follow.

> Each estimate gives the difference from 2017 in the export coefficient on baseline political distance. The model includes exporter-year, importer-year and directed pair effects. Bars give pointwise 95% intervals allowing for dependence between observations sharing either country.
>
> In 2024, for each additional unit of initial political distance, the fitted growth factor relative to 2017 was 8.7% lower, conditional on the fixed effects. Comparing 2018–24 with 2012–17 gives a shortfall of 6.8% per unit. I find a decline before 2018 as well. The estimated annual slope changed by −0.0027 (SE 0.0056) after 2017, so the aggregate data give little evidence of an acceleration at that date.

This is a comparison of fitted growth factors. Avoid interpreting −0.091 as the fall in a particular bilateral flow. The four-country exclusion result belongs to [Table 22](tables/gradient.tex). The plotted line uses the full primary country set.

**Which products?** The 25-country exclusion on pp. 36–37 removes all goods in both directions. Keep its disclosure that the list was chosen after seeing the result. A separate check removes [HS chapter 27](https://www.wcoomd.org/-/media/wco/public/global/pdf/topics/nomenclature/instruments-and-tools/hs-nomenclature-older-edition/2002/hs-2002/0527erev1.pdf?la=en), including mineral fuels, oils and electricity, within each flow. On the same 342,773 observations with positive exports outside that chapter, the period coefficient moves from −0.0708 to −0.0549 (0.0155). The estimated change in slope outside chapter 27 is −0.0064 (0.0033, p = 0.056). A relative shortfall remains. Attributing the difference in coefficients to energy prices would require further assumptions.

## pp. 44–51 · References and submission details

The [bibliography](../references.bib) supplies the cited works and additions. Change `signorino2002` to `signorino1999` and `fagiolo2009` to `fagiolo2010` in any local citations using the old keys. The latter uses the journal issue year. Check the corrected author lists, years and page ranges, particularly Boehmke et al. and Fagiolo, Squartini and Garlaschelli. For the ideal points, `voeten2026fp` now prints the [Dataverse citation](https://dataverse.harvard.edu/dataverse/Voeten), Voeten (2009), version 39, updated 30 July 2026. Run BibTeX again after replacing the database and style.

Before submitting, verify the registered title, examiner, date, applicable examination regulations and length against the [LMU Economics programme information](https://www.lmu.de/isc/en/isc-studi-wiki/study-programs/economics-study-programs/) and the chair's instructions. Check every model name against the actual record of use. If adopting this review, describe Codex (OpenAI, GPT-6) and the extent of the source checks, proposed text, calculations, code, tables and figures retained. The author must verify the final wording and sign the declaration personally.
