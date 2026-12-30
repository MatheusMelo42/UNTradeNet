# Voting measures and community detection: first test (28 December 2026)

Run: `python clusters.py <this folder>`, then `python nested.py` (reads the grid in /tmp/exp).
Own signed-modularity Louvain (not python-louvain); vote measures built from roll calls by calendar year
(yes 1, abstain 0.5, no 0); countries voting on at least half of the roll calls and present in trade.
Resolution picked per network on 2002-2011: seed stability >= .8, at most 10% of countries alone,
reproducibility >= .6 (split-half of roll calls; adjacent years for trade), then most groups with 3+ members.
Cross-network AMI is evaluated on 2012-2024 (yearly mean).

| Voting measure (all ties unless said) | size-removed trade | reliance, 10 nearest | reliance, all |
|---|---|---|---|
| agreement above median | 0.24 | 0.13 | 0.13 |
| correlation net of resolution mean | 0.24 | 0.13 | 0.13 |
| agreement (close to current) | 0.24 | 0.13 | 0.13 |
| Cohen's kappa | 0.21 | 0.12 | 0.12 |

- Votes support 2-3 blocs with split-half AMI about 0.8-0.9. 10-nearest-neighbour graphs give 4-10 groups
  at about 0.45-0.6.
- Two-level split (exploratory, chosen after seeing the above): about 6 groups, split-half 0.47,
  AMI with trade 0.26; 95th percentile under shuffled labels 0.03.
- Trade groups are largely regional, so part of the overlap is probably geography. Not yet controlled.
- Picked resolutions sit at the edge of the grid (0.5 or 3.0); widen it before quoting.

## Literature to read
- Macon, Mucha & Porter (2012), Community structure in the UN General Assembly, Physica A 391, 343-361.
- Häge (2011), Choice or circumstance?, Political Analysis. doi:10.1093/pan/mpr023
- Häge & Hug (2016), Consensus decisions and similarity measures, International Interactions.
- Gómez, Jensen & Arenas (2009), Communities in networks of correlated data, Phys. Rev. E 80, 016114.
- Traag & Bruggeman (2009), Positive and negative links, Phys. Rev. E 80, 036115.
- Piccardi & Tajoli (2012), Existence and significance of communities in the World Trade Web, PRE 85.
- Barigozzi, Fagiolo & Mangioni (2011), Community structure of the trade multi-network, Physica A.
Only Macon et al. was opened (summary level); the others are identified from database records.

## Second test: choice driven by cross-network agreement (`cross.py`, `cross_selection.csv`)

Voting measure, trade network and both resolutions (0.25-4.0) picked jointly on 2002-2011, evaluated on 2012-2024.
Limits: at most 10% of countries alone, seed stability >= .8.

| Picked by | Vote / trade network | Groups (vote / trade) | AMI 2012-24 | NMI 2012-24 |
|---|---|---|---|---|
| AMI | kappa 10-nearest / size-removed trade 10-nearest | 10.8 / 17.0 | 0.25 | 0.39 |
| NMI | agreement 10-nearest / reliance, all ties | 18.4 / 28.9 | 0.13 | 0.48 |
| NMI, no limits | correlation / reliance (53% of countries alone in votes) | 3.9 / 28.9 | 0.11 | 0.64 |

- Vote split-half AMI for the AMI pick: 0.44 (moderate). Shuffled-label 95th percentile: 0.03.
- The 2012-2024 years are not fully untouched: the first test's results on them were seen before this run.
- The first test's selection used 2002-2010, not 2002-2011 as stated above. This run uses 2002-2011.
- PPML and MRQAP controls (distance, contiguity, language; PPML also country-year effects) include no region
  control and do not adjust the cluster comparison. The PPML uses agree_fp, not the clusters.
