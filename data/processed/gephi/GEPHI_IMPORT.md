# Gephi import guide (UNTradeNet)

## Files

| File | Network | Gephi edge type |
|------|---------|-----------------|
| `wtn_nodes.csv` / `wtn_edges.csv` | World Trade Network | **Directed** |
| `un_vote_nodes.csv` / `un_vote_edges.csv` | UN vote similarity | **Undirected** |

Dynamic exports include **`TimeInterval`** (ISO year `YYYY`) on every row. Use Gephi's **Timeline** after import.

**Node and edge ids** use **full country names** (BACI `country_name`). The node column / attribute **`iso3`** links back to the analysis pipeline.

**Easiest start:** open `snapshot_YYYY/wtn.gexf` or `snapshot_YYYY/un_vote.gexf` in Gephi (double-click or File → Open).

**Timeline (all years):** open `wtn_temporal.gexf` or `un_vote_temporal.gexf` (GEXF dynamic mode, integer years).

## Option A — Open a snapshot (.gexf)

1. Gephi → **File → Open** → `snapshot_2024/wtn.gexf` (or `un_vote.gexf`).
2. **Appearance → Nodes → Partition** → color by `ModularityClass`.
3. **Appearance → Edges → Ranking** → size by `Weight`.

## Option B — Spreadsheet import (one year, no timeline)

1. **File → Import spreadsheet** → `snapshot_2024/wtn_edges.csv`.
2. Import as **Directed**, map **Source**, **Target**, **Weight**.
3. **File → Import spreadsheet** → `snapshot_2024/wtn_nodes.csv` as **Nodes table**, map **Id** = Id, join on Id.
4. Repeat for `un_vote_*` with **Undirected** edges.

## Option C — Dynamic panel (CSV, all thesis years)

1. Import `wtn_edges.csv` (Directed, Weight, enable **TimeInterval** as time column if prompted).
2. Import `wtn_nodes.csv` (Id, TimeInterval).
3. Open the **Timeline** window and enable playback between 2012–2024.

## Option D — Temporal `.gexf` (recommended Timeline)

1. **File → Open** → `wtn_temporal.gexf` or `un_vote_temporal.gexf`.
2. Enable the **Timeline**; time range uses integer years `2012`–`2024`.
3. **Appearance → Nodes → Partition** → `ModularityClass`; **Edges → Ranking** → dynamic `weight`.

Vote edges include **all** non-null dyadic `agree_fp` values (full graph).

## Node attributes

- **ModularityClass** — Louvain community on that network (trade or vote).
- **TradeCommunity** / **VoteCommunity** — community on the *other* network (for comparison).
- **ideal_point_fp** — UNGA ideal point (when merged from partitions export).
- **Q_wtn**, **Q_vote** — modularity quality for that year's Louvain run.
- **iso3** — ISO 3166-1 alpha-3 code (nodes only).

Regenerate: `python scripts/export_gephi.py`
