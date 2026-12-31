"""Vector figures for the thesis, using the main estimates and country labels."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.metrics import (adjusted_mutual_info_score as ami, adjusted_rand_score as ari,
                             normalized_mutual_info_score as nmi)

from .clusters import INTERIM, knn, trade_intensity, vote_sims, year_arrays
from .nmi_ari_appendix import REGIONS

BLUE, ORANGE, GREEN, GREY = "#194d72", "#b54c15", "#157566", "#556471"
REGION = {"Africa": "#8254a1", "Americas": "#157566", "Asia": "#d27720",
          "Europe": "#315d99", "Oceania": "#b74962"}
TICKS = [2002, 2006, 2010, 2014, 2018, 2022, 2024]


def save(fig, folder, name):
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def period(ax):
    ax.set_xticks(TICKS)
    ax.set_xlim(2001.7, 2024.3)
    ax.axvspan(2001.7, 2011.5, color="#edf0f2", zorder=-5)
    ax.axvline(2017.5, ls=":", color=GREY, lw=1)


def overview(folder, points):
    fig, ax = plt.subplots(figsize=(6.15, 2.6))
    quantiles = points.groupby("year").ideal_point_fp.quantile([.25, .75]).unstack()
    ax.fill_between(quantiles.index, quantiles[.25], quantiles[.75], color="#dce2e5")
    for code, label, color, style, offset in [
        ("USA", "United States", BLUE, "-", 0), ("UKR", "Ukraine", GREEN, "--", 0),
        ("IND", "India", GREY, "-.", 0), ("RUS", "Russia", ORANGE, "-", .03),
        ("CHN", "China", "#733966", "--", -.08)]:
        values = points.loc[points.iso3 == code].set_index("year").ideal_point_fp
        ax.plot(values, color=color, ls=style)
        ax.text(2024.45, values.loc[2024] + offset, label, color=color, va="center")
    ax.set(xticks=TICKS, ylabel="UNGA ideal point", xlim=(2002, 2024))
    save(fig, folder, "positions")

    fig, axes = plt.subplots(1, 3, figsize=(6.15, 1.67))
    g = nx.barbell_graph(4, 0)
    pos = [(0, 1), (0, 0), (1, 1), (1, 0), (2.3, 0), (2.3, 1), (3.3, 0), (3.3, 1)]
    original = np.repeat([0, 1], 4)
    mod = nx.community.modularity(g, [set(range(4)), set(range(4, 8))])
    for ax, part, title in zip(axes, [original, np.r_[np.zeros(3, int), np.ones(5, int)], np.arange(8)],
                               ["(a) Trade", "(b) D moves", "(c) Singletons"]):
        nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#96a6aa", width=1.1)
        colors = [BLUE, ORANGE, GREEN, "#7e518c", "#31413e", "#993d54", "#686032", "#596673"]
        nx.draw_networkx_nodes(g, pos, ax=ax, node_size=214, node_color=[colors[i] for i in part])
        nx.draw_networkx_labels(g, pos, labels=dict(enumerate("ABCDEFGH")), ax=ax,
                                font_color="white", font_size=8)
        ax.set(xlim=(-.5, 3.8), ylim=(-.45, 1.45), title=title)
        text = f"Q = {mod:.2f}" if ax is axes[0] else "\n".join(
            f"{label} = {round(func(original, part), 2) + 0:.2f}" for label, func in
            [("NMI", nmi), ("AMI", ami), ("ARI", ari)])
        ax.text(.5, -.04, text, ha="center", va="top", transform=ax.transAxes, fontsize=8)
        ax.axis("off")
    save(fig, folder, "example")

    fig, axes = plt.subplots(1, 2, figsize=(6.15, 3.55))
    names, ballots, _, f = year_arrays(2024)
    region = pd.read_csv(REGIONS).set_index("iso3").region.loc[names]
    for ax, sim, title in zip(axes, [trade_intensity(f), vote_sims(ballots)[1]],
                              ["(a) Trade", "(b) Voting"]):
        coords = nx.spring_layout(nx.from_numpy_array(knn(sim)), seed=12, iterations=400)
        visible = nx.from_numpy_array(knn(sim, 3))
        nx.draw_networkx_edges(visible, coords, ax=ax, edge_color="#7d8d98", alpha=.48, width=.45)
        nx.draw_networkx_nodes(visible, coords, ax=ax, node_color=region.map(REGION).tolist(),
                               edgecolors="white", linewidths=.33, node_size=18)
        # Identify the same countries in both views without hiding nearby nodes.
        low, high = np.array(list(coords.values())).min(0), np.array(list(coords.values())).max(0)
        width, height = high - low
        markers = ["USA", "CHN", "RUS", "BRA", "ZAF", "AUS"]
        for side in [0, 1]:
            chosen = [code for code in markers
                      if (coords[names.index(code)][0] >= (low[0] + high[0]) / 2) == side]
            label_x = low[0] - .06 * width if side == 0 else high[0] + .06 * width
            last = low[1] - .09 * height
            for i, code in enumerate(sorted(chosen, key=lambda c: coords[names.index(c)][1])):
                x, y = coords[names.index(code)]
                last = max(last + .09 * height, min(y, high[1] - .09 * height * (len(chosen) - i - 1)))
                ax.annotate(code, (x, y), (label_x, last), fontsize=6.6, va="center",
                            ha="right" if side == 0 else "left", color="#26373e",
                            arrowprops=dict(arrowstyle="-", color="#49565f", lw=.5, shrinkB=2))
                ax.scatter([x], [y], s=23, c=REGION[region.loc[code]], linewidths=.65,
                           edgecolors="#25323b", zorder=4)
        ax.set_xlim(low[0] - .22 * width, high[0] + .22 * width)
        ax.set_title(title)
        ax.axis("off")
    handles = [Line2D([], [], marker="o", color=color, ls="", label=k) for k, color in REGION.items()]
    fig.legend(handles=handles, loc="lower center", ncols=5, columnspacing=.95, handletextpad=.12)
    fig.subplots_adjust(wspace=.03)
    save(fig, folder, "networks")

    fig, axes = plt.subplots(1, 2, figsize=(6.15, 2.32))
    for year, color, style in [(2002, GREY, "--"), (2024, BLUE, "-")]:
        countries, x, _, f = year_arrays(year)
        strength = (f + f.T).sum(axis=1)
        axes[0].plot(np.linspace(0, 100, len(strength)), np.sort(strength) / strength.sum() * 100,
                     color=color, ls=style, label=str(year))
        scores = vote_sims(x)[1][np.triu_indices(len(x), 1)]
        freq, boundary = np.histogram(scores, np.linspace(-1, 1, 21))
        axes[1].stairs(freq * 100 / len(scores), boundary, color=color, ls=style)
    axes[0].set(yscale="log", xlabel="Country percentile", title="(a) Share of trade (%)")
    axes[0].legend(loc="upper left")
    axes[1].set(xlabel="Voting score", title="(b) Share of country pairs (%)")
    fig.tight_layout()
    save(fig, folder, "distributions")


def geography(folder, data, labels, points):
    bins = pd.read_csv(data / "distance.csv")
    decile = pd.read_csv(data / "decile.csv")
    fig, axes = plt.subplots(1, 3, figsize=(6.2, 2.3))
    for ax, col, title in zip(axes[:2], ["share", "score"], ["(a) Trade above size", "(b) Voting score"]):
        ax.plot(np.arange(len(bins)) + .5, bins[col], marker=".", color=BLUE)
        ax.set(xticks=[0, 5, 10, 15, 20], xlabel="Distance (1,000 km)", title=title)
    for same, color, style, label in [(True, BLUE, "-", "Same region"), (False, ORANGE, "--", "Other region")]:
        s = decile[decile.same_region == same]
        axes[2].plot(s.decile, s.share, marker=".", label=label, color=color, ls=style)
    axes[2].set(xticks=[1, 4, 7, 10], xlabel="Voting decile", title="(c) Trade above size", ylim=(0, .8))
    axes[2].legend(loc="upper left", fontsize=7, handlelength=1.3)
    for ax in [axes[0], axes[2]]:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.tight_layout(pad=.3, w_pad=.6)
    save(fig, folder, "pairs")

    regions = pd.read_csv(REGIONS).set_index("iso3").region
    z = points.loc[points.year == 2024].set_index("iso3").ideal_point_fp
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.15))
    fig2, bars = plt.subplots(1, 2, figsize=(6.2, 2.9))
    for ax, ax2, name, label in zip(axes, bars, ["trade", "vote"], ["(a) Trade", "(b) Voting"]):
        counts = pd.crosstab(labels[name], regions).reindex(columns=REGION, fill_value=0)
        left = np.zeros(len(counts))
        for region, color in REGION.items():
            ax.barh(counts.index, counts[region], left=left, color=color, height=.72,
                    edgecolor="white", lw=.4, label=region)
            left += counts[region].to_numpy()
        ax.set(xlim=(0, 31), title=label, xticks=[0, 10, 20, 30])
        ax.invert_yaxis()
        ax.grid(axis="x")
        ax.grid(axis="y", visible=False)
        summary = z.loc[labels.index].groupby(labels[name]).quantile([0, .25, .5, .75, 1]).unstack()
        summary = summary.sort_values(.5, ascending=False)
        y = np.arange(len(summary))
        ax2.hlines(y, summary[0], summary[1], color="#99a7af", lw=.9)
        ax2.hlines(y, summary[.25], summary[.75], color=BLUE, lw=3)
        ax2.scatter(summary[.5], y, s=16, color=ORANGE, zorder=3, edgecolors="white", lw=.3)
        ax2.set(xlim=(-2, 2.5), yticks=y, yticklabels=summary.index, title=label, xlabel="Ideal point")
        ax2.invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=5,
               fontsize=8, columnspacing=1, handlelength=1.2)
    fig.subplots_adjust(bottom=.18, wspace=.25)
    fig2.tight_layout()
    save(fig, folder, "regions")
    save(fig2, folder, "dispersion")


def ordered_labels(frame):
    """Stable group names for one year's presentation only."""
    named = pd.DataFrame(index=frame.index)
    for col in ("trade", "vote"):
        sets = sorted(frame.groupby(col).groups.values(), key=lambda group: (-len(group), min(group)))
        for number, group in enumerate(sets, 1):
            named.loc[group, col] = col[0].upper() + str(number)
        named[col] = pd.Categorical(named[col], categories=[col[0].upper() + str(i)
                                                            for i in range(1, len(sets) + 1)], ordered=True)
    return named


def paths(folder, data):
    yearly = pd.read_csv(data / "overlap.csv").set_index("year")
    description = pd.read_csv(data / "descriptives.csv").set_index("year")
    for key, frame, axis, name in [("clustering", description, "Mean clustering", "clustering"),
                                   ("ami", yearly, "AMI with previous year", "stability")]:
        fig, ax = plt.subplots(figsize=(6.12, 2.2))
        period(ax)
        for net, col in [("trade", BLUE), ("vote", ORANGE)]:
            label = "Trade" if net == "trade" else "Voting"
            ax.plot(frame[net + "_" + key], color=col, marker="o" if net == "trade" else "s",
                    markersize=3.2, label=label)
            if key == "clustering":
                ax.plot(frame[net + "_random_clustering"], color=col, ls="--", label=label + ", rewired")
        ax.set_ylabel(axis)
        ax.set_ylim(bottom=0)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncols=4, fontsize=8)
        save(fig, folder, name)

    fig, panels = plt.subplots(2, 1, figsize=(6.15, 3.72), sharex=True)
    benchmarks = pd.read_csv(data / "shuffles.csv").set_index("year")
    for ax, metric in zip(panels, ["nmi", "ami"]):
        period(ax)
        ax.plot(yearly["cross_" + metric], color=BLUE, marker=".", label="Observed")
        for level, title, color, ls in [("subregion", "Subregions", ORANGE, "--"),
                                         ("region", "Regions", GREEN, "-."), ("global", "Unrestricted", GREY, ":")]:
            ax.plot(benchmarks[benchmarks.level == level]["shuffled_" + metric], label=title,
                    color=color, ls=ls, lw=1.25)
        ax.set_ylabel(metric.upper())
        ax.set_ylim(bottom=-.015)
    panels[0].legend(loc="lower center", bbox_to_anchor=(.5, 1), ncols=4, columnspacing=.9, fontsize=8)
    save(fig, folder, "overlap")

    event = pd.read_csv(data / "event.csv").query("model == 'years'")
    years = event.term.str[1:].astype(int)
    fig, ax = plt.subplots(figsize=(6.15, 2.57))
    ax.axvspan(2017.5, 2024.6, color="#f6eee9", zorder=-5)
    ax.axhline(0, color=GREY, lw=.85)
    ax.errorbar(years, event.b, yerr=[event.b - event.low, event.high - event.b],
                color=BLUE, fmt="o", ms=3.6, elinewidth=1.1, capsize=2.4)
    ax.scatter([2017], [0], marker="D", facecolor="white", edgecolor=ORANGE, zorder=5)
    ax.annotate("2017 reference", xy=(2017, .005), xytext=(2017, .092),
                arrowprops={"arrowstyle": "-", "color": ORANGE}, color=ORANGE, ha="center", fontsize=8)
    ax.set(xlim=(2002.4, 2024.6), xticks=[2003, 2006, 2010, 2014, 2017, 2020, 2024],
           ylabel="Coefficient relative to 2017", ylim=(-.18, .15))
    save(fig, folder, "gradient")


def run(data, folder):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "pdf.fonttype": 42,
                         "axes.spines.left": False, "axes.spines.right": False, "axes.spines.top": False,
                         "axes.edgecolor": "#acb4b7", "axes.grid": True, "axes.grid.axis": "y",
                         "grid.color": "#d5dde0", "grid.linewidth": .45, "axes.axisbelow": True,
                         "legend.frameon": False, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "ytick.major.size": 0, "xtick.major.size": 2.5, "xtick.color": "#374854",
                         "ytick.color": "#374854"})
    folder.mkdir(parents=True, exist_ok=True)
    points = pd.read_parquet(INTERIM / "unga_country_year.parquet").query("2002 <= year <= 2024")
    labels = pd.read_csv(data / "members.csv").set_index(["year", "iso3"])
    overview(folder, points)
    geography(folder, data, ordered_labels(labels.loc[2024]), points)
    paths(folder, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Combined directory of CSV results")
    parser.add_argument("output", type=Path, help="Figure directory")
    args = parser.parse_args()
    run(args.data, args.output)
