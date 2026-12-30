"""Regression tables from the PPML spec grid.

Older specification, kept for comparison. The regressions reported in the thesis are in src/regressions/thesis/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.io_utils import ensure_dir, load_config, logger, resolve_path

TERM_ROWS = [
    ("log_gdp_exporter", r"Ln(GDP) exporter"),
    ("log_gdp_importer", r"Ln(GDP) importer"),
    ("vote_align_lag1", r"VoteAlign$_{ij,t-1}$"),
    ("vote_align_lag2", r"VoteAlign$_{ij,t-2}$"),
    ("vote_align_lag3", r"VoteAlign$_{ij,t-3}$"),
    ("agree_fp_lag1", r"Agreement$_{ij,t-1}$"),
    ("agree_fp_lag2", r"Agreement$_{ij,t-2}$"),
    ("agree_fp_lag3", r"Agreement$_{ij,t-3}$"),
    ("log_distw_harmonic", r"Ln(dist)"),
    ("contig", "Border"),
    ("comlang_off", "Common language"),
]

META_ROWS = [
    ("fe_exporter", "Exporter fixed effect"),
    ("fe_importer", "Importer fixed effect"),
    ("n_obs", "$n$"),
    ("deviance", "Deviance"),
]

VARIABLE_LEGEND: list[tuple[str, str]] = [
    ("Dependent variable", r"Bilateral exports $F_{ij,t}$ (USD, CEPII BACI dyad totals)."),
    (
        r"Ln(GDP) exporter / importer",
        r"$\ln GDP_{i,t}$, $\ln GDP_{j,t}$ from CEPII Gravity (\texttt{gdp\_o}, \texttt{gdp\_d}); "
        r"shown in cols.\ (1)--(2) only.",
    ),
    (r"Ln(dist)", r"$\ln$(harmonic distance, \texttt{distw\_harmonic})."),
    ("Border", r"Dummy $=1$ if countries share a land border (\texttt{contig})."),
    ("Common language", r"Dummy $=1$ if common official language (\texttt{comlang\_off})."),
    (
        "VoteAlign",
        r"$1-\mathrm{PolDist}_{ij,t}/\max_t(\mathrm{PolDist}_t)$ from UNGA ideal-point distance; "
        r"lagged as in row label.",
    ),
    (
        "Exporter / importer FE",
        r"Country$\times$year fixed effects (cols.\ (3)--(6)); absorb $\ln GDP$ and multilateral resistance.",
    ),
]


def significance_stars(p_value: float) -> str:
    if np.isnan(p_value):
        return ""
    if p_value < 0.01:
        return "***"
    if p_value < 0.05:
        return "**"
    if p_value < 0.10:
        return "*"
    return ""


def format_p_value(p_value: float | None, *, decimals: int = 3) -> str:
    if p_value is None or (isinstance(p_value, float) and np.isnan(p_value)):
        return ""
    p = float(p_value)
    if p <= 0.0 or p < 0.001:
        return "<0.001"
    return f"{p:.{decimals}f}"


def format_coef_cell(estimate: float, p_value: float, *, decimals: int = 3) -> str:
    if estimate is None or (isinstance(estimate, float) and np.isnan(estimate)):
        return ""
    stars = significance_stars(float(p_value) if p_value is not None else np.nan)
    coef_line = f"{float(estimate):.{decimals}f}{stars}"
    p_formatted = format_p_value(p_value, decimals=decimals)
    if not p_formatted:
        return coef_line
    return f"{coef_line}\n({p_formatted})"


def export_variable_legend_csv(path: Path) -> None:
    pd.DataFrame(VARIABLE_LEGEND, columns=["variable", "definition"]).to_csv(path, index=False)


def _spec_columns(meta: pd.DataFrame, long_coef: pd.DataFrame) -> list[str]:
    if "spec_id" in meta.columns:
        order = meta["spec_id"].tolist()
    else:
        order = long_coef["spec_id"].drop_duplicates().tolist()
    return order


def _cell_for_term(long_coef: pd.DataFrame, spec_id: str, term: str) -> str:
    sub = long_coef[(long_coef["spec_id"] == spec_id) & (long_coef["term"] == term)]
    if sub.empty:
        return ""
    row = sub.iloc[0]
    est = row.get("Estimate", np.nan)
    pval = row.get("p_value", row.get("Pr(>|t|)", np.nan))
    return format_coef_cell(est, pval)


def _spec_uses_gdp(meta_by: pd.DataFrame, spec_id: str) -> bool:
    if meta_by.empty or spec_id not in meta_by.index:
        return False
    if "include_gdp" in meta_by.columns:
        return bool(meta_by.loc[spec_id]["include_gdp"])
    fe_exp = bool(meta_by.loc[spec_id].get("fe_exporter_year", False))
    fe_imp = bool(meta_by.loc[spec_id].get("fe_importer_year", False))
    return not (fe_exp or fe_imp)


def _political_lag_active(term: str, meta_by: pd.DataFrame, spec_ids: list[str]) -> bool:
    if not (term.startswith("vote_align") or term.startswith("agree_fp")):
        return True
    lag = int(term.rsplit("_lag", 1)[-1])
    prefix = term.rsplit("_lag", 1)[0]
    return any(
        not meta_by.empty
        and spec_id in meta_by.index
        and bool(meta_by.loc[spec_id].get("include_vote", True))
        and int(meta_by.loc[spec_id].get("lag", 1)) == lag
        and f"{prefix}_lag{lag}" == term
        for spec_id in spec_ids
    )


def _political_lag_in_spec(term: str, meta_by: pd.DataFrame, sid: str) -> bool:
    if not (term.startswith("vote_align") or term.startswith("agree_fp")):
        return True
    if meta_by.empty or sid not in meta_by.index:
        return False
    inc = bool(meta_by.loc[sid].get("include_vote", True))
    lag = int(meta_by.loc[sid].get("lag", 1))
    prefix = term.rsplit("_lag", 1)[0]
    return inc and f"{prefix}_lag{lag}" == term


def build_wide_table(long_coef: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Wide table: rows = variables / meta, columns = spec ids."""
    if long_coef.empty and meta.empty:
        return pd.DataFrame()

    spec_ids = _spec_columns(meta, long_coef)
    meta_by = meta.set_index("spec_id") if "spec_id" in meta.columns else pd.DataFrame()

    rows: list[dict[str, Any]] = []
    any_gdp = any(_spec_uses_gdp(meta_by, sid) for sid in spec_ids)

    for term, label in TERM_ROWS:
        if term.startswith("log_gdp") and not any_gdp:
            continue
        if term.startswith("vote_align") or term.startswith("agree_fp"):
            if not _political_lag_active(term, meta_by, spec_ids):
                continue
        row: dict[str, Any] = {"variable": label, "term": term}
        for sid in spec_ids:
            if term.startswith("log_gdp") and not _spec_uses_gdp(meta_by, sid):
                row[sid] = ""
                continue
            if (term.startswith("vote_align") or term.startswith("agree_fp")) and not _political_lag_in_spec(
                term, meta_by, sid
            ):
                row[sid] = ""
                continue
            row[sid] = _cell_for_term(long_coef, sid, term)
        rows.append(row)

    for key, label in META_ROWS:
        row = {"variable": label, "term": key}
        for sid in spec_ids:
            if meta_by.empty or sid not in meta_by.index:
                row[sid] = ""
                continue
            m = meta_by.loc[sid]
            if key == "fe_exporter":
                row[sid] = "yes" if bool(m.get("fe_exporter_year", False)) else "no"
            elif key == "fe_importer":
                row[sid] = "yes" if bool(m.get("fe_importer_year", False)) else "no"
            elif key == "n_obs":
                n = m.get("n_obs", "")
                row[sid] = str(int(n)) if pd.notna(n) and n != "" else ""
            elif key == "deviance":
                d = m.get("deviance", np.nan)
                row[sid] = f"{float(d):.3e}" if pd.notna(d) else ""
        rows.append(row)

    return pd.DataFrame(rows)


def _html_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _normalize_cell(raw: str) -> str:
    if not raw or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    s = str(raw).replace("\n", "; ")
    return s.strip()


def format_wide_csv_for_html(
    path: Path,
    *,
    spec_subtitles: dict[str, str] | None = None,
    table_class: str = "gravity-table",
) -> str:
    """Render gravity_ppml_main.csv as an HTML table for advisor report / PDF."""
    if not path.is_file():
        return "<p><em>Gravity table not found; run PPML.</em></p>"
    wide = pd.read_csv(path)
    spec_cols = [c for c in wide.columns if c not in ("variable", "term")]
    lines = [
        f'<table class="{table_class}">',
        "<thead><tr><th></th>"
        + "".join(f"<th>{_html_escape(str(c))}</th>" for c in spec_cols)
        + "</tr>",
    ]
    if spec_subtitles:
        lines.append(
            "<tr class=\"spec-subtitle\"><td><em>Spec</em></td>"
            + "".join(
                f"<td><em>{_html_escape(spec_subtitles.get(str(c), ''))}</em></td>" for c in spec_cols
            )
            + "</tr>"
        )
    lines.append("</thead><tbody>")
    for _, row in wide.iterrows():
        var = _html_escape(str(row["variable"]))
        cells = "".join(f"<td>{_html_escape(_normalize_cell(row.get(c, '')))}</td>" for c in spec_cols)
        lines.append(f"<tr><td>{var}</td>{cells}</tr>")
    lines.append("</tbody></table>")
    return "\n".join(lines)


def _latex_cell(raw: str) -> str:
    if not raw or raw == "---":
        return "---"
    if "\n" in raw:
        a, b = raw.split("\n", 1)
        return f"\\makecell[l]{{{a} \\\\ {b}}}"
    return raw


def wide_to_latex(wide: pd.DataFrame, *, caption: str, label: str) -> str:
    spec_cols = [c for c in wide.columns if c not in ("variable", "term")]
    col_spec = "l" + "c" * len(spec_cols)
    header = " & ".join(["", *spec_cols]) + " \\\\"
    legend_items = " ".join(f"\\textbf{{{name}}}: {desc}" for name, desc in VARIABLE_LEGEND)
    lines = [
        "% Requires: \\usepackage{booktabs} \\usepackage{makecell}",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        header,
        "\\midrule",
    ]
    for _, r in wide.iterrows():
        var = str(r["variable"])
        cells = [var] + [_latex_cell(str(r.get(sid, "") or "")) for sid in spec_cols]
        lines.append(" & ".join(cells) + " \\\\")
    ncols = len(spec_cols) + 1
    lines.extend(
        [
            "\\midrule",
            f"\\multicolumn{{{ncols}}}{{p{{\\linewidth}}}}{{\\footnotesize \\textbf{{Note:}} "
            r"PPML on export levels (not $\ln F$). Cols.\ (1)--(2): textbook dyad terms "
            r"$\ln GDP_i$, $\ln GDP_j$, $\ln dist$, border, language; cols.\ (3)--(6): same dyad "
            r"controls plus lagged VoteAlign with exporter- and importer$\times$year FEs (GDP omitted). "
            r"Primary sample 2012--2024 except col.\ (4) 2002--2024. "
            r"Parentheses are two-sided $p$-values ($<0.001$ when reported). "
            r"$^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$.}} \\\\",
            f"\\multicolumn{{{ncols}}}{{p{{\\linewidth}}}}{{\\footnotesize \\textbf{{Variables:}} {legend_items}}} \\\\",
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
        ]
    )
    return "\n".join(lines)


def export_gravity_table(
    config: dict[str, Any] | None = None,
    *,
    long_coef: pd.DataFrame | None = None,
    meta: pd.DataFrame | None = None,
) -> dict[str, Path]:
    config = config or load_config("config/analysis.yaml")
    processed = resolve_path(config, "processed")
    reports = ensure_dir(resolve_path(config, "reports_tables"))

    if long_coef is None:
        p = processed / "ppml_spec_grid.csv"
        long_coef = pd.read_csv(p) if p.is_file() else pd.DataFrame()
    if meta is None:
        p = processed / "ppml_spec_meta.csv"
        meta = pd.read_csv(p) if p.is_file() else pd.DataFrame()

    wide = build_wide_table(long_coef, meta)
    csv_path = reports / "gravity_ppml_main.csv"
    tex_path = reports / "gravity_ppml_main.tex"
    legend_path = reports / "gravity_ppml_main_legend.csv"
    wide.to_csv(csv_path, index=False)
    export_variable_legend_csv(legend_path)

    caption = "PPML gravity estimates: trade flows and lagged UNGA political alignment"
    tex_path.write_text(wide_to_latex(wide, caption=caption, label="tab:gravity_ppml_main"), encoding="utf-8")
    logger.info("Gravity table → %s, %s, %s", csv_path.name, tex_path.name, legend_path.name)
    return {"csv": csv_path, "tex": tex_path, "legend": legend_path, "wide": wide}
