"""GEXF 1.2 dynamic (integer year) export for Gephi Timeline."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import pandas as pd

from src.visualization.gephi_country_names import country_display_name
from src.visualization.gephi_export import format_time_interval

GEXF_NS = "http://www.gexf.net/1.2draft"
ET.register_namespace("", GEXF_NS)


def _gexf_tag(local: str) -> str:
    return f"{{{GEXF_NS}}}{local}"


def _canonical_undirected(iso_a: str, iso_b: str) -> tuple[str, str]:
    a, b = str(iso_a), str(iso_b)
    return (a, b) if a <= b else (b, a)


def _node_dynamic_columns(nodes: pd.DataFrame) -> list[str]:
    candidates = (
        "ModularityClass",
        "VoteCommunity",
        "TradeCommunity",
        "Q_wtn",
        "Q_vote",
        "ideal_point_fp",
    )
    return [c for c in candidates if c in nodes.columns]


def _attr_type(col: str) -> str:
    if col in ("ModularityClass", "VoteCommunity", "TradeCommunity"):
        return "integer"
    return "float"


def write_gexf_temporal(
    path: Path,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    directed: bool,
    graph_label: str,
    year_start: int,
    year_end: int,
    name_map: dict[str, str],
) -> None:
    """
    Write one dynamic GEXF file. ``nodes`` / ``edges`` use iso3 internally
    (columns iso3+year on nodes; Source/Target iso3 on edges).
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element(_gexf_tag("gexf"), attrib={"version": "1.2"})
    meta = ET.SubElement(root, _gexf_tag("meta"))
    ET.SubElement(meta, _gexf_tag("creator")).text = "UNTradeNet"
    ET.SubElement(meta, _gexf_tag("description")).text = graph_label

    graph = ET.SubElement(
        root,
        _gexf_tag("graph"),
        attrib={
            "mode": "dynamic",
            "timeformat": "integer",
            "start": str(int(year_start)),
            "end": str(int(year_end)),
        },
    )

    node_static = ET.SubElement(graph, _gexf_tag("attributes"), {"class": "node", "mode": "static"})
    ET.SubElement(
        node_static,
        _gexf_tag("attribute"),
        {"id": "0", "title": "iso3", "type": "string"},
    )

    dyn_cols = _node_dynamic_columns(nodes)
    node_dyn = ET.SubElement(graph, _gexf_tag("attributes"), {"class": "node", "mode": "dynamic"})
    node_attr_ids: dict[str, str] = {}
    for i, col in enumerate(dyn_cols, start=1):
        aid = str(i)
        node_attr_ids[col] = aid
        ET.SubElement(
            node_dyn,
            _gexf_tag("attribute"),
            {"id": aid, "title": col, "type": _attr_type(col)},
        )

    edge_dyn = ET.SubElement(graph, _gexf_tag("attributes"), {"class": "edge", "mode": "dynamic"})
    ET.SubElement(
        edge_dyn,
        _gexf_tag("attribute"),
        {"id": "0", "title": "weight", "type": "float"},
    )

    nodes_el = ET.SubElement(graph, _gexf_tag("nodes"))
    edges_el = ET.SubElement(graph, _gexf_tag("edges"))

    node_years: dict[str, set[int]] = {}
    if not nodes.empty and "iso3" in nodes.columns and "year" in nodes.columns:
        for row in nodes.itertuples(index=False):
            iso = str(row.iso3)
            y = int(row.year)
            node_years.setdefault(iso, set()).add(y)

    edge_groups: dict[tuple[str, str], list[tuple[int, float]]] = {}
    if not edges.empty:
        for row in edges.itertuples(index=False):
            src = str(row.Source)
            tgt = str(row.Target)
            y = int(row.year) if hasattr(row, "year") else int(format_time_interval(int(row.TimeInterval)))
            w = float(row.Weight)
            if directed:
                key = (src, tgt)
            else:
                key = _canonical_undirected(src, tgt)
            edge_groups.setdefault(key, []).append((y, w))
            node_years.setdefault(key[0], set()).add(y)
            node_years.setdefault(key[1], set()).add(y)

    nodes_by_iso_year: dict[tuple[str, int], Any] = {}
    if not nodes.empty and "iso3" in nodes.columns and "year" in nodes.columns:
        for row in nodes.itertuples(index=False):
            nodes_by_iso_year[(str(row.iso3), int(row.year))] = row

    for iso in sorted(node_years.keys()):
        display = country_display_name(iso, name_map)
        node_el = ET.SubElement(
            nodes_el,
            _gexf_tag("node"),
            {"id": display, "label": display},
        )
        attvalues = ET.SubElement(node_el, _gexf_tag("attvalues"))
        ET.SubElement(attvalues, _gexf_tag("attvalue"), {"for": "0", "value": iso})
        for y in sorted(node_years[iso]):
            nrow = nodes_by_iso_year.get((iso, y))
            if nrow is None:
                continue
            ys = str(y)
            for col, aid in node_attr_ids.items():
                val = getattr(nrow, col, None)
                if val is None or (isinstance(val, float) and pd.isna(val)):
                    continue
                ET.SubElement(
                    attvalues,
                    _gexf_tag("attvalue"),
                    {"for": aid, "value": str(int(val) if _attr_type(col) == "integer" else float(val)), "start": ys, "end": ys},
                )
        spells = ET.SubElement(node_el, _gexf_tag("spells"))
        for y in sorted(node_years[iso]):
            ys = str(y)
            ET.SubElement(spells, _gexf_tag("spell"), {"start": ys, "end": ys})

    edge_type = "directed" if directed else "undirected"
    for eidx, (key, year_weights) in enumerate(sorted(edge_groups.items())):
        src_iso, tgt_iso = key
        src = country_display_name(src_iso, name_map)
        tgt = country_display_name(tgt_iso, name_map)
        edge_el = ET.SubElement(
            edges_el,
            _gexf_tag("edge"),
            {
                "id": str(eidx),
                "source": src,
                "target": tgt,
                "type": edge_type,
            },
        )
        spells = ET.SubElement(edge_el, _gexf_tag("spells"))
        attvalues = ET.SubElement(edge_el, _gexf_tag("attvalues"))
        for y, w in sorted(year_weights, key=lambda t: t[0]):
            ys = str(y)
            ET.SubElement(spells, _gexf_tag("spell"), {"start": ys, "end": ys})
            ET.SubElement(
                attvalues,
                _gexf_tag("attvalue"),
                {"for": "0", "value": str(w), "start": ys, "end": ys},
            )

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="UTF-8", xml_declaration=True)
