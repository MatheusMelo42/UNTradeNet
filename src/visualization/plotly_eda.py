"""Plotly helpers for EDA and thesis-ready static exports."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

logger = logging.getLogger("untradenet.visualization")


@dataclass
class PlotlyExportSettings:
    html: bool = True
    png: bool = True
    pdf: bool = True
    width: int = 900
    height: int = 450
    # Higher scale improves print quality in thesis (2 = retina-ish)
    scale: int = 2


def kaleido_available() -> bool:
    try:
        import kaleido  # noqa: F401

        return True
    except ImportError:
        return False


def export_settings_from_config(config: dict[str, Any]) -> PlotlyExportSettings:
    block = config.get("visualization", {}).get("plotly", {})
    return PlotlyExportSettings(
        html=bool(block.get("export_html", True)),
        png=bool(block.get("export_png", True)),
        pdf=bool(block.get("export_pdf", True)),
        width=int(block.get("width", 900)),
        height=int(block.get("height", 450)),
        scale=int(block.get("scale", 2)),
    )


def save_figure(
    fig: go.Figure,
    path: Path,
    *,
    export: PlotlyExportSettings | None = None,
) -> dict[str, Path | None]:
    """Save Plotly figure as HTML and optionally PNG/PDF via Kaleido."""
    export = export or PlotlyExportSettings()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(width=export.width, height=export.height, template="plotly_white")

    written: dict[str, Path | None] = {"html": None, "png": None, "pdf": None}

    if export.html:
        html_path = path.with_suffix(".html")
        pio.write_html(fig, file=str(html_path), include_plotlyjs="cdn", auto_open=False)
        written["html"] = html_path

    static_requested = export.png or export.pdf
    if static_requested:
        if not kaleido_available():
            logger.warning(
                "Kaleido not installed — skipping PNG/PDF for %s. "
                "Install with: pip install -r requirements-figures.txt",
                path.name,
            )
        else:
            if export.png:
                png_path = path.with_suffix(".png")
                try:
                    pio.write_image(
                        fig,
                        str(png_path),
                        width=export.width,
                        height=export.height,
                        scale=export.scale,
                    )
                    written["png"] = png_path
                except OSError as exc:
                    logger.error("PNG export failed for %s: %s", path.name, exc)
            if export.pdf:
                pdf_path = path.with_suffix(".pdf")
                try:
                    pio.write_image(
                        fig,
                        str(pdf_path),
                        width=export.width,
                        height=export.height,
                        scale=export.scale,
                    )
                    written["pdf"] = pdf_path
                except OSError as exc:
                    logger.error("PDF export failed for %s: %s", path.name, exc)

    return written
