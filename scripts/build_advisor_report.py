#!/usr/bin/env python
"""Build TCC-style preliminary advisor report (Markdown + PDF)."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.reporting.advisor_report import write_report  # noqa: E402


def _run_refresh_figures() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_eda.py")],
        cwd=ROOT,
        check=False,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "run_eda_extended.py")],
        cwd=ROOT,
        check=False,
    )


def _pandoc_html(md_path: Path, html_path: Path, bib_path: Path) -> bool:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        return False
    css_path = md_path.parent / "advisor_report.css"
    cmd = [
        pandoc,
        str(md_path),
        "-o",
        str(html_path),
        "--standalone",
        "--citeproc",
        f"--bibliography={bib_path}",
        f"--resource-path={md_path.parent}",
        "-V",
        "margin-left=2.5cm",
    ]
    if css_path.is_file():
        cmd.extend(["--css", str(css_path)])
    try:
        subprocess.run(cmd, cwd=md_path.parent, check=True)
        return True
    except subprocess.CalledProcessError:
        return False


def _html_to_pdf(html_path: Path, pdf_path: Path) -> bool:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Install playwright for PDF: pip install playwright && python -m playwright install chromium")
        return False
    uri = html_path.resolve().as_uri()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(uri, wait_until="networkidle")
            page.pdf(
                path=str(pdf_path),
                format="A4",
                margin={"top": "20mm", "bottom": "20mm", "left": "20mm", "right": "20mm"},
                print_background=True,
            )
            browser.close()
        print(f"PDF written: {pdf_path}")
        return True
    except Exception as exc:
        print(f"Playwright PDF failed: {exc}")
        return False


def _pandoc_pdf(md_path: Path, pdf_path: Path, bib_path: Path) -> bool:
    pandoc = shutil.which("pandoc")
    if not pandoc:
        print("Pandoc not found on PATH. Install Pandoc to generate PDF.")
        print(f"Markdown report written: {md_path}")
        return False
    html_path = md_path.with_suffix(".html")
    if _pandoc_html(md_path, html_path, bib_path):
        if _html_to_pdf(html_path, pdf_path):
            return True
    cmd = [
        pandoc,
        str(md_path),
        "-o",
        str(pdf_path),
        f"--resource-path={md_path.parent}",
        "--citeproc",
        f"--bibliography={bib_path}",
        "-V",
        "geometry:margin=2.5cm",
        "-V",
        "fontsize=12pt",
        "--pdf-engine=xelatex",
    ]
    try:
        subprocess.run(cmd, cwd=md_path.parent, check=True)
        print(f"PDF written: {pdf_path}")
        return True
    except subprocess.CalledProcessError:
        print("LaTeX PDF engine unavailable. Open reports/preliminary_advisor_report.html in a browser and Print to PDF.")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Build preliminary advisor report")
    parser.add_argument("--author", default="Matheus Melo")
    parser.add_argument("--institution", default="[Institution]")
    parser.add_argument("--refresh-figures", action="store_true", help="Run EDA scripts for figures")
    parser.add_argument("--no-pdf", action="store_true", help="Skip Pandoc PDF step")
    args = parser.parse_args()

    reports = ROOT / "reports"
    md_path = reports / "preliminary_advisor_report.md"
    pdf_path = reports / "preliminary_advisor_report.pdf"
    bib_path = reports / "references.bib"

    if args.refresh_figures:
        _run_refresh_figures()

    write_report(md_path, author=args.author, institution=args.institution)
    print(f"Markdown written: {md_path}")

    if not args.no_pdf:
        _pandoc_pdf(md_path, pdf_path, bib_path)


if __name__ == "__main__":
    main()
