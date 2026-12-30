---
name: thesis-latex
description: Writing, compiling and debugging the LaTeX of Matheus's thesis, including Overleaf sync, natbib citations, tables, figures and equations. Use for any .tex or .bib work, compile errors, Overleaf questions, or moving pipeline results into the thesis.
---

# Thesis LaTeX

## Project (`UNTradeNet/thesis/`)
`main.tex` (order only), `settings.tex` (packages and thesis data), `frontmatter/`, `chapters/`, `backmatter/`, `figures/`, `tables/`, `references.bib`, `lmuecon.bst`, `check_thesis.py`.

The toolchain is pdfLaTeX + natbib + BibTeX. Do not switch to biblatex without being asked: `lmuecon.bst` reproduces the chair's reference format.

## Compile
`latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`, clean with `latexmk -c`. On errors read the first `!` line in `main.log`. After compiling, check for "undefined" citations or references and overfull boxes, then look at the pages.

## Writing rules
- One sentence per source line, so git diffs stay readable.
- Citations: `\citet{key}` in the sentence, `\citep{key}` at the end, `\citep[p.~5]{key}` for pages. Never type author names and years by hand.
- Never invent a BibTeX entry or field. Verify against the publisher page or DOI; mark unverified entries with a comment. `@online`-type sources use `@misc` with `url` and `urldate`.
- `\label` every section, figure, table and equation (`sec:`, `fig:`, `tab:`, `eq:`) and refer with `\ref`/`\eqref`.
- Figures: copy the PDF export from `../reports/figures/` into `figures/` (Overleaf cannot see outside `thesis/`).
- Tables: generate from pipeline output into `tables/` and `\input` them. Never retype numbers. `booktabs`, no vertical rules; wide tables in `landscape`.
- Notation: define each symbol at first use, one meaning per symbol.
- Results drift: before writing a number, open the current output file and the config that produced it. Older reports may be stale.

## Overleaf
- Without a paid plan: zip the contents of `thesis/`, then New Project, Upload Project. Set main document `main.tex`, compiler pdfLaTeX. Edit in one place at a time.
- With premium (Git integration): create a Git token in Account Settings, clone `https://git.overleaf.com/<project-id>` into a separate folder, `git pull` before editing and push after. Keep the token out of files, chat and the repo.
- GitHub sync is the other premium route.
- Community Overleaf MCP servers exist. They are third-party and need the token, so plain git is preferred. Do not install one without asking.
