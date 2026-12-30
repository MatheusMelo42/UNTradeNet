---
name: lmu-econ-thesis
description: LMU Munich Economics thesis rules (Chair of International Economics) for Matheus's bachelor thesis. Use whenever planning, structuring, drafting, formatting, citing or reviewing any part of the thesis, even if the rules are not mentioned.
---

# LMU Economics thesis conventions

Sources: the chair's "Guidelines for Writing a Seminar, Bachelor or Master Thesis", its "Bachelor's Thesis Suggested Outlines", and the ISC title page sample. If the supervisor says otherwise, the supervisor wins; record it here.

The `tcs_thesis_template` (Theoretical Computer Science chair) is not the standard. Its Letter paper, 1-inch margins, single spacing, `language-dt.bst` and `\nocite{*}` conflict with the economics rules.

## Formalities
- Order: title page, table of contents, lists of figures, tables, symbols/abbreviations, main text, appendix, bibliography. Declaration of authorship on the final page.
- Title identical to the examination office's topic confirmation.
- TOC includes the lists and the bibliography. Title page unnumbered; front matter Roman; Arabic from the first text page to the last page.
- Main text (without figures, tables, bibliography, appendices), spaces included, +/-10%: 80,000 characters under PStO 2024/2025 (10 weeks); 70,000 under older PStO (8 weeks). Confirm which applies.
- Justified; 2.5 cm left and right; one-half spacing; 12 pt Times (or 11 pt Arial); identical throughout. Strong deviations are not accepted.
- Equations typed, never screenshots. Define every variable and index; use math mode in running text too.
- Figures and tables numbered and labelled ("Fig. 1: ...", "Tab. 2: ..."), good quality, replicated rather than screenshotted when feasible, sourced when borrowed.
- Appendix content is announced in the main text.
- Abbreviations sparingly; technical ones go in a list between TOC and main text.

## Structure (empirical thesis)
1. Introduction: context, motivation, explicit research question, literature summary with mechanisms, outline of the study. It summarises the whole thesis.
2. Literature review: broad literature, then the closest papers in detail.
3. Empirical study: strategy (the challenge and how it is tackled); data (source, disaggregation, key variables); results (graphs and tables).
4. Discussion: interpretation, link to literature, limitations, extensions.
5. Optional appendix.

A literature-review thesis instead uses: introduction, one section per core paper (2-3), discussion with analytical subsection titles.

## Citation (Harvard)
- In the sentence: Melitz (2003) develops ... (`\citet`). Otherwise at the end: (Levinsohn and Petrin 2003) (`\citep`).
- Three or more authors: first author "et al.".
- Direct quotes are exceptional, exact, in quotation marks; omissions [...], additions in [ ].
- Indirect citations are rewritten in own words. Swapping words in copied sentences counts as copying and the thesis is graded insufficient.
- Every borrowed idea, table and figure is cited and traceable to the original.
- Bibliography alphabetical by first author; all cited works and only those.
- Required fields. Book: author/editor, year, title, edition, place. Article: author, year, title, journal, volume, pages. Handbook chapter: author, year, title, editors, book title, place, pages. Online: author, title, URL, access date.

## Writing and content
- One idea per paragraph: topic sentence, support, closing or transition. If a paragraph cannot be summarised in one sentence, it is probably too long.
- Short, clear, neutral, precise. "Higher tariffs" and "a greater increase in tariffs" are different claims.
- No unsupported opinion ("it is common knowledge that ...").
- Empirical methods: explain the assumptions and the intuition in this setting, not only the method's name.
- Theory: basic setup, main predictions, mechanisms.
- Critique: say why a problem (omitted variables, external validity) arises here.
- Summaries are narratives, not lists of results.

## Before handing over any section
Run `python3 check_thesis.py 70000` (or 80000) in `thesis/`, then read the section against the lists above.
