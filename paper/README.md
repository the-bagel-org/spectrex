# Spectrex Paper

Methods paper in A&A format (class `aa.cls` v9.3, bundled; the paper folder is standalone).

Drafting aids: `\todo{}` (red) and `\prelim{}` (blue) are shown while `\drafttrue` in `macros.tex`; set `\draftfalse` for submission. `\figplaceholder` draws a box for figures not yet produced.

## Layout

| File | Content |
|------|---------|
| `main.tex` | Title, authors, structured abstract, section includes |
| `macros.tex` | Packages, notation, drafting macros |
| `sections/01..08_*.tex` | Introduction, Method, Simulations, Results, Baselines, Real data, Limitations, Conclusions |
| `sections/A_appendix.tex` | Appendix |
| `references.bib` | Seeded from the old NeurIPS draft; **verify entries before use** |
| `figures/` | Paper figures; written by the notebooks, never edited by hand |

## Evidence plan (drives notebook updates)

Priority order: what a reader needs to be convinced.

1. **Recovery vs source density** (Sect. 4.1): extend `analysis_recovery_characterisation`; joint solver vs baselines; several noise realisations.
2. **Faint/bright pair test** (4.3): new notebook; flux ratio × separation grid.
3. **Runtime and memory scaling** (4.4): extend `comparison_computational` to a full 2048x2048 detector; compact vs CSR operator.
4. **Baselines** (Sect. 5), see below.
5. **Robustness** (4.5): lambda sweep, catalogue errors (missing, spurious, offset), PSF mismatch.
6. **Strip chunking test** (Sect. 7): demonstrates the out-of-memory solution.
7. **Real data** (Sect. 6): JWST/NIRISS and Euclid, ongoing.

## Baselines

| Baseline | Isolates | Effort |
|----------|----------|--------|
| Same operator, unregularised LSQR and ridge | value of group sparsity | done in notebooks |
| Per-source optimal extraction without deblending (aXe/grizli style) | cost of ignoring contamination | implement, small |
| Iterative contamination subtraction (grizli style) | joint vs sequential | implement, medium |
| CSR sparse matrix operator | memory/time gain of the compact operator | done in notebooks |
| LINEAR (Ryan et al. 2018) | published joint method | only if code runs on our data |

The first two external baselines are the essential ones: reviewers will ask whether the joint solve beats the standard practice.

## Open items

- Notebooks currently write figures to `notebooks/figures/`; decide on a script per figure that writes to `paper/figures/`.
- Numbers in the abstract and text must come from final runs, not the development log.
