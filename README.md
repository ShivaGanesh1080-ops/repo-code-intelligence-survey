# Repository-Scale Code Intelligence Survey — Replication & Benchmark Artifacts

Companion replication package for:

> **From Vector Retrieval to Agentic Context Synthesis for Repository-Scale Code Intelligence: A Critical Survey**  
> Shiva Ganesh Akku (ORCID: [0009-0008-8711-2721](https://orcid.org/0009-0008-8711-2721), Department of Computer Science and Engineering, SR University)  
> **Zenodo Archive (`v1.0.0`):** [https://doi.org/10.5281/zenodo.24890366](https://doi.org/10.5281/zenodo.24890366) (Concept DOI: [10.5281/zenodo.24890365](https://doi.org/10.5281/zenodo.24890365))

## Directory Structure

- `eisej/` — Submission-ready **e-Informatica Software Engineering Journal (EISEJ)** manuscript package:
  - `eisej/eisej_main.tex`, `eisej/eisej_main.pdf` — EISEJ 2026 formatted critical survey manuscript
  - `eisej/references.bib` — Primary-source-verified BibTeX bibliography (99 entries, 90 with verified DOIs)
  - `eisej/einformatica.cls`, `eisej/IEEEtran_for_EI.bst`, `eisej/EISEJ_logo.png`, `eisej/ORCID.pdf`, `eisej/by.pdf` — Official EISEJ class and template assets
  - `eisej/figures/` — Vector PDF plots referenced by `eisej_main.tex`
- `eisej_submission_source.zip` — Clean EISEJ LaTeX source archive ready for upload alongside `eisej/eisej_main.pdf`
- `main.tex`, `references.bib` — Earlier two-column IEEEtran draft
- `scripts/run_benchmarks.py` — Deterministic script that:
  1. Verifies all 5M-LOC analytical vector/graph memory sizing equations;
  2. Performs an AST and static call-site audit across 942 multi-file Python modules (`stdlib` + `matplotlib`, 471,839 LOC, 23,169 functions);
  3. Benchmarks two-stage Matryoshka Representation Learning (MRL) prefix filtering vs. exact 1536-D cosine search in NumPy;
  4. Exports `results/benchmark_results.json` and vector figures under `figures/`.
- `results/benchmark_results.json` — Exact serialized outputs consumed in the manuscript
- `figures/` — Generated PDF figures (`fig2_oracle_gap.pdf`, `fig3_structural_audit.pdf`, `fig4_vector_scaling.pdf`)

## Reproducing Measurements & Compiling PDF

```powershell
# Reproduce empirical audit JSON and PDF figures (timings vary slightly by CPU)
python scripts/run_benchmarks.py

# Build EISEJ submission PDF (requires LuaLaTeX + BibTeX)
Set-Location eisej
lualatex -interaction=nonstopmode eisej_main.tex
bibtex eisej_main
lualatex -interaction=nonstopmode eisej_main.tex
lualatex -interaction=nonstopmode eisej_main.tex
```

## License

- **Source Code & Scripts (`scripts/`):** Licensed under the [MIT License](LICENSE).
- **Benchmark Outputs, Figures & Manuscript Materials (`results/`, `figures/`, `eisej/`):** Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
