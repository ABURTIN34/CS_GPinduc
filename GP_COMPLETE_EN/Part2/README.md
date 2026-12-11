# Part 2 — Gaussian processes for implied-volatility surfaces

Standalone English LaTeX report styled after the unchanged Part 1. The seven finance chapters and their proofs are in `chapters/`; the cover reuses the Part 1 logo and a Python-generated three-dimensional option surface. The literature overview cites only work available by March 2025. The Part 1 research predates this financial extension.

Keep this folder beside `P2_PYTHON_ET_ILLUSTRATIONS`. From the Python folder, install `requirements.txt` and run `python3 build_notebooks.py`, `python3 build_real_notebook.py`, `python3 build_cover.py`, then `python3 sync_figures.py`. Compile this report with `latexmk -pdf main.tex`. The 2023 public Cboe demonstration sample is bundled with the Python code. Timings are illustrative for one machine and one snapshot.
