# Complete English GP project — two parts

- `Part1/` contains the English first report's chapter sources, bibliography and figures, with the table status labels corrected to English.
- `Part2/` is the standalone financial report's chapter sources, bibliography and figures, restyled to follow Part 1.
- `main.tex` builds the complete report with two Part headings, without an abstract or appendices. References from both parts are combined once at the end.
- The companion archive also contains the original Part 1 Python notebooks and `P2_PYTHON_ET_ILLUSTRATIONS/` for the finance figures.

Compile here with `latexmk -pdf main.tex`. The 2023 Cboe demonstration sample is bundled in the Part 2 Python companion folder. The French Part 1 directories remain untouched.
