"""Reproduce the three-dimensional option-surface cover illustration."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.benchmark_real import run_benchmark


def main() -> None:
    result = run_benchmark(repeats=1)
    k_grid, maturity_grid = np.meshgrid(result["k"], result["t"])
    baseline = 100 * np.sqrt(result["grids"]["SSVI"] / maturity_grid)
    corrected = 100 * np.sqrt(
        result["grids"]["SSVI + 40 inducing GP"] / maturity_grid
    )
    quotes = result["train"].iloc[::22]

    fig = plt.figure(figsize=(7.0, 5.0), dpi=160)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(k_grid[::2, ::3], maturity_grid[::2, ::3],
                    baseline[::2, ::3], color="#75aaf5", alpha=.42,
                    linewidth=0, antialiased=True)
    ax.plot_surface(k_grid[::2, ::3], maturity_grid[::2, ::3],
                    corrected[::2, ::3], color="#e47d68", alpha=.57,
                    linewidth=0, antialiased=True)
    ax.scatter(quotes.k, quotes["T"], 100 * quotes.iv_from_mid,
               color="#bd4e4e", s=8, alpha=.55)
    ax.view_init(elev=24, azim=-68)
    ax.set_box_aspect((1.5, 1, .65))
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.tick_params(labelsize=7, colors="#2a3f5f")
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    out = Path("figures/00_cover_surface.png")
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
