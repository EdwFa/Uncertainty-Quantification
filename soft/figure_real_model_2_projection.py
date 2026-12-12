#!/usr/bin/env python3
"""Figure: share of 'compliant' verdicts versus test-set size, simulation and three real models.

Data: soft/article_uncertainty_results/joint_power.csv (simulation, calibrated system) and
soft/article_uncertainty_results/real_model_2/real_model2_projection.csv (real models,
post hoc plug-in resampling of REAL-MODEL-2026-02). Run from the repository root:

  python3 soft/figure_real_model_2_projection.py
"""

from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "soft" / "article_uncertainty_results"
OUT = RESULTS / "real_model_2" / "figure_real_model2_projection.png"

BLUE = "#2A78D6"      # the calibrated system of the simulation, as in the sample-size figure of the manuscript
SERIES = [             # key, label, colour, marker, horizontal offset of the points, y of the end label
    ("chex", "модель 1", "#00796B", "D", -55, 0.838),
    ("mimic_ch", "модель 2", "#7B4EA3", "s", 0, 0.330),
    ("mimic_nb", "модель 3", "#37474F", "^", 55, 0.905),
]
ACTUAL_N = 1017


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def comma(value: float, _pos=None) -> str:
    return f"{value:.1f}".replace(".", ",")


def draw():
    sim = read_rows(RESULTS / "joint_power.csv")
    real = read_rows(RESULTS / "real_model_2" / "real_model2_projection.csv")
    fig, ax = plt.subplots(figsize=(4.3, 3.0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E3E3E3", linewidth=0.8)
    ax.axhline(0.80, color="#6B6B6B", linestyle=(0, (6, 3)), linewidth=1.0, zorder=1)
    ax.text(1110, 0.815, "уровень 0,80", ha="left", va="bottom", color="#6B6B6B", fontsize=plt.rcParams["legend.fontsize"])
    ax.axvline(ACTUAL_N, color="#9A9A9A", linestyle=(0, (1, 2)), linewidth=1.0, zorder=1)
    ax.text(ACTUAL_N, 1.065, f"объём в эксперименте 2: {ACTUAL_N}", ha="center", va="bottom", color="#6B6B6B",
            fontsize=plt.rcParams["legend.fontsize"], clip_on=False)

    xs = [int(r["n_test"]) for r in sim]
    ys = [float(r["pass_probability"]) for r in sim]
    se = [math.sqrt(p * (1 - p) / int(r["n_replications"])) for p, r in zip(ys, sim)]
    ax.errorbar(xs, ys, yerr=se, color=BLUE, linewidth=2.0, marker="o", markersize=6.5, markeredgecolor="white",
                markeredgewidth=0.9, capsize=3, capthick=1.2, elinewidth=1.2, zorder=3)
    ax.text(4800 + 130, 1.02, "имитационное\nисследование", color="#1F5FAE", ha="left", va="center", linespacing=1.1)

    for key, label, colour, marker, dx, y_label in SERIES:
        rows = [r for r in real if r["model"] == key]
        x = [int(r["n_test"]) + dx for r in rows]
        y = [float(r["pass_share"]) for r in rows]
        e = [float(r["pass_mcse"]) for r in rows]
        ax.errorbar(x, y, yerr=e, color=colour, linewidth=1.4, marker=marker, markersize=5.5, markeredgecolor="white",
                    markeredgewidth=0.7, capsize=2.5, capthick=1.0, elinewidth=1.0, zorder=4)
        ax.text(4800 + 130, y_label, label, color=colour, ha="left", va="center")

    ax.set_xticks([600, 1200, 2400, 4800])
    ax.set_xlim(330, 5000)
    ax.set_ylim(-0.03, 1.04)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.yaxis.set_major_formatter(FuncFormatter(comma))
    ax.set_xlabel("Объём тестовой выборки, наблюдений")
    ax.set_ylabel("Доля итогов «соответствует»")
    return fig


def main() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
    })
    fig = draw()
    fig.savefig(OUT)
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
