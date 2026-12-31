"""Generate SI Fig. S1 using XeLaTeX and Latin Modern Roman."""

from math import isnan, nan
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure


@rc_context(
    {
        "font.family": "serif",
        "font.size": 9,
        "pgf.texsystem": "xelatex",
        "pgf.rcfonts": False,
        "pgf.preamble": r"\usepackage{fontspec}\setmainfont{Latin Modern Roman}",
    }
)
def main():
    sizes = (77, 84, 91, 105)
    # Native SCF-VV10 column on page 2 of the DIET100 training-set progression report.
    seed_0 = (15.04, 12.34, 8.28, 5.31)
    seed_1 = (13.11, nan, 7.91, 5.29)

    # SI.tex has a 510 TeX pt line width and 10 pt body text.
    width = 510 / 72.27
    fig = Figure(figsize=(width, 0.6 * width), layout="constrained")
    ax = fig.subplots()
    ax.axhline(
        7.48,
        color="#777777",
        linestyle=":",
        linewidth=1,
        label="B3LYP-NL* (7.48)",
    )
    ax.axhline(
        6.54,
        color="#555555",
        linestyle="--",
        linewidth=1,
        label="B3LYP-D3(BJ) (6.54)",
    )
    ax.plot(sizes, seed_0, "o-", color="#175a9c", markersize=4, label="Seed 0")
    ax.plot(
        sizes,
        seed_1,
        "s--",
        color="#287450",
        markerfacecolor="none",
        markersize=7,
        label="Seed 1",
    )
    for values, offset, alignment, color in (
        (seed_0, 6, "bottom", "#175a9c"),
        (seed_1, -6, "top", "#287450"),
    ):
        for size, value in zip(sizes, values):
            if isnan(value):
                continue
            ax.annotate(
                f"{value:.2f}",
                (size, value),
                xytext=(0, -12 if size == 91 and alignment == "top" else offset),
                textcoords="offset points",
                ha="center",
                va=alignment,
                color=color,
            )

    ax.set(
        xticks=sizes,
        xlim=(74, 108),
        ylim=(4, 17),
        xlabel="Training molecules (real systems)",
        ylabel="DIET100 WTMAD-2 (kcal/mol)",
    )
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.savefig(
        Path(__file__).resolve().parent.parent / "diet100_scf_seeds.pdf",
        backend="pgf",
    )


if __name__ == "__main__":
    main()
