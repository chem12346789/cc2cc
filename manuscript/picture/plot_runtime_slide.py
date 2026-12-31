"""Generate matched gpu4pyscf 1.9.3 only_dfj=True 3D diamondoid alkane + UPU23-2p figure for slide 12 (HKQAI A100-40GB)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
OUT_PNG = REPO_ROOT / "silder" / "runtime_scaling_slide.png"

C_TEAL = "#0E7470"
C_CYAN = "#2EB3CC"
C_RED = "#C53030"
C_NAVY = "#0F172A"
C_SLATE = "#64748B"
C_GRID = "#E2E8F0"


def fmt_plain(val: float, _pos: int | None = None) -> str:
    if val >= 1:
        return f"{val:.0f}" if abs(val - round(val)) < 1e-6 else f"{val:g}"
    return f"{val:g}"


def main() -> None:
    cc_3d = json.loads((HERE / "results_cycle1_3d_hkqai_cc2cc.json").read_text(encoding="utf-8"))["results"]
    sk_3d = json.loads((HERE / "results_cycle1_3d_hkqai_skala.json").read_text(encoding="utf-8"))["results"]
    by = {(r["mol_name"], r["method"]): r for r in cc_3d + sk_3d}

    # Add UPU23-2p (3112 nao, only_dfj=True) from the matched HKQAI runs
    cx_old = json.loads((HERE / "results_cycle1_hkqai_only_dfj.json").read_text(encoding="utf-8"))["results"]
    b3_old = json.loads((HERE / "results_cycle1_hkqai_b3lyp_only_dfj.json").read_text(encoding="utf-8"))["results"]
    sk_old = json.loads((HERE / "results_cycle1_hkqai_skala.json").read_text(encoding="utf-8"))["results"]
    for r in cx_old + b3_old + sk_old:
        if r["mol_name"] == "UPU23-2p":
            by[("UPU23-2p", r["method"])] = r

    order_3d = [
        "C2H6",
        "C5H12",
        "C10H16",
        "C12H20",
        "C20H28",
        "C26H30",
        "C35H36",
        "C63H60",
        "C88H72",
        "C134H92",
    ]

    def series(method: str) -> tuple[list[int], list[float]]:
        xs: list[int] = []
        ys: list[float] = []
        for name in order_3d:
            rec = by.get((name, method))
            if rec is not None and not rec.get("error"):
                xs.append(int(rec["nao"]))
                ys.append(float(rec["t_cycle1_s"]))
        return xs, ys

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.9,
            "axes.titlesize": 8.6,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.9,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 6.4,
            "xtick.color": C_SLATE,
            "ytick.color": C_SLATE,
            "text.color": C_NAVY,
        }
    )

    fig = plt.figure(figsize=(7.6, 5.85), dpi=300, facecolor="white")
    outer = GridSpec(2, 1, height_ratios=[1.20, 1.0], hspace=0.41, figure=fig)
    ax_top = fig.add_subplot(outer[0])
    bot_gs = outer[1].subgridspec(1, 2, width_ratios=[2.70, 1.30], wspace=0.22)
    ax_b1 = fig.add_subplot(bot_gs[0])
    ax_b2 = fig.add_subplot(bot_gs[1])

    # ------------------------------------------------------------------
    # Top panel (a): First-cycle total wall time on 3D alkanes + UPU23-2p
    # ------------------------------------------------------------------
    line_specs = [
        ("cubexc_nwchem", "CubeXC (nw, fp64, 15 GB)", C_TEAL, "o", "-", 2.45, 5.0, 7),
        ("skala-1.1", "Skala-1.1 (fp32, DF-J, 15 GB*)", C_RED, "D", "-", 1.85, 4.3, 6),
        ("b3lyp-vv10", "B3LYP-VV10 (only_dfj)", C_CYAN, "^", "-", 1.60, 4.2, 4),
        ("b3lyp", "B3LYP (only_dfj)", C_SLATE, "s", "-", 1.40, 3.8, 3),
    ]
    for method, label, color, marker, ls, lw, ms, z in line_specs:
        xs, ys = series(method)
        ax_top.plot(
            xs,
            ys,
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=lw,
            markersize=ms,
            markerfacecolor=color,
            markeredgewidth=0.9,
            label=label,
            zorder=z,
        )
        # Overlay UPU23-2p (3112 nao) as white-edged star marker
        upu = by[("UPU23-2p", method)]
        ax_top.plot(
            [int(upu["nao"])],
            [float(upu["t_cycle1_s"])],
            color=color,
            marker="*",
            markersize=8.2,
            markerfacecolor=color,
            markeredgecolor="white",
            markeredgewidth=0.55,
            linestyle="None",
            zorder=z + 2,
        )

    # Subtle vertical band marking UPU23-2p (3112 nao, QZVPD anion)
    ax_top.axvline(3112, color="#94A3B8", ls=":", lw=0.85, alpha=0.65, zorder=1)
    ax_top.text(3112, 0.34, "UPU23-2p\n(3112, ★)", fontsize=5.5, color=C_SLATE, ha="center", va="bottom")

    # Faint vertical line marking Skala-1.1 OOM at 10398 nao
    ax_top.axvline(10398, color="#FECACA", ls=":", lw=1.0, alpha=0.85, zorder=1)
    ax_top.annotate(
        "Skala OOM\n(10398, >39 GiB)",
        xy=(10398, 920),
        xytext=(9250, 1380),
        fontsize=5.4,
        color=C_RED,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="#FEE2E2", ec=C_RED, lw=0.65, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8, shrinkB=2),
        zorder=8,
    )

    # Callout: 7176 nao CubeXC vs Skala
    cx_7176 = by[("C88H72", "cubexc_nwchem")]["t_cycle1_s"]
    sk_7176 = by[("C88H72", "skala-1.1")]["t_cycle1_s"]
    cx_7176_xc = by[("C88H72", "cubexc_nwchem")]["t_xc_s"]
    sk_7176_xc = by[("C88H72", "skala-1.1")]["t_xc_s"]
    ax_top.annotate(
        f"7176 nao: {cx_7176:.1f} vs. {sk_7176:.1f} s\nXC {cx_7176_xc:.1f} vs. {sk_7176_xc:.1f} s ({sk_7176_xc / cx_7176_xc:.2f}×)",
        xy=(7176, cx_7176),
        xytext=(2450, 310),
        fontsize=5.5,
        color=C_TEAL,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.19", fc="#E6F5F4", ec=C_TEAL, lw=0.7, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, shrinkB=4, connectionstyle="arc3,rad=-0.10"),
        zorder=8,
    )

    # Callout: 10398 nao CubeXC
    cx_10398 = by[("C134H92", "cubexc_nwchem")]["t_cycle1_s"]
    ax_top.annotate(
        f"10398 nao: {cx_10398:.1f} s\n(19.4 GB, 2.1 GB RSS)",
        xy=(10398, cx_10398),
        xytext=(4950, 1210),
        fontsize=5.5,
        color=C_TEAL,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="#E6F5F4", ec=C_TEAL, lw=0.7, alpha=0.96),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, shrinkB=4, connectionstyle="arc3,rad=0.06"),
        zorder=8,
    )

    ax_top.set_xscale("log")
    ax_top.set_yscale("log")
    ax_top.set_title("(a) First-Cycle Wall Time from dm0 (3D Alkanes 294–10398 nao, A100-40GB, only_dfj=True)", loc="left", color=C_NAVY, pad=6)
    ax_top.set_xlabel("Number of AOs (nao)")
    ax_top.set_ylabel("1st-cycle wall time (s)")
    xticks = [294, 645, 1050, 1980, 3075, 5391, 7176, 10398]
    ax_top.set_xticks(xticks)
    ax_top.set_xticklabels([str(n) for n in xticks], fontsize=6.8)
    ax_top.xaxis.set_minor_formatter(mticker.NullFormatter())
    yticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
    ax_top.set_yticks(yticks)
    ax_top.set_yticklabels([fmt_plain(y) for y in yticks], fontsize=7.0)
    ax_top.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax_top.set_xlim(255, 12600)
    ax_top.set_ylim(0.30, 2050)
    ax_top.grid(True, which="major", color=C_GRID, linewidth=0.7, linestyle="--", alpha=0.9)
    ax_top.legend(
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DCE6F1",
        columnspacing=0.85,
        handletextpad=0.45,
        borderpad=0.28,
    )

    # ------------------------------------------------------------------
    # Bottom panel (b): 1st-cycle XC (+VV10) vs. JK (DF-J + 4c-K) breakdown
    # ------------------------------------------------------------------
    colors = {
        "b3lyp-vv10": (C_CYAN, "#BFEAF2"),
        "skala-1.1": (C_RED, "#F6C7C7"),
        "cubexc_nwchem": (C_TEAL, "#B6DDD9"),
    }
    short_lbl = {
        "b3lyp-vv10": "B3",
        "skala-1.1": "Sk",
        "cubexc_nwchem": "CX",
    }
    methods_b = ("b3lyp-vv10", "skala-1.1", "cubexc_nwchem")
    bar_w = 0.24
    offsets = np.array([-1.0, 0.0, 1.0]) * (bar_w * 1.12)

    def draw_group(ax: plt.Axes, groups: list[tuple[str, str]], ylim: float) -> None:
        centers = np.arange(len(groups), dtype=float)
        for gi, (mname, _glbl) in enumerate(groups):
            for method, dx in zip(methods_b, offsets):
                rec = by[(mname, method)]
                x = centers[gi] + dx
                xc_col, jk_col = colors[method]
                ax.text(x, -ylim * 0.030, short_lbl[method], ha="center", va="top", fontsize=6.0, fontweight="bold", color=xc_col)
                if rec.get("error"):
                    ax.bar(x, 68, width=bar_w, color="#FEE2E2", edgecolor=C_RED, linewidth=0.8, hatch="xx", zorder=3)
                    ax.text(x, 86, "OOM\n>39G", ha="center", va="bottom", fontsize=5.3, fontweight="bold", color=C_RED, linespacing=1.0)
                    continue
                xc = float(rec["t_xc_s"])
                jk = float(rec["t_jk_s"])
                tot = xc + jk
                ax.bar(x, xc, width=bar_w, color=xc_col, edgecolor=xc_col, linewidth=0.7, zorder=3)
                ax.bar(x, jk, bottom=xc, width=bar_w, color=jk_col, edgecolor=xc_col, linewidth=0.7, hatch="///", zorder=3)
                ax.text(x, tot + ylim * 0.017, f"{tot:.1f}", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=xc_col)
        ax.set_xticks(centers)
        ax.set_xticklabels([glbl for _, glbl in groups], fontsize=7.0, color=C_NAVY)
        ax.tick_params(axis="x", pad=11)
        ax.set_ylim(0, ylim)
        ax.set_xlim(-0.52, len(groups) - 0.48)
        ax.grid(True, axis="y", color=C_GRID, linewidth=0.7, linestyle="--", alpha=0.9, zorder=0)

    draw_group(
        ax_b1,
        [
            ("UPU23-2p", "UPU23-2p\n(3112, QZVPD)"),
            ("C63H60", "C63H60\n(5391 nao)"),
            ("C88H72", "C88H72\n(7176 nao)"),
        ],
        ylim=395.0,
    )
    ax_b1.set_ylabel("1st-cycle XC + JK (s)")
    ax_b1.set_title("(b) First-Cycle Breakdown: XC (+VV10) vs. JK (DF-J + 4c-K)", loc="left", color=C_NAVY, pad=6)

    draw_group(ax_b2, [("C134H92", "C134H92\n(10398 nao)")], ylim=865.0)
    ax_b2.set_title("10398 nao scale", loc="center", color=C_SLATE, fontsize=7.8, pad=6)

    cx_10k_jk_pct = 100.0 * by[("C134H92", "cubexc_nwchem")]["t_jk_s"] / by[("C134H92", "cubexc_nwchem")]["t_cycle1_s"]
    ax_b2.text(
        offsets[2],
        280,
        f"JK\n{cx_10k_jk_pct:.1f}%",
        ha="center",
        va="center",
        fontsize=5.2,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=C_TEAL, lw=0.55, alpha=0.92),
        zorder=7,
    )

    legend_handles = [
        Patch(facecolor=C_CYAN, edgecolor=C_CYAN, label="B3: B3LYP-VV10"),
        Patch(facecolor=C_RED, edgecolor=C_RED, label="Sk: Skala-1.1 (DF-J)"),
        Patch(facecolor=C_TEAL, edgecolor=C_TEAL, label="CX: CubeXC (nw)"),
        Patch(facecolor="#475569", edgecolor="#475569", label="Solid: XC (+VV10)"),
        Patch(facecolor="#E2E8F0", edgecolor="#475569", hatch="///", label="Hatched: JK (DF-J + 4c-K)"),
    ]
    ax_b1.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#DCE6F1",
        columnspacing=0.80,
        handletextpad=0.45,
        borderpad=0.28,
        fontsize=5.9,
    )

    fig.subplots_adjust(left=0.095, right=0.985, top=0.945, bottom=0.105)
    fig.savefig(OUT_PNG, dpi=300, facecolor="white")
    print(f"SAVED {OUT_PNG}")


if __name__ == "__main__":
    main()
