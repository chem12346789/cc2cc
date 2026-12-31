"""Render a 4-panel 3D ball-and-stick strip of the benchmark molecules."""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np

R_CC = 1.54
R_CH = 1.09
LATTICE_A = 4.0 * R_CC / math.sqrt(3.0)
DIRS_A = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
DIRS_B = ((-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1))

COV_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "P": 1.07}
ATOM_COLORS = {
    "C": ("#4a5568", "#1e293b", "#94a3b8"),
    "H": ("#e5eaf0", "#64748b", "#ffffff"),
    "O": ("#dc2626", "#7f1d1d", "#fca5a5"),
    "N": ("#2563eb", "#1e3a8a", "#93c5fd"),
    "P": ("#ea580c", "#7c2d12", "#fdba74"),
}
ATOM_RADII = {"C": 0.42, "H": 0.25, "O": 0.40, "N": 0.40, "P": 0.50}

DIAMONDOID_SPECS = (
    ("C10H16", (2.0, 0.0, 0.0), 3.0, 10, 16, "C$_{10}$H$_{16}$ (26 atoms, 1050 nao)\n3D diamondoid", 1.0),
    ("C35H36", (0.0, 0.0, 0.0), 8.0, 35, 36, "C$_{35}$H$_{36}$ (71 atoms, 3075 nao)\nmatches UPU23-2p", 0.96),
    ("C134H92", (1.0, 1.0, 0.0), 33.0, 134, 92, "C$_{134}$H$_{92}$ (226 atoms, 10398 nao)\nlargest (def2-QZVP)", 0.86),
)


def _neighbors(p: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    dirs = DIRS_A if (p[0] & 1) == 0 else DIRS_B
    return [(p[0] + dx, p[1] + dy, p[2] + dz) for dx, dy, dz in dirs]


def _to_ang(p: tuple[int, int, int]) -> tuple[float, float, float]:
    s = LATTICE_A / 4.0
    return (p[0] * s, p[1] * s, p[2] * s)


def _diamond_sites(radius: int = 16) -> list[tuple[int, int, int]]:
    sites = []
    for x in range(-radius, radius + 1):
        for y in range(-radius, radius + 1):
            for z in range(-radius, radius + 1):
                if (x & 1) == (y & 1) == (z & 1):
                    s = (x + y + z) % 4
                    if ((x & 1) == 0 and s == 0) or ((x & 1) == 1 and s == 3):
                        sites.append((x, y, z))
    return sites


_SITES = _diamond_sites(16)


def make_diamondoid(
    name: str, center: tuple[float, float, float], r2: float, exp_nc: int, exp_nh: int
) -> tuple[list[str], np.ndarray]:
    lattice = {
        p
        for p in _SITES
        if (p[0] - center[0]) ** 2 + (p[1] - center[1]) ** 2 + (p[2] - center[2]) ** 2 <= r2 + 1e-6
    }
    changed = True
    while changed:
        changed = False
        cand: dict[tuple[int, int, int], int] = {}
        for p in lattice:
            for q in _neighbors(p):
                if q not in lattice:
                    cand[q] = cand.get(q, 0) + 1
        for q, cnt in cand.items():
            if cnt >= 2:
                lattice.add(q)
                changed = True

    syms: list[str] = []
    coords: list[tuple[float, float, float]] = []
    for p in sorted(lattice):
        syms.append("C")
        coords.append(_to_ang(p))
    for p in sorted(lattice):
        pc = _to_ang(p)
        for q in _neighbors(p):
            if q not in lattice:
                qc = _to_ang(q)
                ux, uy, uz = (qc[i] - pc[i] for i in range(3))
                d = math.sqrt(ux * ux + uy * uy + uz * uz)
                syms.append("H")
                coords.append((pc[0] + R_CH * ux / d, pc[1] + R_CH * uy / d, pc[2] + R_CH * uz / d))

    assert syms.count("C") == exp_nc and syms.count("H") == exp_nh, name
    return syms, np.asarray(coords, dtype=np.float64)


def load_upu23_2p() -> tuple[list[str], np.ndarray]:
    with contextlib.redirect_stdout(sys.stderr):
        from cc2cc.utils.mol import gen_mole

        mol = gen_mole("UPU23-2p", "def2-QZVPD", dataset_name="gmtkn-diet100-def2")
    syms = [mol.atom_symbol(i) for i in range(mol.natm)]
    coords = np.asarray(mol.atom_coords(unit="Angstrom"), dtype=np.float64)
    return syms, coords


def orient_pca(coords: np.ndarray, rx_deg: float = 18.0, ry_deg: float = 22.0) -> np.ndarray:
    centered = coords - coords.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    basis = vt.T
    if np.linalg.det(basis) < 0:
        basis[:, 2] *= -1.0
    p = centered @ basis
    rx, ry = math.radians(rx_deg), math.radians(ry_deg)
    rot_x = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(rx), -math.sin(rx)], [0.0, math.sin(rx), math.cos(rx)]])
    rot_y = np.array([[math.cos(ry), 0.0, math.sin(ry)], [0.0, 1.0, 0.0], [-math.sin(ry), 0.0, math.cos(ry)]])
    return p @ rot_x.T @ rot_y.T


def find_bonds(syms: list[str], coords: np.ndarray) -> list[tuple[int, int]]:
    n = len(syms)
    bonds = []
    for i in range(n):
        ri = COV_RADII[syms[i]]
        for j in range(i + 1, n):
            d = float(np.linalg.norm(coords[i] - coords[j]))
            if 0.4 < d < 1.25 * (ri + COV_RADII[syms[j]]):
                bonds.append((i, j))
    return bonds


def blend_hex(c1: str, c2: str, t: float) -> str:
    t = max(0.0, min(1.0, t))
    rgb1 = tuple(int(c1[k : k + 2], 16) for k in (1, 3, 5))
    rgb2 = tuple(int(c2[k : k + 2], 16) for k in (1, 3, 5))
    out = tuple(int(round(a * (1.0 - t) + b * t)) for a, b in zip(rgb1, rgb2))
    return f"#{out[0]:02x}{out[1]:02x}{out[2]:02x}"


def draw_molecule(ax, syms: list[str], coords: np.ndarray, scale: float, caption: str) -> None:
    pos = orient_pca(coords)
    bonds = find_bonds(syms, pos)
    max_xy = float(max(np.ptp(pos[:, 0]), np.ptp(pos[:, 1]), 1e-6))
    half_span = 0.57 * max_xy
    z_min, z_max = float(pos[:, 2].min()), float(pos[:, 2].max())
    z_span = max(z_max - z_min, 1e-6)

    # Fit bond width and sphere radius cleanly in data units for compact and huge cages.
    base_rad = max_xy * 0.048 * scale
    bond_lw = 1.65 * scale if len(syms) < 100 else 0.92 * scale
    rim_lw = 0.36 * scale if len(syms) < 100 else 0.22 * scale
    fog_color = "#f8fafc"

    items: list[tuple[float, int, tuple]] = []
    for i, j in bonds:
        mid = 0.5 * (pos[i] + pos[j])
        items.append((0.5 * (pos[i, 2] + mid[2]), 0, (i, pos[i], mid)))
        items.append((0.5 * (pos[j, 2] + mid[2]), 0, (j, pos[j], mid)))
    for i in range(len(syms)):
        items.append((float(pos[i, 2]), 1, (i,)))

    items.sort(key=lambda t: (t[0], t[1]))
    for z, kind, payload in items:
        depth = (z - z_min) / z_span
        fog = 0.42 * (1.0 - depth)
        if kind == 0:
            idx, p0, p1 = payload
            fill, edge, _ = ATOM_COLORS[syms[idx]]
            col = blend_hex(fill, fog_color, fog * 0.85)
            ecol = blend_hex(edge, fog_color, fog * 0.7)
            ax.add_line(
                Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=ecol, linewidth=bond_lw + 0.55, solid_capstyle="round")
            )
            ax.add_line(
                Line2D([p0[0], p1[0]], [p0[1], p1[1]], color=col, linewidth=bond_lw, solid_capstyle="round")
            )
        else:
            (idx,) = payload
            sym = syms[idx]
            fill, edge, hi = ATOM_COLORS[sym]
            r = base_rad * (ATOM_RADII[sym] / 0.42) * (0.90 + 0.14 * depth)
            x, y = float(pos[idx, 0]), float(pos[idx, 1])
            fc = blend_hex(fill, fog_color, fog)
            ec = blend_hex(edge, fog_color, fog * 0.6)
            hc = blend_hex(hi, "#ffffff", 0.35 + 0.25 * depth)
            ax.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, linewidth=rim_lw))
            ax.add_patch(Circle((x - 0.28 * r, y + 0.28 * r), 0.36 * r, facecolor=hc, edgecolor="none", alpha=0.82))

    cx = 0.5 * (float(pos[:, 0].min()) + float(pos[:, 0].max()))
    cy = 0.5 * (float(pos[:, 1].min()) + float(pos[:, 1].max()))
    half_y = 0.64 * max(float(np.ptp(pos[:, 1])), float(np.ptp(pos[:, 0])) / 1.6)
    half_x = 1.6 * half_y
    ax.set_xlim(cx - half_x, cx + half_x)
    ax.set_ylim(cy - half_y, cy + half_y)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(
        0.5,
        -0.02,
        caption,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=5.75,
        linespacing=1.18,
        color="#334155",
    )


def render(out_path: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(6.4, 1.24), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.25, wspace=0.05)

    for ax, (name, center, r2, nc, nh, caption, scale) in zip(axes[:3], DIAMONDOID_SPECS):
        syms, coords = make_diamondoid(name, center, r2, nc, nh)
        draw_molecule(ax, syms, coords, scale, caption)

    u_syms, u_coords = load_upu23_2p()
    draw_molecule(
        axes[3],
        u_syms,
        u_coords,
        0.95,
        "UPU23-2p (59 atoms, 3112 nao)\nC$_{18}$H$_{22}$N$_4$O$_{14}$P$^-$ (def2-QZVPD)",
    )

    divider = Line2D([0.746, 0.746], [0.06, 0.94], transform=fig.transFigure, color="#cbd5e1", linewidth=0.8)
    fig.add_artist(divider)

    if out_path == "-":
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=300, facecolor="#ffffff")
        sys.stdout.buffer.write(buf.getvalue())
    else:
        fig.savefig(out_path, format="png", dpi=300, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="-")
    args = parser.parse_args()
    render(args.out)


if __name__ == "__main__":
    main()
