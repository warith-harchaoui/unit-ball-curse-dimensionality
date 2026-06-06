"""Volume of the Euclidean unit ball as a function of dimension D.

V_D = pi^(D/2) / Gamma(D/2 + 1)

The volume grows up to D = 5 (peak ≈ 5.264), then collapses toward 0.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Ellipse
from scipy.special import gamma

from _style import (
    PALETTE,
    ROLE,
    round_bar_tops,
    soften_yticks,
    use_house_style,
)


def unit_ball_volume(d: np.ndarray) -> np.ndarray:
    return np.pi ** (d / 2.0) / gamma(d / 2.0 + 1.0)


def volume_latex(d: int) -> str:
    """Closed-form V_D as a LaTeX string in terms of pi.

    Even D = 2k:  V = pi^k / k!
    Odd  D = 2k+1: V = 2^(k+1) pi^k / (2k+1)!!
    D = 1 is the plain integer 2.
    """
    if d == 1:
        return "2"
    if d % 2 == 0:
        k = d // 2
        fact = 1
        for i in range(1, k + 1):
            fact *= i
        pi_str = r"\pi" if k == 1 else rf"\pi^{{{k}}}"
        if fact == 1:
            return rf"${pi_str}$"
        return rf"$\frac{{{pi_str}}}{{{fact}}}$"
    k = (d - 1) // 2
    num = 2 ** (k + 1)
    denom = 1
    for i in range(1, 2 * k + 2, 2):
        denom *= i
    pi_str = r"\pi" if k == 1 else rf"\pi^{{{k}}}"
    return rf"$\frac{{{num}\,{pi_str}}}{{{denom}}}$"


def _draw_shape_insets(ax, peak_v: float, v_int) -> None:
    """Add small geometric thumbnails just above the D=1, D=2, D=3 bars.

    Each thumbnail hovers right above its own bar (staircase pattern)
    so the visual link between the bar and its shape is unmistakable.
    """
    half_h = peak_v * 0.22
    half_w = 0.48
    # Vertical clearance: bar label sits at v + peak_v*0.025, then a
    # gap, then the bottom of the thumbnail.
    bar_label_gap = peak_v * 0.18

    def _make_inset(d: int, h_units: float = 1.0):
        v_bar = float(v_int[d - 1])
        y0 = v_bar + bar_label_gap
        height = 2 * half_h * h_units
        x0 = d - half_w
        ax_in = ax.inset_axes(
            [x0, y0, 2 * half_w, height],
            transform=ax.transData,
        )
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        for spine in ax_in.spines.values():
            spine.set_visible(False)
        ax_in.patch.set_alpha(0)
        return ax_in

    # D = 1: the segment [-1, 1].
    seg = _make_inset(1, h_units=0.7)
    seg.plot([-1, 1], [0, 0], color=PALETTE["blue"], lw=3.5,
             solid_capstyle="round", zorder=2)
    seg.scatter([-1, 1], [0, 0], s=80, color=PALETTE["blue"],
                edgecolor="white", linewidth=1.4, zorder=3)
    seg.text(-1, -0.5, r"$-1$", ha="center", va="top",
             fontsize=14, color=PALETTE["silence"])
    seg.text(1, -0.5, r"$1$", ha="center", va="top",
             fontsize=14, color=PALETTE["silence"])
    seg.set_xlim(-1.6, 1.6)
    seg.set_ylim(-1.4, 1.0)

    # D = 2: filled unit disk with a unit radius drawn from the centre.
    disk = _make_inset(2)
    disk.add_patch(Circle((0, 0), 1.0,
                          facecolor=PALETTE["blue_l"],
                          edgecolor=PALETTE["blue"], lw=2.0, zorder=2))
    _draw_unit_radius(disk, angle_deg=30)
    disk.set_xlim(-1.15, 1.15)
    disk.set_ylim(-1.15, 1.15)
    disk.set_aspect("equal")

    # D = 3: unit ball with equator + meridian + a unit radius.
    ball = _make_inset(3)
    ball.add_patch(Circle((0, 0), 1.0,
                          facecolor=PALETTE["blue_l"],
                          edgecolor=PALETTE["blue"], lw=2.0, zorder=2))
    # Equator (great circle in the horizontal plane).
    ball.add_patch(Ellipse((0, 0), 2.0, 0.55, fill=False,
                           edgecolor=PALETTE["blue"], lw=1.2,
                           alpha=0.6, zorder=3))
    # Greenwich-style meridian (great circle in a vertical plane).
    ball.add_patch(Ellipse((0, 0), 0.55, 2.0, fill=False,
                           edgecolor=PALETTE["blue"], lw=1.2,
                           alpha=0.6, zorder=3))
    _draw_unit_radius(ball, angle_deg=55)
    ball.set_xlim(-1.15, 1.15)
    ball.set_ylim(-1.15, 1.15)
    ball.set_aspect("equal")

    # D = 4: onion of nested 3-balls — the x4 = c slices of the 4-ball,
    # each itself a 3-ball of radius sqrt(1 - c^2).
    onion = _make_inset(4)
    for r, fa in [(1.0, 0.22), (0.72, 0.32), (0.42, 0.52)]:
        onion.add_patch(Circle((0, 0), r,
                               facecolor=PALETTE["blue_l"],
                               edgecolor=PALETTE["blue"], lw=1.5,
                               alpha=fa, zorder=2))
    # Outer equator + meridian to keep the 3D-ball reading.
    onion.add_patch(Ellipse((0, 0), 2.0, 0.55, fill=False,
                            edgecolor=PALETTE["blue"], lw=1.0,
                            alpha=0.45, zorder=3))
    onion.add_patch(Ellipse((0, 0), 0.55, 2.0, fill=False,
                            edgecolor=PALETTE["blue"], lw=1.0,
                            alpha=0.45, zorder=3))
    onion.set_xlim(-1.15, 1.15)
    onion.set_ylim(-1.15, 1.15)
    onion.set_aspect("equal")


def _draw_unit_radius(ax_in, angle_deg: float) -> None:
    """Draw a radius of length 1 on ``ax_in`` at the given angle (deg)."""
    theta = np.deg2rad(angle_deg)
    x_end, y_end = np.cos(theta), np.sin(theta)
    ax_in.plot([0, x_end], [0, y_end],
               color=PALETTE["silence"], lw=2.0, zorder=4,
               solid_capstyle="round")
    ax_in.scatter([0], [0], s=28, color=PALETTE["silence"], zorder=5)
    # Place "1" label above the midpoint, perpendicular to the radius.
    mx, my = x_end / 2, y_end / 2
    nx, ny = -np.sin(theta), np.cos(theta)
    offset = 0.28
    ax_in.text(mx + offset * nx, my + offset * ny, r"$1$",
               ha="center", va="center",
               fontsize=15, color=PALETTE["silence"])


def main() -> None:
    use_house_style()

    d_int = np.arange(1, 21)
    v_int = unit_ball_volume(d_int.astype(float))

    peak_idx = int(np.argmax(v_int))
    peak_v = float(v_int[peak_idx])

    colors = [
        PALETTE["orange"] if i == peak_idx else PALETTE["blue"]
        for i in range(len(d_int))
    ]

    fig, ax = plt.subplots(figsize=(22.0, 10.4))

    ax.bar(d_int, v_int, width=0.95, color=colors,
           edgecolor="none", linewidth=0, zorder=2)

    # All labels sit at the same offset above their bar (no staggering
    # above D = 14).
    for d, v in zip(d_int, v_int):
        label = volume_latex(int(d))
        ax.text(int(d), v + peak_v * 0.025, label,
                ha="center", va="bottom",
                fontsize=16, color=PALETTE["silence"], alpha=0.9)

    _draw_shape_insets(ax, peak_v, v_int)

    ax.grid(True, axis="y", color=ROLE["grid"], alpha=0.25, lw=0.6)
    ax.set_axisbelow(True)

    ax.set_xlabel("Dimension D", fontsize=16)
    ax.set_ylabel("Volume of the unit ball  " + r"$V_D$", fontsize=16)
    ax.set_title("The Curse of Dimensionality",
                 fontsize=42, weight="bold", color=PALETTE["orange"],
                 pad=18)

    ax.set_xlim(0.3, 20.7)
    ax.set_ylim(0, peak_v * 1.65)
    ax.set_xticks(d_int)
    ax.tick_params(axis="both", labelsize=13)

    soften_yticks(ax)

    # Right-side cluster: formula on top, takeaway just below.
    ax.text(0.835, 0.58,
            r"$V_D = \dfrac{\pi^{\left\lfloor D/2 \right\rfloor}}"
            r"{\Gamma\!\left(\dfrac{D}{2} + 1\right)}$",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=26, color=PALETTE["silence"], alpha=0.9)
    ax.text(0.835, 0.30,
            "In high dimension, neighborhood gets empty\n"
            "and naive intuition from D = 1, 2, 3 fails",
            transform=ax.transAxes, ha="center", va="center",
            fontsize=20, color=PALETTE["silence"], alpha=0.85,
            linespacing=1.25)

    fig.tight_layout()
    # Round only the top corners of every bar (bottom stays flush with
    # the baseline). Done after tight_layout so the pixel-to-data
    # transform reflects the final axes geometry.
    round_bar_tops(ax, radius_px=24)
    out = "unit_ball_volume.png"
    fig.savefig(out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
