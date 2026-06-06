"""Figure style for Warith Harchaoui.

This module is the single source of truth for every shared visual choice
used across the figures in this repository: the colour palette, the
typography, the matplotlib ``rcParams`` defaults, and a small set of
plotting helpers that keep individual figure scripts terse.

The intent is that any figure script in this project starts with::

    from _style import PALETTE, use_house_style, round_bar_tops
    use_house_style()

…and from there picks colours by *role* (e.g. ``PALETTE["blue"]``,
``ROLE["grid"]``, ``STAGE_COLORS[i]``) rather than hard-coding hex
codes, so the look stays consistent figure-to-figure.

Usage
-----
A minimal end-to-end example:

>>> import matplotlib.pyplot as plt
>>> from _style import PALETTE, round_bar_tops, soften_yticks, use_house_style
>>>
>>> use_house_style()                       # apply house rcParams once
>>>
>>> fig, ax = plt.subplots(figsize=(8, 5))
>>> ax.bar([1, 2, 3], [4, 6, 5], color=PALETTE["blue"], edgecolor="none")
>>> ax.set_xlabel("Group")
>>> ax.set_ylabel("Score")
>>>
>>> fig.tight_layout()                      # finalize the layout first
>>> round_bar_tops(ax, radius_px=18)        # then round the bar tops
>>> soften_yticks(ax)                       # subtle, low-contrast ticks
>>> fig.savefig("demo.png")

Author
------
`Warith Harchaoui <https://www.linkedin.com/in/warith-harchaoui>`_

References
----------
Colour palette: https://harchaoui.org/warith/colors
Font Montserrat: https://fonts.google.com/specimen/Montserrat
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Standard library
# ---------------------------------------------------------------------------
import os
import urllib.request
from typing import Optional, Union

# ---------------------------------------------------------------------------
# Third-party (matplotlib only — kept narrow on purpose so the style module
# stays cheap to import from any figure script).
# ---------------------------------------------------------------------------
import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap


# ===========================================================================
# Palette
# ===========================================================================
# Hand-curated colour set from https://harchaoui.org/warith/colors. Keys are
# intentionally short and lowercase so they read like natural colour names
# at call sites (``PALETTE["blue"]`` rather than ``PALETTE["BRAND_BLUE"]``).
#
# - "base" hues are the saturated, eye-catching variants used for the
#   primary mark in a figure (the highlighted bar, the focal curve…).
# - "_l" suffix variants are pastel echoes of the base hue. They are
#   meant for fills, halos, or secondary marks where contrast must stay
#   low so the base hue still dominates.
# - neutrals are non-coloured tones for grid lines, body text, and
#   background fills.

PALETTE: dict[str, str] = {
    # Base saturated hues.
    "red":        "#FF3B30",
    "orange":     "#FF9500",
    "yellow":     "#FFCC00",
    "green":      "#28CD41",
    "blue":       "#007AFF",
    "turquoise":  "#79DBDC",
    "purple":     "#AF52DE",
    "pink":       "#FF2D55",
    # Light/pastel echoes of each base hue (suffixed with ``_l``).
    "red_l":       "#FFD8D6",
    "orange_l":    "#FFEACC",
    "yellow_l":    "#FFF5CC",
    "green_l":     "#D4F5D9",
    "blue_l":      "#CCE4FF",
    "turquoise_l": "#00FFEF",
    "purple_l":    "#EFDCF8",
    "pink_l":      "#FFD5DD",
    # Neutrals (no hue).
    "silence":   "#000000",   # pure black, for body text
    "neutral":   "#808080",   # mid-gray, for grid lines / muted ink
    "brown":     "#A52A2A",
    "offwhite":  "#F8F8F8",   # near-white panel background
}


# ---------------------------------------------------------------------------
# Role-based colour aliases
# ---------------------------------------------------------------------------
# These dictionaries are *semantic* indirection layers on top of PALETTE: a
# call site asks for the colour of a *role* ("grid", "accent", "warning")
# rather than for a specific hue. Swapping the underlying palette later
# stays a one-place change here.

#: Generic figure-level roles (any project).
ROLE: dict[str, str] = {
    "grid":   PALETTE["neutral"],
    "text":   PALETTE["silence"],
    "muted":  PALETTE["neutral"],
    "accent": PALETTE["pink"],
}

#: Status/threshold annotations (e.g. pass/fail markers on a benchmark).
STATUS_COLORS: dict[str, str] = {
    "pass":      PALETTE["green"],
    "fail":      PALETTE["red"],
    "warning":   PALETTE["orange"],
    "neutral":   PALETTE["neutral"],
    "highlight": PALETTE["pink"],
}


# ---------------------------------------------------------------------------
# Discrete 6-step thermal ramp
# ---------------------------------------------------------------------------
# Reads cool→warm (blue→red) so it doubles as a semantic ordering: stage 0
# is "early / forgiving / broad", stage 5 is "late / sharp / focused".
# Use this list when you want a small number of categorical-but-ordered
# colours; use :data:`CMAP_STAGES` for the continuous interpolation.
STAGE_COLORS: list[str] = [
    PALETTE["blue"],
    PALETTE["turquoise"],
    PALETTE["green"],
    PALETTE["yellow"],
    PALETTE["orange"],
    PALETTE["red"],
]


def stage_color(stage_idx: int, n_stages: Optional[int] = None) -> str:
    """Return the discrete house colour for a thermal-ramp stage.

    Parameters
    ----------
    stage_idx : int
        Zero-based stage index. Values are clamped to the valid range so
        callers don't need to guard against an off-by-one.
    n_stages : int, optional
        Total number of stages in the *caller's* schedule. When given and
        different from ``len(STAGE_COLORS)``, the requested index is
        rescaled so an N-stage schedule still reads as cool→warm across
        the full ramp.

    Returns
    -------
    str
        A hex colour string from :data:`STAGE_COLORS`.

    Examples
    --------
    >>> stage_color(0)
    '#007AFF'
    >>> stage_color(5)
    '#FF3B30'
    >>> stage_color(0, n_stages=3) == STAGE_COLORS[0]
    True
    >>> stage_color(2, n_stages=3) == STAGE_COLORS[-1]
    True
    """
    n_ramp = len(STAGE_COLORS)
    # Fast path: caller's schedule matches the ramp length, or is
    # unspecified → direct index with clamping.
    if n_stages is None or n_stages == n_ramp:
        return STAGE_COLORS[min(stage_idx, n_ramp - 1)]
    # Degenerate schedule: only one stage → always the cool end.
    if n_stages <= 1:
        return STAGE_COLORS[0]
    # Map the caller's index [0, n_stages-1] onto our ramp index
    # [0, n_ramp-1] and round to the nearest discrete stage.
    pos = stage_idx * (n_ramp - 1) / (n_stages - 1)
    return STAGE_COLORS[int(round(pos))]


# ===========================================================================
# Typography
# ===========================================================================
# We ship our figures in Montserrat for a consistent, modern sans-serif
# feel. Google Fonts now distributes Montserrat as a single variable TTF
# covering every weight 100→900 (and italics in a matching file), so one
# download is enough. The font is cached under
# ``~/.cache/harchaoui-figures-fonts/`` after the first successful fetch.
#
# Every step in this pipeline is wrapped in a defensive ``try/except``: if
# the network is unavailable or matplotlib's font_manager rejects the
# file, we silently fall back to matplotlib's default sans-serif so a
# figure script still renders.

_FONT_FAMILY: str = "Montserrat"
_FONT_CACHE_DIR: str = os.path.join(
    os.path.expanduser("~"), ".cache", "harchaoui-figures-fonts",
)
# Filename → download URL. Filenames preserve the variable-axis markers
# (e.g. ``[wght]``) so the TTF imports cleanly into the font_manager.
_FONT_FILES: dict[str, str] = {
    "Montserrat[wght].ttf": (
        "https://raw.githubusercontent.com/google/fonts/main/ofl/"
        "montserrat/Montserrat%5Bwght%5D.ttf"
    ),
    "Montserrat-Italic[wght].ttf": (
        "https://raw.githubusercontent.com/google/fonts/main/ofl/"
        "montserrat/Montserrat-Italic%5Bwght%5D.ttf"
    ),
}


def _ensure_montserrat() -> bool:
    """Download (once) and register Montserrat with matplotlib.

    Returns
    -------
    bool
        ``True`` if matplotlib's font_manager can now resolve
        ``"Montserrat"`` to a registered face, ``False`` otherwise.
        Callers should treat ``False`` as "use the default sans-serif".

    Notes
    -----
    Each TTF is fetched at most once per machine: if the cached file is
    already present we skip the network call entirely. Failures at any
    step (download, addfont, cache reload) are swallowed silently — the
    fall-back is graceful and the rest of the figure still renders.
    """
    # matplotlib.font_manager is imported lazily to keep this module
    # cheap to import in non-plotting contexts.
    try:
        from matplotlib import font_manager
    except Exception:
        return False

    # Make sure the cache directory exists before any urlretrieve call.
    os.makedirs(_FONT_CACHE_DIR, exist_ok=True)

    any_added = False
    for fname, url in _FONT_FILES.items():
        local = os.path.join(_FONT_CACHE_DIR, fname)
        # Download the TTF only if it isn't already cached.
        if not os.path.exists(local):
            try:
                urllib.request.urlretrieve(url, local)
            except Exception:
                # Network blocked / 404 / etc.: skip this file and
                # continue with whatever is available.
                continue
        # Register the cached file with matplotlib's font_manager.
        try:
            font_manager.fontManager.addfont(local)
            any_added = True
        except Exception:
            continue

    if any_added:
        # Bust the font-name cache so the next ``rcParams`` lookup
        # actually resolves ``"Montserrat"`` to the registered face.
        try:
            font_manager._load_fontmanager(try_read_cache=False)  # type: ignore[attr-defined]
        except Exception:
            pass

    # Last-mile check: matplotlib only treats a family as available once
    # it shows up in ``ttflist``.
    families = {f.name for f in font_manager.fontManager.ttflist}
    return _FONT_FAMILY in families


# ===========================================================================
# House-wide rcParams
# ===========================================================================
def use_house_style() -> None:
    """Apply the project's global matplotlib settings.

    Call once at the top of every figure script (right after imports,
    before any ``plt.subplots`` call). This sets:

    - The font family (Montserrat when available, otherwise the
      default sans-serif).
    - Conservative default font sizes that survive a tight_layout pass.
    - A minimal axis frame (no top/right spines, soft grey edges).
    - Slightly thicker default lines with rounded caps for a polished look.
    - DPI defaults: 140 on-screen (fast iteration) and 220 at save time
      (print-quality output).

    Notes
    -----
    Safe to call more than once; matplotlib's ``rcParams.update`` is
    idempotent.
    """
    # Fall back transparently when Montserrat couldn't be installed.
    font_family = _FONT_FAMILY if _ensure_montserrat() else "sans-serif"

    mpl.rcParams.update({
        # --- Typography ---------------------------------------------------
        "font.family":        font_family,
        "font.size":          11,
        "axes.titlesize":     13,
        "axes.titleweight":   "semibold",
        "axes.labelsize":     11,
        "axes.labelweight":   "regular",
        "axes.labelcolor":    PALETTE["silence"],

        # --- Axis frame ---------------------------------------------------
        "axes.edgecolor":     PALETTE["neutral"],
        "axes.linewidth":     0.8,
        "axes.spines.top":    False,
        "axes.spines.right":  False,

        # --- Grid (off by default; opt in per-axes via ax.grid(True)) ----
        "axes.grid":          False,
        "grid.color":         PALETTE["neutral"],
        "grid.alpha":         0.25,
        "grid.linewidth":     0.6,

        # --- Tick marks ---------------------------------------------------
        "xtick.color":        PALETTE["silence"],
        "ytick.color":        PALETTE["silence"],
        "xtick.labelsize":    10,
        "ytick.labelsize":    10,

        # --- Legend -------------------------------------------------------
        "legend.frameon":     False,
        "legend.fontsize":    10,

        # --- Figure & savefig --------------------------------------------
        "figure.facecolor":   "white",
        "figure.dpi":         140,           # on-screen iteration
        "savefig.dpi":        220,           # print-quality export
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.25,
        "savefig.facecolor":  "white",

        # --- Lines --------------------------------------------------------
        "lines.linewidth":      2.2,
        "lines.solid_capstyle": "round",
    })


# ===========================================================================
# Light-weight axes helpers
# ===========================================================================
def annotate_choice(
    ax: Axes,
    x: float,
    y: float,
    label: str,
    color: str,
    dx: float = 0.0,
    dy: float = 0.0,
) -> None:
    """Draw a small arrow + label pointing at the data point ``(x, y)``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    x, y : float
        Data coordinates of the *thing being pointed at*.
    label : str
        Text to display next to the arrow tail.
    color : str
        Stroke and text colour (any matplotlib colour spec).
    dx, dy : float, default=0.0
        Offset, in data coordinates, of the label's tail relative to the
        anchor ``(x, y)``. Positive ``dx`` puts the label to the right,
        positive ``dy`` puts it above.
    """
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(x + dx, y + dy),
        color=color,
        fontsize=10,
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="-", color=color, lw=1.0, alpha=0.7),
    )


def style_legend(
    ax: Axes,
    loc: Union[str, int, tuple[float, float]] = "best",
) -> None:
    """Attach a legend with house-style text colour.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to attach the legend to.
    loc : str or int or (float, float), default="best"
        Matplotlib legend location spec; passed through unchanged.
    """
    leg = ax.legend(loc=loc)
    if leg is None:
        # ``ax.legend`` returns ``None`` when there's nothing to legend.
        return
    for txt in leg.get_texts():
        txt.set_color(PALETTE["silence"])


def soften_yticks(ax: Axes) -> None:
    """Give both axes' tick marks the muted house look.

    Despite the name, this softens both x- and y-ticks: mid-grey, short
    (3 px) marks that don't distract from the data.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes whose tick marks should be restyled.
    """
    ax.tick_params(axis="y", color=PALETTE["neutral"], length=3)
    ax.tick_params(axis="x", color=PALETTE["neutral"], length=3)


# ===========================================================================
# House-brand colormaps
# ===========================================================================
# White → pastel → saturated ramps, one per house hue. These read in the
# same visual language as the discrete swatches above, so a heatmap or a
# scree plot stays in sync with the rest of the figure.
CMAP_PURPLE: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "purple", ["#FFFFFF", PALETTE["purple_l"], PALETTE["purple"]],
)
CMAP_BLUE: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "blue", ["#FFFFFF", PALETTE["blue_l"], PALETTE["blue"]],
)
CMAP_YELLOW: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "yellow", ["#FFFFFF", PALETTE["yellow_l"], PALETTE["yellow"]],
)

# Continuous thermal ramp built from the discrete :data:`STAGE_COLORS`
# list. Endpoints stay at PALETTE["blue"] (0.0) and PALETTE["red"] (1.0);
# the intermediate hues sit at evenly spaced fractions, so::
#
#     CMAP_STAGES(i / (len(STAGE_COLORS) - 1)) == STAGE_COLORS[i]
#
# for every discrete stage ``i``.
CMAP_STAGES: LinearSegmentedColormap = LinearSegmentedColormap.from_list(
    "stages", STAGE_COLORS, N=256,
)


# ===========================================================================
# Rounded-top bar charts
# ===========================================================================
# Matplotlib's ``ax.bar`` produces sharp-cornered Rectangle patches.
# Replacing each bar with a custom Path that has rounded top corners and
# flat bottom corners gives the figures a softer, more modern feel without
# lifting the bars off the baseline.

#: Default rounding radius in *pixels at ``fig.dpi``* (kept constant in
#: pixel space so figures at different sizes still look consistent).
_ROUND_CORNER_PX: float = 10


def round_bar_tops(ax: Axes, radius_px: float = _ROUND_CORNER_PX) -> None:
    """Round only the *top* corners of every bar Rectangle on ``ax``.

    The bottom edge of each bar stays flush with the baseline — useful
    when bars sit on an x-axis and you don't want the rounding to lift
    them visually off the floor.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes containing the bars to restyle.
    radius_px : float, default=10
        Corner radius, in pixels at ``fig.dpi``. Stays visually constant
        across figure sizes.

    Notes
    -----
    Call **after** ``ax.bar(...)`` has drawn the rectangles. For
    consistent results across figure sizes, call after
    ``fig.tight_layout()`` so the pixel↔data transform reflects the
    final axes geometry — otherwise the corner radius can drift after
    tight_layout shifts the axes around.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> fig, ax = plt.subplots()
    >>> ax.bar([0, 1, 2], [1, 3, 2], color=PALETTE["blue"], edgecolor="none")
    >>> fig.tight_layout()
    >>> round_bar_tops(ax, radius_px=18)
    """
    # Lazy imports: keeps the module's top-level cheap and isolates the
    # matplotlib path internals.
    from matplotlib.patches import PathPatch, Rectangle
    from matplotlib.path import Path

    # Nothing to do if the axes has no patches yet.
    if not ax.patches:
        return

    # Convert the requested pixel radius into per-axis data units, using
    # the current pixel-per-data ratio of each axis.
    ax_w_pix = abs(
        ax.transData.transform((1, 0))[0]
        - ax.transData.transform((0, 0))[0]
    )
    ax_h_pix = abs(
        ax.transData.transform((0, 1))[1]
        - ax.transData.transform((0, 0))[1]
    )
    rx_data = radius_px / max(ax_w_pix, 1e-9)
    ry_data = radius_px / max(ax_h_pix, 1e-9)

    # Path-command sequence for a bottom-flat, top-rounded rectangle:
    #
    #   bottom-left ── line ── bottom-right
    #          ↑                       │
    #          │                       │  (right side)
    #          │                       ↓
    #     curve top-left          curve top-right
    #          ↑          line          ↑
    #          └────── across top ──────┘
    #
    # The control-point pair (CURVE3, CURVE3) for each corner traces a
    # quadratic Bezier arc.
    codes = [
        Path.MOVETO,
        Path.LINETO,                 # bottom edge
        Path.LINETO,                 # right edge up to corner
        Path.CURVE3, Path.CURVE3,    # top-right corner
        Path.LINETO,                 # top edge
        Path.CURVE3, Path.CURVE3,    # top-left corner
        Path.CLOSEPOLY,
    ]

    # Iterate over a *copy* of ax.patches so we can mutate the live list.
    for patch in list(ax.patches):
        # Skip anything that isn't a raw Rectangle (already-converted
        # PathPatches subclass Rectangle, so guard against re-processing).
        if not isinstance(patch, Rectangle) or isinstance(patch, PathPatch):
            continue

        x, y = patch.get_xy()
        w, h = patch.get_width(), patch.get_height()
        # Skip degenerate / zero-sized patches.
        if w <= 0 or h <= 0:
            continue

        # Cap the rounding so it never exceeds half the bar's width or
        # the bar's full height (small bars get a smaller arc).
        rx = min(rx_data, w / 2)
        ry = min(ry_data, h)

        x_left, x_right = x, x + w
        y_bot, y_top = y, y + h
        verts = [
            (x_left, y_bot),                       # MOVETO bottom-left
            (x_right, y_bot),                      # LINETO bottom-right
            (x_right, y_top - ry),                 # up to start of arc
            (x_right, y_top), (x_right - rx, y_top),     # top-right corner
            (x_left + rx, y_top),                  # across the top
            (x_left, y_top), (x_left, y_top - ry), # top-left corner
            (x_left, y_bot),                       # CLOSEPOLY
        ]

        new = PathPatch(
            Path(verts, codes),
            facecolor=patch.get_facecolor(),
            edgecolor="none",
            linewidth=0,
            alpha=patch.get_alpha(),
            zorder=patch.get_zorder(),
        )
        patch.remove()
        ax.add_patch(new)

    # Re-trigger autoscaling so any annotations the caller adds after
    # this point remain aligned with the new patches.
    ax.autoscale_view()


# ===========================================================================
# Public API
# ===========================================================================
__all__ = [
    # Colours
    "PALETTE",
    "ROLE",
    "STATUS_COLORS",
    "STAGE_COLORS",
    "stage_color",
    # Colormaps
    "CMAP_BLUE",
    "CMAP_PURPLE",
    "CMAP_YELLOW",
    "CMAP_STAGES",
    # rcParams entry point
    "use_house_style",
    # Axes helpers
    "annotate_choice",
    "round_bar_tops",
    "soften_yticks",
    "style_legend",
]
