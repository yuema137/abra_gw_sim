"""
base.py — Abstract base class and shared annotation utilities for all benchmarks.

Every benchmark module creates exactly one subclass of BenchmarkBase and places it
in a file named  bN_<slug>.py  inside the benchmarks/ directory.  The runner
discovers these classes via importlib, resolves dependencies (via `requires` /
`provides`), and orchestrates execution.

Annotation helpers
------------------
_explanation_box   – grey info panel listing what the benchmark tests and the
                     expected values drawn from the thesis.
_pass_fail_table   – green / red table in a figure corner reporting each numeric
                     check with expected vs. actual value.
_annotate_vline    – vertical reference line with a rotated label.
_annotate_hline    – horizontal reference line with a right-aligned label.
_slope_reference   – dashed f^n guide line on a log-log axis.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


# ── shared colour palette ─────────────────────────────────────────────────
PALETTE = dict(
    abra    = "#1f77b4",
    plus    = "#d62728",
    cross   = "#ff7f0e",
    noise   = "#2ca02c",
    nes     = "#9467bd",
    ref     = "#7f7f7f",
    pass_   = "#2ca02c",
    fail    = "#d62728",
    box_bg  = "#f7f7f7",
    box_edge= "#cccccc",
)

# ── default rcParams ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi"     : 130,
    "font.size"      : 9,
    "axes.labelsize" : 10,
    "axes.titlesize" : 10,
    "legend.fontsize": 8,
    "lines.linewidth": 1.5,
})


# ─────────────────────────────────────────────────────────────────────────
@dataclass
class CheckResult:
    """One numeric pass/fail assertion."""
    label: str               # short description  e.g. "slope circular"
    expected: str            # human-readable expected value  e.g. "3.000"
    actual: str              # human-readable actual value    e.g. "3.001"
    passed: bool
    thesis_ref: str = ""     # e.g. "Eq 6.8, p.97"


# ─────────────────────────────────────────────────────────────────────────
class BenchmarkBase:
    """
    Abstract base for one benchmark plot.

    Subclass protocol
    -----------------
    class  BN_MyBenchmark(BenchmarkBase):
        name        = "BN"                     # short id used in filename
        title       = "Human title"
        description = "One-sentence summary"   # shown in explanation box
        requires    = []                       # keys consumed from ctx
        provides    = []                       # keys written to ctx

        def run_benchmark(self, ctx: dict) -> dict:
            ...
            self.checks = [CheckResult(...), ...]
            return {"key": value, ...}          # merged into ctx

    The runner calls  benchmark.run(ctx)  which calls  run_benchmark(ctx)
    and then saves the figure via  _save_figure(fig, fig_dir).
    """

    name:        str = ""
    title:       str = ""
    description: str = ""
    requires:    list[str] = []
    provides:    list[str] = []

    def __init__(self) -> None:
        self.checks: list[CheckResult] = []
        self._fig: plt.Figure | None = None

    # ── public entry point ────────────────────────────────────────────────
    def run(self, ctx: dict, fig_dir: Path) -> dict:
        """Called by the runner.  Returns dict of new context values."""
        self.checks = []
        result = self.run_benchmark(ctx)
        if self._fig is not None:
            self._save_figure(self._fig, fig_dir)
            self._fig = None
        return result or {}

    # ── subclasses must implement ─────────────────────────────────────────
    def run_benchmark(self, ctx: dict) -> dict:
        raise NotImplementedError

    # ══════════════════════════════════════════════════════════════════════
    # Annotation helpers
    # ══════════════════════════════════════════════════════════════════════

    def _explanation_box(
        self,
        ax: plt.Axes,
        what_it_tests: str,
        expected_values: list[str],
        thesis_refs: list[str],
        loc: str = "lower left",
        fontsize: int = 7,
        width_chars: int = 42,
    ) -> None:
        """
        Draw a styled info panel on *ax* explaining what is being tested.

        Parameters
        ----------
        ax              : target axes
        what_it_tests   : 1–2 sentence description
        expected_values : bullet lines describing what to look for
        thesis_refs     : equation / page citations
        loc             : 'lower left' | 'lower right' | 'upper left' | 'upper right'
        """
        wrapped = textwrap.fill(what_it_tests, width=width_chars)
        bullets  = "\n".join(f"  • {v}" for v in expected_values)
        refs     = "  " + ", ".join(thesis_refs)

        box_text = (
            f"What this tests:\n{wrapped}\n\n"
            f"Expected:\n{bullets}\n\n"
            f"Thesis ref: {refs}"
        )

        locs = {
            "lower left"  : (0.02, 0.02, "left",  "bottom"),
            "lower right" : (0.98, 0.02, "right", "bottom"),
            "upper left"  : (0.02, 0.98, "left",  "top"),
            "upper right" : (0.98, 0.98, "right", "top"),
        }
        x, y, ha, va = locs.get(loc, locs["lower left"])

        ax.text(
            x, y, box_text,
            transform=ax.transAxes,
            fontsize=fontsize,
            verticalalignment=va,
            horizontalalignment=ha,
            family="monospace",
            bbox=dict(
                boxstyle="round,pad=0.5",
                facecolor=PALETTE["box_bg"],
                edgecolor=PALETTE["box_edge"],
                alpha=0.88,
            ),
        )

    def _pass_fail_table(
        self,
        fig: plt.Figure,
        checks: list[CheckResult],
        x: float = 0.01,
        y: float = 0.01,
        fontsize: int = 7,
    ) -> None:
        """
        Draw a pass/fail summary table in figure coordinates.

        Draws below the subplots area by default (y ≈ 0.01).
        """
        if not checks:
            return

        lines = []
        for c in checks:
            icon   = "✓" if c.passed else "✗"
            colour = PALETTE["pass_"] if c.passed else PALETTE["fail"]
            ref    = f"  [{c.thesis_ref}]" if c.thesis_ref else ""
            lines.append((icon, colour, f"{c.label}: expected {c.expected}, got {c.actual}{ref}"))

        # render each line separately so we can colour the icon
        base_y = y
        for icon, colour, rest in reversed(lines):   # bottom → top
            fig.text(x,      base_y, icon, fontsize=fontsize, color=colour,
                     transform=fig.transFigure, fontweight="bold")
            fig.text(x+0.02, base_y, rest, fontsize=fontsize, color="#333333",
                     transform=fig.transFigure, family="monospace")
            base_y += 0.013

    def _annotate_vline(
        self,
        ax: plt.Axes,
        x: float,
        label: str,
        color: str = PALETTE["ref"],
        ls: str = "--",
        lw: float = 1.0,
        y_label: float = 0.97,
        fontsize: int = 8,
    ) -> None:
        """Vertical reference line with a rotated text label."""
        ax.axvline(x, color=color, ls=ls, lw=lw, alpha=0.7)
        ax.text(
            x, y_label, f" {label}", transform=ax.get_xaxis_transform(),
            fontsize=fontsize, color=color, rotation=90,
            va="top", ha="left", alpha=0.85,
        )

    def _annotate_hline(
        self,
        ax: plt.Axes,
        y: float,
        label: str,
        color: str = PALETTE["ref"],
        ls: str = "--",
        lw: float = 1.0,
        fontsize: int = 8,
    ) -> None:
        """Horizontal reference line with right-aligned label."""
        ax.axhline(y, color=color, ls=ls, lw=lw, alpha=0.7)
        xlim = ax.get_xlim()
        ax.text(
            xlim[1], y, f" {label} ", fontsize=fontsize, color=color,
            va="bottom", ha="right", alpha=0.85,
        )

    def _slope_reference(
        self,
        ax: plt.Axes,
        freqs: np.ndarray,
        anchor_f: float,
        anchor_val: float,
        exponent: float,
        label: str | None = None,
        color: str = PALETTE["ref"],
        ls: str = ":",
        alpha: float = 0.55,
    ) -> None:
        """
        Draw a  f^exponent  guide line on a log-log axis.

        The line passes through (anchor_f, anchor_val) and covers the range of *freqs*.
        """
        norm  = anchor_val / (anchor_f ** exponent)
        yvals = norm * freqs ** exponent
        lbl   = label or (f"$f^{{{exponent:.0f}}}$ ref" if float(exponent) == int(exponent)
                          else f"$f^{{{exponent}}}$ ref")
        ax.loglog(freqs, yvals, ls=ls, color=color, alpha=alpha,
                  lw=1.2, label=lbl)

    def _shaded_band(
        self,
        ax: plt.Axes,
        f_lo: float,
        f_hi: float,
        label: str = "ABRA science band",
        color: str = PALETTE["abra"],
        alpha: float = 0.06,
    ) -> None:
        """Shade the ABRA science band on a linear or log axis (x in Hz)."""
        ax.axvspan(f_lo, f_hi, alpha=alpha, color=color, label=label)

    # ── figure save ───────────────────────────────────────────────────────
    def _save_figure(self, fig: plt.Figure, fig_dir: Path) -> None:
        fig_dir.mkdir(parents=True, exist_ok=True)
        fname = fig_dir / f"{self.name}_{self.title.lower().replace(' ', '_')}.png"
        fig.savefig(fname, bbox_inches="tight")
        plt.close(fig)
        print(f"      → saved {fname.name}")

    # ── helpers for subclasses ────────────────────────────────────────────
    @staticmethod
    def _register_check(
        checks: list[CheckResult],
        label: str,
        expected_val: float,
        actual_val: float,
        rtol: float = 0.05,
        thesis_ref: str = "",
    ) -> CheckResult:
        passed = abs(actual_val - expected_val) <= rtol * abs(expected_val) + 1e-300
        c = CheckResult(
            label=label,
            expected=f"{expected_val:.4g}",
            actual=f"{actual_val:.4g}",
            passed=passed,
            thesis_ref=thesis_ref,
        )
        checks.append(c)
        return c

    @staticmethod
    def _all_passed(checks: list[CheckResult]) -> bool:
        return all(c.passed for c in checks)
