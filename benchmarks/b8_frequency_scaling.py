"""
b8_frequency_scaling.py — Benchmark B8: ω³ vs ω² frequency scaling verification.

What it tests
-------------
The pure geometric frequency dependence of  gw_flux_circular_pickup() (Eq 6.8)
and  gw_flux_figure8_pickup() (Eq 6.9), isolated from any chirp-amplitude envelope
by using a constant unit strain h = 10⁻²² at all frequencies.

Key checks (Pappas Kaliroe 2024, Eqs 6.8-6.9, p.96-97)
---------------------------------------------------------
1. Circular loop flux  |Φ_c|  ∝  ω³  → log-log slope = 3.000 ± 0.05
2. Figure-8 loop flux  |Φ_8|  ∝  ω²  → log-log slope = 2.000 ± 0.05

These are the most fundamental cross-checks in the library — they verify
that the core geometric integrals in Eqs 6.8 and 6.9 are implemented with
the correct power of ω.

How to verify by eye
--------------------
• Both curves should be perfectly straight on the log-log plot.
• The dotted reference lines (slope 3 and slope 2) must lie exactly on top
  of the data — the computed flux and the analytic reference should be
  indistinguishable.
• The green ✓ pass markers in the table confirm the numeric slope within 5%.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.detector_geometry import (
    ToroidGeometry,
    gw_flux_circular_pickup,
    gw_flux_figure8_pickup,
)
from .base import BenchmarkBase, PALETTE


class B8FrequencyScaling(BenchmarkBase):
    name        = "B8"
    title       = "frequency_scaling"
    description = "Verify ω³ (Eq 6.8) and ω² (Eq 6.9) frequency scaling of pickup flux"
    requires    = []
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B8: Frequency scaling check …")

        geom    = ToroidGeometry(R_in=0.030, R_out=0.060, height=0.120, B_max=1.0)
        theta_h = np.pi / 2.0
        phi_h   = np.pi / 2.0
        r       = 0.045
        h_unit  = 1e-22     # constant unit strain (no chirp envelope)

        freqs  = np.logspace(4, np.log10(3e6), 300)
        omegas = 2 * np.pi * freqs

        Phi_c = np.array([
            abs(gw_flux_circular_pickup(om, h_unit, theta_h, r, geom))
            for om in omegas
        ])
        Phi_8 = np.array([
            abs(gw_flux_figure8_pickup(om, 0.0, h_unit, theta_h, phi_h, r, geom))
            for om in omegas
        ])

        # Fit slopes
        log_f   = np.log10(freqs)
        slope_c = float(np.polyfit(log_f, np.log10(Phi_c + 1e-300), 1)[0])
        slope_8 = float(np.polyfit(log_f, np.log10(Phi_8 + 1e-300), 1)[0])

        # ── checks ────────────────────────────────────────────────────────
        self._register_check(
            self.checks, "circular slope (ω³)",
            expected_val=3.0, actual_val=slope_c,
            rtol=0.017, thesis_ref="Eq 6.8",
        )
        self._register_check(
            self.checks, "figure-8 slope (ω²)",
            expected_val=2.0, actual_val=slope_8,
            rtol=0.025, thesis_ref="Eq 6.9",
        )

        slope_diff = slope_c - slope_8
        self._register_check(
            self.checks, "slope difference",
            expected_val=1.0, actual_val=slope_diff,
            rtol=0.02, thesis_ref="Eqs 6.8-6.9",
        )

        # Ratio at 1 MHz
        i_1M     = np.argmin(np.abs(freqs - 1e6))
        ratio_1M = float(Phi_c[i_1M] / Phi_8[i_1M])

        print(f"     Circular slope = {slope_c:.4f}  (expect 3.0000)")
        print(f"     Figure-8 slope = {slope_8:.4f}  (expect 2.0000)")
        print(f"     Slope diff     = {slope_diff:.4f}  (expect 1.0000)")
        print(f"     Φ_c / Φ_8 at 1 MHz = {ratio_1M:.2f}  "
              f"(consistent with one extra ω factor)")

        # ── figure ────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(
            "B8 — Frequency Scaling Verification: "
            r"Circular $\propto\omega^3$ (Eq 6.8)  vs  "
            r"Figure-8 $\propto\omega^2$ (Eq 6.9)"
            "\nUnit strain $h = 10^{-22}$, optimal sky angle  "
            r"($\theta_h = \phi_h = \pi/2$)",
            fontsize=10, y=1.01,
        )

        freqs_kHz = freqs / 1e3

        # ── left: log-log flux vs frequency ──────────────────────────────
        ax = axes[0]
        ax.loglog(freqs_kHz, Phi_c, color=PALETTE["abra"], lw=2.0,
                  label=fr"Circular $|\Phi_c|$  (slope = {slope_c:.3f})")
        ax.loglog(freqs_kHz, Phi_8, color=PALETTE["cross"], lw=2.0,
                  label=fr"Figure-8 $|\Phi_8|$  (slope = {slope_8:.3f})")

        # Reference lines (must exactly overlap the data)
        norm_c = Phi_c[50] / freqs[50]**3
        norm_8 = Phi_8[50] / freqs[50]**2
        ax.loglog(freqs_kHz, norm_c * freqs**3, ":",
                  color=PALETTE["abra"], alpha=0.55, lw=2.5,
                  label=r"$\propto f^3$ reference  [exact overlay expected]")
        ax.loglog(freqs_kHz, norm_8 * freqs**2, ":",
                  color=PALETTE["cross"], alpha=0.55, lw=2.5,
                  label=r"$\propto f^2$ reference  [exact overlay expected]")

        # Annotate slope = 3 and slope = 2 with arrows
        i_ann = len(freqs) // 3
        for slope_val, arr, col, dy in [
            (3.0, Phi_c, PALETTE["abra"],  1.5),
            (2.0, Phi_8, PALETTE["cross"], 0.3),
        ]:
            ax.annotate(
                f"slope = {slope_val:.1f}",
                xy=(freqs_kHz[i_ann], arr[i_ann]),
                xytext=(freqs_kHz[i_ann] * 0.4, arr[i_ann] * dy),
                fontsize=9, fontweight="bold", color=col,
                arrowprops=dict(arrowstyle="->", color=col, lw=1.0),
            )

        ax.set_xlabel("Frequency [kHz]")
        ax.set_ylabel(r"$|\Phi_{\rm pickup}|$  [Wb]  (per unit $h$)")
        ax.set_title("Flux magnitude vs frequency\n"
                     "Dotted = exact analytic reference — "
                     "solid must lie exactly on top")
        ax.legend(fontsize=8, framealpha=0.88)
        ax.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax,
            what_it_tests=(
                "The most fundamental test: checks the ω exponent "
                "in the pickup-flux geometric integrals. "
                "Any error in Eq 6.8 or 6.9 shifts the slope away "
                "from 3 or 2 respectively."
            ),
            expected_values=[
                "Circular slope = 3.000 ± 0.05  (Eq 6.8)",
                "Figure-8 slope = 2.000 ± 0.05  (Eq 6.9)",
                "Solid and dotted lines perfectly coincide",
            ],
            thesis_refs=["Eq 6.8", "Eq 6.9", "p.96-97"],
            loc="upper left",
        )

        # ── right: residual (data / reference) near 1.0 ──────────────────
        ax2 = axes[1]
        ref_c = norm_c * freqs**3
        ref_8 = norm_8 * freqs**2

        res_c = Phi_c / ref_c
        res_8 = Phi_8 / ref_8

        ax2.semilogx(freqs_kHz, res_c, color=PALETTE["abra"], lw=1.8,
                     label=r"Circular  $|\Phi_c| \,/\, ({\rm norm}\times f^3)$")
        ax2.semilogx(freqs_kHz, res_8, color=PALETTE["cross"], lw=1.8, ls="--",
                     label=r"Figure-8  $|\Phi_8| \,/\, ({\rm norm}\times f^2)$")
        ax2.axhline(1.0, color=PALETTE["ref"], ls=":", lw=1.5, alpha=0.8,
                    label="Perfect = 1.0")

        # Tolerance bands
        ax2.axhspan(0.95, 1.05, alpha=0.10, color=PALETTE["noise"],
                    label="±5 % tolerance band")

        # Annotate max residual
        max_res_c = float(np.max(np.abs(res_c - 1.0)))
        max_res_8 = float(np.max(np.abs(res_8 - 1.0)))
        ax2.text(0.03, 0.08,
                 f"Max deviation from 1.0:\n"
                 f"  Circular: {max_res_c:.2e}\n"
                 f"  Figure-8: {max_res_8:.2e}",
                 transform=ax2.transAxes, fontsize=8, va="bottom",
                 bbox=dict(boxstyle="round", facecolor=PALETTE["box_bg"],
                           edgecolor=PALETTE["box_edge"], alpha=0.85))

        ax2.set_xlabel("Frequency [kHz]")
        ax2.set_ylabel("Ratio  data / analytic reference")
        ax2.set_title("Residual from exact power law\n"
                      "Expect: flat at 1.000 (within floating-point precision)")
        ax2.set_ylim([0.90, 1.10])
        ax2.legend(fontsize=8, framealpha=0.85)
        ax2.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax2,
            what_it_tests=(
                "Residual plot: data divided by the exact power-law reference. "
                "Any deviation from 1.0 reveals a coefficient error or "
                "an incorrect ω exponent in the implementation."
            ),
            expected_values=[
                "All points within ±5 % of 1.0  (grey band)",
                "No systematic trend with frequency",
                "Both circular and figure-8 flat at 1.000",
            ],
            thesis_refs=["Eqs 6.8-6.9"],
            loc="upper right",
        )

        fig.subplots_adjust(bottom=0.18)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        self._fig = fig

        return {}
