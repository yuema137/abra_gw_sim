"""
b2_toroidal_field.py — Benchmark B2: Toroidal DC magnetic field profile.

What it tests
-------------
detector_geometry.toroidal_field() against Eq 6.5 of the thesis.

Key checks (Pappas Kaliroe 2024, Eq 6.5, Table 4.1, p.53)
----------------------------------------------------------
1. B(R_in)  = B_max  (by construction of Eq 6.5)
2. B(ρ) ∝ 1/ρ  inside the winding region  (slope = −1 on log-log)
3. B(ρ) = 0    outside  ρ ∈ [R_in, R_out]

How to verify by eye
--------------------
• The curve should be flat-zero outside the grey shaded winding region.
• Inside the region it should match the red dashed analytic 1/ρ overlay.
• At the left edge of the shaded region (ρ = R_in) the curve should touch
  the B_max horizontal dashed line exactly.
• The mid-winding value should be B_max × R_in / R_mid (annotated on plot).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.detector_geometry import ToroidGeometry, toroidal_field
from .base import BenchmarkBase, PALETTE


class B2ToroidalField(BenchmarkBase):
    name        = "B2"
    title       = "toroidal_field"
    description = "B(ρ) = B_max(R_in/ρ) inside winding, 0 outside (Eq 6.5)"
    requires    = []
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B2: Toroidal field profile …")

        geom = ToroidGeometry(R_in=0.030, R_out=0.060, height=0.120, B_max=1.0)

        rho_vals = np.linspace(0.001, 0.100, 8000)
        B_vals   = toroidal_field(rho_vals, geom)

        # ── checks ────────────────────────────────────────────────────────
        B_at_Rin = float(toroidal_field(np.array([geom.R_in]), geom)[0])
        self._register_check(
            self.checks, "B(R_in) / B_max",
            expected_val=1.0, actual_val=B_at_Rin / geom.B_max,
            rtol=1e-6, thesis_ref="Eq 6.5",
        )

        R_mid = (geom.R_in + geom.R_out) / 2
        B_mid_expected = geom.B_max * geom.R_in / R_mid
        B_at_mid = float(toroidal_field(np.array([R_mid]), geom)[0])
        self._register_check(
            self.checks, "B(R_mid) [T]",
            expected_val=B_mid_expected, actual_val=B_at_mid,
            rtol=1e-6, thesis_ref="Eq 6.5",
        )

        # Zero outside windings
        B_outside = float(toroidal_field(np.array([geom.R_out + 0.01]), geom)[0])
        zero_passed = B_outside == 0.0
        from .base import CheckResult
        self.checks.append(CheckResult(
            label="B = 0 outside winding",
            expected="0", actual=f"{B_outside:.2e}",
            passed=zero_passed,
            thesis_ref="Eq 6.5",
        ))

        # log-log slope inside winding
        mask  = (rho_vals >= geom.R_in * 1.01) & (rho_vals <= geom.R_out * 0.99)
        slope = float(np.polyfit(np.log(rho_vals[mask]), np.log(B_vals[mask] + 1e-30), 1)[0])
        self._register_check(
            self.checks, "1/ρ slope",
            expected_val=-1.0, actual_val=slope,
            rtol=0.01, thesis_ref="Eq 6.5",
        )

        print(f"     B(R_in)  = {B_at_Rin:.4f} T  (expect {geom.B_max:.4f} T)")
        print(f"     B(R_mid) = {B_at_mid:.4f} T  (expect {B_mid_expected:.4f} T)")
        print(f"     B slope  = {slope:.4f}  (expect −1.000 for 1/ρ)")

        # ── figure ────────────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(9, 5))
        fig.suptitle(
            "B2 — Toroidal DC Field Profile  $B_0(\\rho)$\n"
            r"Eq 6.5: $B_0 = B_{\rm max}(R_{\rm in}/\rho)\,\hat{e}_\phi$ "
            r"inside $[R_{\rm in}, R_{\rm out}]$, zero elsewhere",
            fontsize=10, y=1.01,
        )

        ax.plot(rho_vals * 100, B_vals, color=PALETTE["abra"],
                lw=2.0, label=r"$B_0(\rho)$ [Eq 6.5]", zorder=3)

        # Analytic 1/ρ overlay
        rho_fit = np.linspace(geom.R_in, geom.R_out, 300)
        ax.plot(rho_fit * 100, geom.B_max * geom.R_in / rho_fit,
                color=PALETTE["plus"], ls="--", lw=1.4, alpha=0.7,
                label=r"Analytic $B_{\rm max}\,R_{\rm in}/\rho$")

        # Reference lines
        self._annotate_vline(ax, geom.R_in  * 100,
                             f"$R_{{\\rm in}}$ = {geom.R_in*100:.0f} cm",
                             color=PALETTE["ref"])
        self._annotate_vline(ax, geom.R_out * 100,
                             f"$R_{{\\rm out}}$ = {geom.R_out*100:.0f} cm",
                             color=PALETTE["ref"])
        ax.axhline(geom.B_max, color="#555555", ls=":", lw=1.0, alpha=0.6,
                   label=f"$B_{{\\rm max}}$ = {geom.B_max:.1f} T")

        # Annotate mid-winding value
        ax.annotate(
            f"B(R_mid) = {B_at_mid:.3f} T\n= B_max × R_in/R_mid",
            xy=(R_mid * 100, B_at_mid),
            xytext=(R_mid * 100 + 1.5, B_at_mid + 0.08),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
            color="#333333",
        )

        # Shaded winding region
        ax.axvspan(geom.R_in * 100, geom.R_out * 100,
                   alpha=0.07, color=PALETTE["abra"], label="Winding region")

        ax.set_xlabel(r"Radial position $\rho$ [cm]", fontsize=10)
        ax.set_ylabel("Magnetic field [T]", fontsize=10)
        ax.set_title(
            f"ABRA Run 6 geometry — $R_{{\\rm in}}$={geom.R_in*100:.0f} cm, "
            f"$R_{{\\rm out}}$={geom.R_out*100:.0f} cm, "
            f"$B_{{\\rm max}}$={geom.B_max:.1f} T  (Table 4.1, p.53)"
        )
        ax.set_xlim([0, 10.5])
        ax.set_ylim([-0.05, geom.B_max * 1.25])
        ax.legend(fontsize=8, framealpha=0.85)
        ax.grid(True, alpha=0.25)

        self._explanation_box(
            ax,
            what_it_tests=(
                "Validates the toroidal DC field model. "
                "The field equals B_max at ρ = R_in and falls as 1/ρ "
                "inside the winding. It must be exactly zero outside."
            ),
            expected_values=[
                f"B(R_in) = {geom.B_max:.1f} T  (= B_max exactly)",
                f"B(R_mid) = {B_mid_expected:.3f} T",
                "B(ρ) ∝ 1/ρ → log-log slope = −1.000",
                "B = 0  for ρ < R_in  or  ρ > R_out",
            ],
            thesis_refs=["Eq 6.5", "Table 4.1 p.53"],
            loc="upper right",
        )

        fig.subplots_adjust(bottom=0.18)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        self._fig = fig

        return {}
