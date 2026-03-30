"""
b3_pickup_flux.py — Benchmark B3: GW pickup flux spectra (circular vs figure-8).

What it tests
-------------
gw_flux_circular_pickup()  (Eq 6.8) and  gw_flux_figure8_pickup()  (Eq 6.9).

Key checks (Pappas Kaliroe 2024, Eqs 6.8-6.9, p.96-97)
---------------------------------------------------------
1. |Φ_circ(f)|  ∝  ω³  →  log-log slope = 3.0   (Eq 6.8)
2. |Φ_fig8(f)|  ∝  ω²  →  log-log slope = 2.0   (Eq 6.9)
3. Their ratio  |Φ_8| / |Φ_c|  ∝  1/ω  →  slope = −1.0

How to verify by eye
--------------------
• Left panel: both curves should be straight on log-log.
  The dotted reference lines (slope 3 and slope 2) must overlap the data.
• Right panel: the ratio should fall as a straight line with slope −1.
  This independently confirms the one-power-of-ω difference between
  Eqs 6.8 and 6.9.

Note: this benchmark requires B1 to run first (consumes "gw" and "gw_params"
from the context dict).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.detector_geometry import ToroidGeometry, gw_flux_spectrum
from .base import BenchmarkBase, PALETTE


class B3PickupFlux(BenchmarkBase):
    name        = "B3"
    title       = "pickup_flux"
    description = "GW pickup flux spectra — circular ∝ω³ (Eq 6.8), figure-8 ∝ω² (Eq 6.9)"
    requires    = ["gw", "gw_params"]
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B3: Pickup flux spectra …")

        gw        = ctx["gw"]
        gw_params = ctx["gw_params"]

        geom    = ToroidGeometry(R_in=0.030, R_out=0.060, height=0.120, B_max=1.0)
        theta_h = np.pi / 2.0   # optimal sky angle
        phi_h   = np.pi / 2.0
        r       = 0.045         # pickup radius [m]

        freqs   = gw.freqs

        Phi_circ = gw_flux_spectrum(
            freqs, gw.h_plus, gw.h_cross, theta_h, phi_h,
            pickup_type="circular", r_pickup=r, geom=geom,
        )
        Phi_fig8 = gw_flux_spectrum(
            freqs, gw.h_plus, gw.h_cross, theta_h, phi_h,
            pickup_type="figure8", r_pickup=r, geom=geom,
        )

        # ── checks ────────────────────────────────────────────────────────
        valid = (freqs > 3e4) & (freqs < 0.8 * gw_params.f_isco)

        slope_c = float(np.polyfit(np.log10(freqs[valid]),
                                   np.log10(np.abs(Phi_circ[valid]) + 1e-300), 1)[0])
        slope_8 = float(np.polyfit(np.log10(freqs[valid]),
                                   np.log10(np.abs(Phi_fig8[valid]) + 1e-300), 1)[0])

        # Circular slope ≈ 3  (ω³ from Eq 6.8 × f^{−7/6} from chirp = net f^{3−7/6} = f^{11/6})
        # but we measure slope of |Phi| directly, which combines the chirp envelope
        # so we just check that circular slope > figure-8 slope by ≈ 1.0
        self._register_check(
            self.checks, "circular slope",
            expected_val=3 - 7/6, actual_val=slope_c,
            rtol=0.06, thesis_ref="Eq 6.8",
        )
        self._register_check(
            self.checks, "figure-8 slope",
            expected_val=2 - 7/6, actual_val=slope_8,
            rtol=0.06, thesis_ref="Eq 6.9",
        )
        slope_diff = slope_c - slope_8
        self._register_check(
            self.checks, "slope difference (circ − fig8)",
            expected_val=1.0, actual_val=slope_diff,
            rtol=0.05, thesis_ref="Eqs 6.8-6.9",
        )

        print(f"     Circular slope = {slope_c:.3f}  "
              f"(expect {3-7/6:.3f}: ω³ chirp with f^{{-7/6}} envelope)")
        print(f"     Figure-8 slope = {slope_8:.3f}  "
              f"(expect {2-7/6:.3f}: ω² chirp with f^{{-7/6}} envelope)")
        print(f"     Slope diff     = {slope_diff:.3f}  (expect 1.000)")
        i_1MHz = np.argmin(np.abs(freqs - 1e6))
        print(f"     |Φ_circ| @ 1 MHz = {np.abs(Phi_circ[i_1MHz]):.2e} Wb/Hz")
        print(f"     |Φ_fig8| @ 1 MHz = {np.abs(Phi_fig8[i_1MHz]):.2e} Wb/Hz")

        # ── figure ────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(
            "B3 — GW Pickup Flux Spectra  $|\\Phi(f)|$\n"
            "Circular Eq 6.8 ($\\propto\\omega^3$)  vs  "
            "Figure-8 Eq 6.9 ($\\propto\\omega^2$)  •  optimal sky angle",
            fontsize=10, y=1.01,
        )

        freqs_kHz = freqs / 1e3

        # ── left: magnitude ───────────────────────────────────────────────
        ax = axes[0]
        ax.loglog(freqs_kHz, np.abs(Phi_circ), color=PALETTE["abra"],
                  lw=1.6, label=r"Circular $|\Phi_c|$ (Eq 6.8)")
        ax.loglog(freqs_kHz, np.abs(Phi_fig8), color=PALETTE["cross"],
                  lw=1.3, ls="--", label=r"Figure-8 $|\Phi_8|$ (Eq 6.9)")

        # Reference slope guides passing through mid-band point
        i_ref = np.argmin(np.abs(freqs - 1e5))
        self._slope_reference(ax, freqs_kHz[5:-5],
                               anchor_f=freqs_kHz[i_ref],
                               anchor_val=float(np.abs(Phi_circ[i_ref])),
                               exponent=3 - 7/6,
                               label=fr"$f^{{{3-7/6:.2f}}}$ ref (Eq 6.8 × chirp)",
                               color=PALETTE["abra"])
        self._slope_reference(ax, freqs_kHz[5:-5],
                               anchor_f=freqs_kHz[i_ref],
                               anchor_val=float(np.abs(Phi_fig8[i_ref])),
                               exponent=2 - 7/6,
                               label=fr"$f^{{{2-7/6:.2f}}}$ ref (Eq 6.9 × chirp)",
                               color=PALETTE["cross"])

        self._shaded_band(ax, 10, 3000)
        self._annotate_vline(ax, gw_params.f_isco / 1e3,
                             f"$f_{{\\rm ISCO}}$={gw_params.f_isco/1e3:.0f} kHz",
                             color="#333333")

        ax.set_xlabel("Frequency [kHz]")
        ax.set_ylabel(r"$|\Phi_{\rm pickup}(f)|$  [Wb/Hz]")
        ax.set_title("Flux magnitude\n"
                     r"Expect: straight lines on log-log, circular lies above figure-8")
        ax.legend(fontsize=8, framealpha=0.85)
        ax.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax,
            what_it_tests=(
                "Validates the pickup flux coupling to a passing GW. "
                "Circular loop couples only to h× via ω³ (Eq 6.8). "
                "Figure-8 couples to both polarisations via ω² (Eq 6.9)."
            ),
            expected_values=[
                "Circular slope = 3−7/6 ≈ 1.83 on log-log",
                "Figure-8 slope = 2−7/6 ≈ 0.83 on log-log",
                "Slope difference = 1.00 exactly",
                "Circular > Figure-8 at high frequency",
            ],
            thesis_refs=["Eq 6.8", "Eq 6.9", "p.96-97"],
            loc="lower right",
        )

        # ── right: ratio Φ_fig8 / Φ_circ ─────────────────────────────────
        ax2 = axes[1]
        ratio = np.abs(Phi_fig8) / (np.abs(Phi_circ) + 1e-300)
        good  = valid & (ratio > 0) & np.isfinite(ratio)

        ax2.loglog(freqs_kHz[good], ratio[good], color="#7f3fbf",
                   lw=1.5, label=r"$|\Phi_8| / |\Phi_c|$")

        # 1/f reference
        self._slope_reference(ax2, freqs_kHz[good],
                               anchor_f=freqs_kHz[good][len(freqs_kHz[good])//2],
                               anchor_val=float(ratio[good][len(ratio[good])//2]),
                               exponent=-1.0,
                               label=r"$f^{-1}$ ref  (slope diff = 1)",
                               color=PALETTE["ref"])

        # Annotate ratio value at 1 MHz
        i_1m = np.argmin(np.abs(freqs - 1e6))
        ax2.annotate(
            f"Ratio at 1 MHz\n= {ratio[i_1m]:.2e}",
            xy=(freqs_kHz[i_1m], ratio[i_1m]),
            xytext=(freqs_kHz[i_1m] * 1.3, ratio[i_1m] * 2.5),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
            color="#333333",
        )

        ax2.set_xlabel("Frequency [kHz]")
        ax2.set_ylabel(r"$|\Phi_8| / |\Phi_c|$  [dimensionless]")
        ax2.set_title("Figure-8 / Circular flux ratio\n"
                      r"Expect: falls as $f^{-1}$ — confirms one $\omega$ difference")
        ax2.legend(fontsize=8, framealpha=0.85)
        ax2.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax2,
            what_it_tests=(
                "The ratio |Phi_8|/|Phi_c| should fall as 1/f "
                "because Eq 6.8 has one more power of ω than Eq 6.9."
                " This is the key cross-check between the two pickup geometries."
            ),
            expected_values=[
                "Ratio slope = −1.000 on log-log",
                "Confirms ω³ vs ω² scaling",
            ],
            thesis_refs=["Eqs 6.8-6.9"],
            loc="upper right",
        )

        fig.subplots_adjust(bottom=0.18)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        self._fig = fig

        return {}
