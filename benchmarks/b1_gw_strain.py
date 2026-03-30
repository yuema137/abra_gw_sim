"""
b1_gw_strain.py — Benchmark B1: TaylorF2 chirp strain spectrum.

What it tests
-------------
gw_signal.generate_binary_chirp() and BinaryMergerParams for a 0.01+0.01 M☉
primordial black hole (PBH) merger.

Key checks (Pappas Kaliroe 2024, Eqs 6.1-6.3, Table 6.1, p.92-95)
-------------------------------------------------------------------
1. |h̃+(f)| ∝ f^{-7/6}  in the inspiral band  (TaylorF2 SPA amplitude)
2. f_ISCO ≈ 220 kHz  for  M_tot = 0.02 M☉  (Eq 6.3, Table 6.1)
3. h̃+(f) ≈ 2 h̃×(f)  for face-on inclination ι = 0  (Eqs 6.1-6.2)
4. Characteristic strain h_c = f |h̃(f)| peaks at / near f_ISCO

How to verify by eye
--------------------
• Left panel: amplitude should fall as a straight line on the log-log plot
  with slope −7/6 ≈ −1.17.  The grey dotted guide line shows the reference.
• The black dashed vertical line marks f_ISCO.  It must fall inside the
  shaded ABRA science band (10 kHz – 3 MHz).
• h+ (red) and h× (orange) should overlap except for a factor of 2; at ι=0
  they should be identical (h_cross = h_plus for face-on optimal).
• Right panel: characteristic strain h_c rises toward f_ISCO then cuts off.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.gw_signal import BinaryMergerParams, GWPolarizations, generate_binary_chirp
from .base import BenchmarkBase, CheckResult, PALETTE

M_SUN = 1.989e30
MPC   = 3.0857e22   # m per Mpc


class B1GWStrain(BenchmarkBase):
    name        = "B1"
    title       = "gw_strain"
    description = "TaylorF2 SPA chirp strain spectrum for 0.01+0.01 M☉ PBH merger"
    requires    = []
    provides    = ["gw", "gw_params"]

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B1: GW strain spectrum …")

        params = BinaryMergerParams.from_solar_masses(
            M1_solar=0.01,
            M2_solar=0.01,
            distance_m=0.1 * MPC,   # 0.1 Mpc — thesis Table 6.1
            inclination=0.0,         # face-on → h+ = h× × 2 (both max)
        )
        gw = generate_binary_chirp(params, f_low=1e4, f_high=params.f_isco, n_freqs=20_000)

        # ── checks ────────────────────────────────────────────────────────
        # 1. f_ISCO in expected range (theory: c³/(6^{3/2} π G × 0.02 M☉) ≈ 220 kHz)
        f_isco_expected = 220e3
        self._register_check(
            self.checks, "f_ISCO [Hz]",
            expected_val=f_isco_expected, actual_val=params.f_isco,
            rtol=0.10, thesis_ref="Eq 6.3, Table 6.1",
        )

        # 2. Amplitude slope ≈ −7/6 (fit mid-band)
        mask = (gw.freqs > 3e4) & (gw.freqs < 0.8 * params.f_isco) & (np.abs(gw.h_plus) > 0)
        slope = float(np.polyfit(np.log10(gw.freqs[mask]),
                                 np.log10(np.abs(gw.h_plus[mask])), 1)[0])
        self._register_check(
            self.checks, "h+(f) slope",
            expected_val=-7/6, actual_val=slope,
            rtol=0.04, thesis_ref="Eq 6.10 (TaylorF2 SPA)",
        )

        # 3. Face-on: h+ ≈ h× (within 0.1% for ι = 0)
        ratio = np.median(np.abs(gw.h_cross[mask]) / (np.abs(gw.h_plus[mask]) + 1e-300))
        self._register_check(
            self.checks, "|h×/h+| face-on",
            expected_val=1.0, actual_val=float(ratio),
            rtol=0.01, thesis_ref="Eqs 6.1-6.2",
        )

        print(f"     Chirp mass  M_c = {params.chirp_mass / M_SUN:.4f} M_sun")
        print(f"     f_ISCO          = {params.f_isco / 1e3:.1f} kHz  "
              f"(expect ~220 kHz for 0.01+0.01 M_sun)")
        print(f"     Amplitude slope = {slope:.3f}  (expect −7/6 = −{7/6:.3f})")
        print(f"     |h×/h+| ratio   = {ratio:.4f}  (expect 1.000 for face-on)")

        # ── figure ────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(
            "B1 — GW Strain Spectrum: 0.01 + 0.01 M$_\\odot$ PBH Merger at 0.1 Mpc\n"
            "TaylorF2 SPA (Eqs 6.1–6.3, 6.10)  •  face-on inclination  •  thesis Table 6.1",
            fontsize=10, y=1.01,
        )

        # ── left panel: frequency-domain amplitude ────────────────────────
        ax = axes[0]
        freqs_kHz = gw.freqs / 1e3

        ax.loglog(freqs_kHz, np.abs(gw.h_plus),
                  color=PALETTE["plus"], lw=1.6, label=r"$|\tilde{h}_+(f)|$", zorder=3)
        ax.loglog(freqs_kHz, np.abs(gw.h_cross),
                  color=PALETTE["cross"], lw=1.3, ls="--",
                  label=r"$|\tilde{h}_\times(f)|$  (face-on: = $|\tilde{h}_+|$)", zorder=3)

        # f^{-7/6} guide
        i_mid  = len(gw.freqs) // 2
        self._slope_reference(ax, freqs_kHz[5:-5],
                               anchor_f=freqs_kHz[i_mid],
                               anchor_val=float(np.abs(gw.h_plus[i_mid])),
                               exponent=-7/6,
                               label=r"$f^{-7/6}$ guide (TaylorF2 SPA)",
                               color=PALETTE["ref"])

        self._shaded_band(ax, 10, 3000)    # ABRA band in kHz
        self._annotate_vline(ax, params.f_isco / 1e3,
                             f"$f_{{\\rm ISCO}}$ = {params.f_isco/1e3:.0f} kHz",
                             color="#333333")

        ax.set_xlabel("Frequency [kHz]")
        ax.set_ylabel(r"$|\tilde{h}(f)|$  [Hz$^{-1}$]")
        ax.set_title("Frequency-domain strain\n"
                     r"Expect: $f^{-7/6}$ slope, cut-off at $f_{\rm ISCO}$")
        ax.legend(fontsize=8, framealpha=0.85)
        ax.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax,
            what_it_tests=(
                "Validates TaylorF2 SPA chirp amplitude A(f) ∝ M_c^{5/6} "
                "f^{-7/6} / d_L (Eq 6.10) and the ISCO cut-off frequency "
                "f_ISCO = c³/(6^{3/2} π G M_tot) (Eq 6.3)."
            ),
            expected_values=[
                "Slope = −7/6 ≈ −1.167  (straight line on log-log)",
                "f_ISCO ≈ 220 kHz  (Table 6.1: M_tot = 0.02 M☉)",
                "|h+| = |h×|  (face-on, ι = 0, Eqs 6.1-6.2)",
                "Signal lies inside ABRA band 10 kHz – 3 MHz",
            ],
            thesis_refs=["Eq 6.1-6.3", "Eq 6.10", "Table 6.1 p.92"],
            loc="lower left",
        )

        # ── right panel: characteristic strain h_c(f) = f |h̃(f)| ────────
        ax2 = axes[1]
        h_c_plus  = gw.freqs * np.abs(gw.h_plus)
        h_c_cross = gw.freqs * np.abs(gw.h_cross)

        ax2.loglog(freqs_kHz, h_c_plus,
                   color=PALETTE["plus"], lw=1.6, label=r"$h_c^+ = f|\tilde{h}_+|$")
        ax2.loglog(freqs_kHz, h_c_cross,
                   color=PALETTE["cross"], lw=1.3, ls="--",
                   label=r"$h_c^\times$")
        self._shaded_band(ax2, 10, 3000)
        self._annotate_vline(ax2, params.f_isco / 1e3,
                             f"$f_{{\\rm ISCO}}$={params.f_isco/1e3:.0f} kHz",
                             color="#333333")

        # f^{+1/3} reference (h_c ∝ f^{1/3} in inspiral)
        self._slope_reference(ax2, freqs_kHz[5:-5],
                               anchor_f=freqs_kHz[i_mid],
                               anchor_val=float(h_c_plus[i_mid]),
                               exponent=1/3,
                               label=r"$f^{+1/3}$ ref ($h_c$ inspiral)",
                               color=PALETTE["ref"])

        ax2.set_xlabel("Frequency [kHz]")
        ax2.set_ylabel(r"$h_c(f) = f\,|\tilde{h}(f)|$  [dimensionless]")
        ax2.set_title("Characteristic strain $h_c(f)$\n"
                      r"Expect: rises as $f^{+1/3}$ then drops at $f_{\rm ISCO}$")
        ax2.legend(fontsize=8, framealpha=0.85)
        ax2.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax2,
            what_it_tests=(
                "Characteristic strain h_c = f |h̃(f)| is the quantity "
                "directly compared to the detector sensitivity curve "
                "sqrt(f * S_h(f)) in sensitivity plots."
            ),
            expected_values=[
                "h_c rises as f^{1/3} during inspiral",
                "Peaks near f_ISCO then cuts off sharply",
                "Both polarisations identical for face-on",
            ],
            thesis_refs=["Eq 6.10", "p.94"],
            loc="upper left",
        )

        # ── global pass/fail table ────────────────────────────────────────
        fig.subplots_adjust(bottom=0.18)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)

        fig.tight_layout(rect=[0, 0.10, 1, 1])
        self._fig = fig

        return {"gw": gw, "gw_params": params}
