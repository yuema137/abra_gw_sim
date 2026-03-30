"""
b4_squid_noise.py — Benchmark B4: SQUID flux noise PSD.

What it tests
-------------
squid.squid_flux_noise_psd() — the combined white + 1/f noise model used
in the noise budget (Eqs 6.12-6.14, ABRA Run 6 parameters Table 4.1 p.53).

Key checks
----------
1. PSD value in white-noise regime (f >> f_knee) equals noise_floor_flux_squid_per_Hz
2. PSD value at f_knee = 1 kHz is exactly 2× the white floor (by definition of f_knee)
3. PSD rises monotonically below f_knee  (1/f behaviour)

How to verify by eye
--------------------
• Above the red dotted 1/f knee line the curve should be flat (white noise).
• Below the knee the curve should rise as a straight line with slope −1 on
  log-log (1/f noise).
• The grey horizontal dashed line marks the white noise floor.  The curve
  should touch it in the high-frequency region.
• The annotated ×2 marker at f_knee shows that S_Φ(f_knee) = 2 × white floor.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.squid import SQUIDParams, squid_flux_noise_psd
from .base import BenchmarkBase, PALETTE


class B4SQUIDNoise(BenchmarkBase):
    name        = "B4"
    title       = "squid_noise"
    description = "SQUID flux noise PSD S_Φ(f): white floor + 1/f (Eqs 6.12-6.14)"
    requires    = []
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B4: SQUID noise PSD …")

        freqs = np.logspace(0, np.log10(5e6), 8000)   # 1 Hz – 5 MHz (deep 1/f + white regime)

        # ABRA Run 6 SQUID parameters (Table 4.1, p.53)
        squid = SQUIDParams(
            L_in                     = 150e-9,      # input inductance [H]
            M_in                     = 2.5e-9,      # mutual inductance [H]
            alpha_S                  = 1.0 / np.sqrt(2),
            flux_to_voltage_gain     = 4.3,         # FLL gain [V/Φ₀]
            operating_temperature    = 0.45,        # [K]
            noise_floor_flux_squid_per_Hz = 6e-7,  # white floor [Φ₀²/Hz]
            shunt_resistance         = 10.0,        # [Ω]
        )
        f_knee = 1e3   # Hz

        S_phi = squid_flux_noise_psd(freqs, squid, f_knee=f_knee)

        # ── checks ────────────────────────────────────────────────────────
        # White noise floor (at f >> f_knee, take median in top decade)
        white_mask = freqs > 1e6
        white_measured = float(np.median(S_phi[white_mask]))
        self._register_check(
            self.checks, "white floor [Φ₀²/Hz]",
            expected_val=squid.noise_floor_flux_squid_per_Hz,
            actual_val=white_measured,
            rtol=0.01, thesis_ref="Eq 6.13, Table 4.1",
        )

        # At f_knee, PSD should be ≈ 2 × white floor
        i_knee = np.argmin(np.abs(freqs - f_knee))
        psd_at_knee = float(S_phi[i_knee])
        self._register_check(
            self.checks, "S_Φ(f_knee) / white",
            expected_val=2.0,
            actual_val=psd_at_knee / squid.noise_floor_flux_squid_per_Hz,
            rtol=0.05, thesis_ref="1/f model",
        )

        # 1/f slope well below knee — need f << f_knee for asymptotic -1 slope
        # Model: S = floor*(1 + f_knee/f), so slope → -1 only when f_knee/f >> 1
        # Use f < f_knee / 20 to stay in the deep 1/f regime
        below_mask = (freqs < f_knee / 20) & (freqs > freqs[0] * 3)
        if below_mask.sum() > 5:
            slope_1f = float(np.polyfit(np.log10(freqs[below_mask]),
                                        np.log10(S_phi[below_mask]), 1)[0])
            self._register_check(
                self.checks, "1/f slope below knee",
                expected_val=-1.0, actual_val=slope_1f,
                rtol=0.05, thesis_ref="Eq 6.14",
            )
        else:
            slope_1f = float("nan")

        floor = squid.noise_floor_flux_squid_per_Hz
        print(f"     White floor      = {white_measured:.2e} Φ₀²/Hz  "
              f"(expect {floor:.2e})")
        print(f"     S_Φ(f_knee)/floor = {psd_at_knee/floor:.3f}  (expect 2.000)")
        print(f"     1/f slope below knee = {slope_1f:.3f}  (expect −1.000)")

        # ── figure ────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(
            "B4 — SQUID Flux Noise PSD  $S_\\Phi(f)$\n"
            r"ABRA Run 6: $T = 0.45$ K, "
            fr"white floor = $6\times10^{{-7}}\,\Phi_0^2$/Hz, "
            fr"$f_{{\rm knee}} = {f_knee/1e3:.0f}$ kHz  (Eqs 6.12-6.14)",
            fontsize=10, y=1.01,
        )

        freqs_kHz = freqs / 1e3

        # ── left: full noise PSD ──────────────────────────────────────────
        ax = axes[0]
        ax.loglog(freqs_kHz, S_phi, color=PALETTE["noise"],
                  lw=1.8, label=r"$S_\Phi(f)$ = white + 1/f")

        self._annotate_hline(ax, floor,
                             f"white floor = {floor:.1e} Φ₀²/Hz",
                             color=PALETTE["ref"])
        self._annotate_vline(ax, f_knee / 1e3,
                             f"$f_{{\\rm knee}}$ = {f_knee/1e3:.0f} kHz",
                             color=PALETTE["plus"])

        # Annotate the ×2 point at f_knee
        ax.annotate(
            f"$S_\\Phi(f_{{\\rm knee}})$\n= {psd_at_knee:.2e} Φ₀²/Hz\n"
            f"= {psd_at_knee/floor:.2f} × floor",
            xy=(f_knee / 1e3, psd_at_knee),
            xytext=(f_knee / 1e3 * 4, psd_at_knee * 4),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
            color="#333333",
        )

        self._shaded_band(ax, 10, 3000)
        ax.set_xlabel("Frequency [kHz]")
        ax.set_ylabel(r"$S_\Phi(f)$  [$\Phi_0^2$/Hz]")
        ax.set_title("Total SQUID noise PSD\n"
                     r"Expect: flat above $f_{\rm knee}$, rising as $1/f$ below")
        ax.legend(fontsize=8, framealpha=0.85)
        ax.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax,
            what_it_tests=(
                "Validates the SQUID noise model: S_Φ(f) = "
                "floor × (1 + f_knee/f). This is the dominant "
                "sensitivity limit of the ABRA detector."
            ),
            expected_values=[
                f"White floor = {floor:.2e} Φ₀²/Hz  (Table 4.1)",
                f"S_Φ(f_knee) = 2 × floor = {2*floor:.2e}",
                "Slope = −1 below f_knee  (1/f noise)",
                "Flat above f_knee  (white noise regime)",
            ],
            thesis_refs=["Eq 6.12-6.14", "Table 4.1 p.53"],
            loc="upper right",
        )

        # ── right: noise in science band (zoom) ──────────────────────────
        ax2 = axes[1]
        band = (freqs >= 1e4) & (freqs <= 3e6)
        ax2.semilogy(freqs_kHz[band], S_phi[band], color=PALETTE["noise"],
                     lw=1.8, label=r"$S_\Phi(f)$ in science band")

        ax2.axhline(floor, color=PALETTE["ref"], ls="--", lw=1.0, alpha=0.7,
                    label=f"White floor = {floor:.2e}")
        ax2.axhline(2 * floor, color=PALETTE["plus"], ls=":", lw=1.0, alpha=0.7,
                    label=r"$2\times$ floor (at $f_{\rm knee}$)")
        self._annotate_vline(ax2, f_knee / 1e3,
                             f"$f_{{\\rm knee}}$={f_knee/1e3:.0f} kHz",
                             color=PALETTE["plus"])

        # Annotate values at specific frequencies
        for f_check in [1e4, 1e5, 1e6]:
            i = np.argmin(np.abs(freqs - f_check))
            ax2.annotate(
                f"{S_phi[i]:.2e}",
                xy=(freqs[i] / 1e3, S_phi[i]),
                xytext=(freqs[i] / 1e3, S_phi[i] * 1.8),
                fontsize=7,
                ha="center",
                arrowprops=dict(arrowstyle="->", color="#999999", lw=0.7),
                color="#555555",
            )

        ax2.set_xlabel("Frequency [kHz]")
        ax2.set_ylabel(r"$S_\Phi(f)$  [$\Phi_0^2$/Hz]")
        ax2.set_title("Noise PSD in ABRA science band (10 kHz – 3 MHz)\n"
                      "Annotated values at 10 kHz, 100 kHz, 1 MHz")
        ax2.legend(fontsize=8, framealpha=0.85)
        ax2.grid(True, which="both", alpha=0.25)

        fig.subplots_adjust(bottom=0.18)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        self._fig = fig

        return {}
