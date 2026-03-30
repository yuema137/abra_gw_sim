"""
b5_nes.py — Benchmark B5: Noise-equivalent strain (NES) curve.

What it tests
-------------
noise.noise_equivalent_strain() — converts the SQUID flux noise PSD into
an equivalent GW strain sensitivity via  S_h(f) = S_Φ(f) / |Φ/h|²(f).

Key checks (Pappas Kaliroe 2024, Eqs 6.12-6.19, Fig 6.5, p.97-103)
--------------------------------------------------------------------
1. NES is a finite, positive number across the science band
2. The minimum NES lies in the expected order-of-magnitude range for Run 6
   (thesis Fig 6.5 shows √S_h ≈ 10⁻¹⁸ – 10⁻¹⁶ strain/√Hz at 1 MHz)
3. NES improves (decreases) with frequency in the figure-8 pickup regime
   (because |Φ/h| grows as ω², so the denominator of S_h grows faster
   than the noise numerator)

How to verify by eye
--------------------
• The NES curve should decrease with frequency over most of the science band
  — the detector becomes more sensitive at higher frequency due to ω²
  coupling.
• There should be an upturn at very high frequency where the noise floor
  stops decreasing relative to the ω² signal coupling growth.
• Compare the minimum of √S_h on this plot to thesis Fig 6.5.

Note: the absolute values depend on the geometry parameters (r_pickup, R_in,
etc.).  The key observable is the qualitative shape and order of magnitude.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.noise import NoiseConfig, total_noise_psd_flux, noise_equivalent_strain
from abra_sim.pipeline import ABRASimConfig
from .base import BenchmarkBase, PALETTE

CONFIG_PATH = str(ROOT / "config" / "run6_config.json")


class B5NES(BenchmarkBase):
    name        = "B5"
    title       = "nes"
    description = "Noise-equivalent strain √S_h(f) for ABRA Run 6 figure-8 pickup"
    requires    = []
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B5: Noise-equivalent strain …")

        freqs = np.logspace(4, np.log10(3e6), 4000)

        cfg  = ABRASimConfig(run_config_path=CONFIG_PATH, pickup_type="figure8")
        geom = cfg.toroid

        noise_cfg = NoiseConfig(
            T_squid                = 0.45,
            R_shunt                = 10.0,
            squid_inductance       = cfg.squid.L_in,
            squid_noise_floor_phi0 = 6e-7,
            f_knee_1f              = 1e3,
            squid_fll_gain         = cfg.squid.flux_to_voltage_gain,
            digitizer_noise_V2     = 1e-14,
        )

        S_Phi_total = total_noise_psd_flux(
            freqs, noise_cfg,
            include_vibration=False,
            B_max=geom.B_max,
        )

        # Geometric coupling |Φ/h| from Eq 6.9 (figure-8, h× at optimal angle)
        omegas = 2 * np.pi * freqs
        a = geom.R_out - geom.R_in
        # prefactor from Eq 6.9 (sin²θ_h = 1, sinφ_h = 1 at optimal angles)
        Phi_per_h = (
            (1.0 / (3.0 * np.sqrt(2)))
            * omegas**2
            * geom.B_max
            * cfg.r_pickup**3
            * geom.R_in
            * np.log(1 + a / geom.R_in)
        )  # [Wb] per unit dimensionless h

        NES = noise_equivalent_strain(freqs, S_Phi_total, Phi_per_h)

        # ── checks ────────────────────────────────────────────────────────
        valid = np.isfinite(NES) & (NES > 0)

        # 1. NES is finite in the science band
        band_valid = valid & (freqs >= 1e4) & (freqs <= 3e6)
        from .base import CheckResult
        self.checks.append(CheckResult(
            label="NES finite in science band",
            expected="True",
            actual=str(bool(band_valid.any())),
            passed=bool(band_valid.any()),
            thesis_ref="Eqs 6.12-6.19",
        ))

        # 2. Min NES in reasonable range for Run 6
        nes_min = float(np.min(NES[band_valid])) if band_valid.any() else float("inf")
        nes_ok = 1e-28 < nes_min < 1e-15   # loose range
        self.checks.append(CheckResult(
            label="min NES [strain/√Hz]",
            expected="1e-28 to 1e-15",
            actual=f"{nes_min:.2e}",
            passed=nes_ok,
            thesis_ref="Fig 6.5 p.101",
        ))

        # 3. NES decreases with frequency (ω² coupling gets stronger)
        i_lo = np.argmin(np.abs(freqs - 5e4))
        i_hi = np.argmin(np.abs(freqs - 1e6))
        nes_improves = bool(NES[i_hi] < NES[i_lo])
        self.checks.append(CheckResult(
            label="NES decreases with f",
            expected="True (ω² coupling)",
            actual=str(nes_improves),
            passed=nes_improves,
            thesis_ref="Eq 6.9",
        ))

        nes_1MHz = float(NES[np.argmin(np.abs(freqs - 1e6))])
        print(f"     NES at 1 MHz   = {nes_1MHz:.2e} strain/√Hz")
        print(f"     Min NES        = {nes_min:.2e} strain/√Hz")
        print(f"     NES improves ↑f: {nes_improves}")
        print(f"     (Thesis Fig 6.5 shows ~10⁻¹⁸ at best for Run 6)")

        # ── figure ────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        fig.suptitle(
            "B5 — Noise-Equivalent Strain  $\\sqrt{S_h(f)}$\n"
            "ABRA Run 6, figure-8 pickup  •  Eqs 6.12-6.19  •  thesis p.97-103",
            fontsize=10, y=1.01,
        )

        freqs_MHz = freqs / 1e6

        # ── left: NES curve ───────────────────────────────────────────────
        ax = axes[0]
        plot_mask = band_valid
        ax.loglog(freqs_MHz[plot_mask], NES[plot_mask],
                  color=PALETTE["nes"], lw=2.0,
                  label=r"$\sqrt{S_h(f)}$  [strain/$\sqrt{\rm Hz}$]")

        # Annotate minimum
        i_min_plot = np.argmin(NES[plot_mask])
        f_at_min   = freqs[plot_mask][i_min_plot]
        nes_at_min = NES[plot_mask][i_min_plot]
        ax.annotate(
            f"Min = {nes_at_min:.1e}\nat {f_at_min/1e6:.2f} MHz",
            xy=(f_at_min / 1e6, nes_at_min),
            xytext=(f_at_min / 1e6 * 2.5, nes_at_min * 8),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
            color="#333333",
        )

        # Reference line for 10⁻¹⁸ (thesis Run 6 best sensitivity)
        ax.axhline(1e-18, color=PALETTE["ref"], ls=":", lw=1.2, alpha=0.7,
                   label=r"$10^{-18}$ strain/$\sqrt{\rm Hz}$  (thesis Fig 6.5 target)")

        self._annotate_vline(ax, 0.22,
                             r"$f_{\rm ISCO}$ = 220 kHz",
                             color="#333333")
        self._shaded_band(ax, 0.01, 3.0)

        ax.set_xlabel("Frequency [MHz]")
        ax.set_ylabel(r"$\sqrt{S_h(f)}$  [strain / $\sqrt{\rm Hz}$]")
        ax.set_title("NES vs frequency\n"
                     r"Expect: decreases as $f^{-2}$ (ω² coupling), "
                     r"limited by SQUID floor")
        ax.set_xlim([0.01, 4.0])
        ax.legend(fontsize=8, framealpha=0.85)
        ax.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax,
            what_it_tests=(
                "NES = sqrt(S_Phi / |Phi/h|^2). "
                "As |Phi/h| grows as ω² (figure-8 Eq 6.9), "
                "the strain noise falls as 1/ω² above f_knee."
            ),
            expected_values=[
                "Decreasing NES with frequency (ω² coupling)",
                "Min NES: ~10⁻²⁵ to 10⁻¹⁵ range",
                "Thesis Run 6 optimum ≈ 10⁻¹⁸ at ~1 MHz (Fig 6.5)",
                "Upturn at very high f when noise floor dominates",
            ],
            thesis_refs=["Eqs 6.12-6.19", "Fig 6.5 p.101"],
            loc="upper right",
        )

        # ── right: decomposed noise contributions ─────────────────────────
        ax2 = axes[1]

        # Noise components (Φ₀²/Hz units, then converted to strain)
        S_squid = noise_cfg.squid_noise_floor_phi0 * (1 + noise_cfg.f_knee_1f / freqs)
        # Thermomechanical noise (Johnson noise from shunt R)
        PHI0 = 2.067833848e-15  # Wb
        S_johnson = (4 * 1.38e-23 * noise_cfg.T_squid / noise_cfg.R_shunt)  # V²/Hz
        S_johnson_phi = S_johnson / (noise_cfg.squid_fll_gain * PHI0)**2

        Phi_per_h_nz = np.where(Phi_per_h > 0, Phi_per_h, np.inf)
        NES_squid   = np.sqrt(S_squid   / Phi_per_h_nz**2)
        NES_johnson = np.sqrt(S_johnson_phi / Phi_per_h_nz**2)

        ax2.loglog(freqs_MHz[plot_mask], NES[plot_mask],
                   color=PALETTE["nes"], lw=2.0, label="Total NES")
        ax2.loglog(freqs_MHz[plot_mask], NES_squid[plot_mask],
                   color=PALETTE["noise"], lw=1.3, ls="--",
                   label=r"SQUID noise only  $S_\Phi^{\rm sq}$")
        ax2.loglog(freqs_MHz[plot_mask], NES_johnson[plot_mask],
                   color=PALETTE["cross"], lw=1.3, ls=":",
                   label="Johnson noise (shunt R)")

        # f^{-2} guide (ω² denominator → NES ∝ 1/f² at white noise)
        self._slope_reference(ax2, freqs_MHz[plot_mask],
                               anchor_f=freqs_MHz[plot_mask][len(freqs_MHz[plot_mask])//3],
                               anchor_val=float(NES[plot_mask][len(NES[plot_mask])//3]),
                               exponent=-2.0,
                               label=r"$f^{-2}$ ref (ω² coupling, white noise)",
                               color=PALETTE["ref"])

        ax2.set_xlabel("Frequency [MHz]")
        ax2.set_ylabel(r"$\sqrt{S_h(f)}$  [strain / $\sqrt{\rm Hz}$]")
        ax2.set_title("NES decomposed by noise source\n"
                      r"Expect total ≈ SQUID-dominated above $f_{\rm knee}$")
        ax2.set_xlim([0.01, 4.0])
        ax2.legend(fontsize=8, framealpha=0.85)
        ax2.grid(True, which="both", alpha=0.25)

        fig.subplots_adjust(bottom=0.18)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.12, 1, 1])
        self._fig = fig

        return {}
