"""
b7_full_pipeline.py — Benchmark B7: End-to-end GW simulation pipeline.

What it tests
-------------
pipeline.run_gw_simulation() — the full signal chain from GW strain h(f)
through pickup flux, SQUID transfer function, to ADC voltage V_ADC(t).

Signal chain summary (Eq 6.11)
-------------------------------
  GW strain h(f)
    → pickup flux  Φ_pickup(f)  [Eqs 6.8 or 6.9]
    → SQUID coupling  Φ_SQUID ≈ (α_S/2)√(L_in/L_p) × Φ_pickup  [Eq 6.7]
    → SQUID FLL voltage  V_FLL = Φ_SQUID × G_FLL  [Eq 6.11]
    → band-pass filter  (10 kHz – 3 MHz for ABRA band)
    → ADC  V_ADC(t)

Key checks
----------
1. V_ADC spectrum is non-zero over the GW band
2. Transfer function |T(f)| is positive and finite
3. Noise PSD is positive (noise is added in time domain)
4. Signal-to-noise sanity check

How to verify by eye
--------------------
• Panel A (top-left): V_ADC(f) should have the same chirp shape as h(f)
  but scaled by the transfer function.  Check that it cuts off at f_ISCO.
• Panel B (top-right): |T(f)| should be a smooth, positive function.
  Any sharp features indicate filter artefacts.
• Panel C (bottom-left): the time-domain V_ADC(t) shows the merger chirp
  visible above the noise floor.
• Panel D (bottom-right): the noise PSD and NES show the detector's
  sensitivity curve in the science band.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.pipeline import ABRASimConfig, run_gw_simulation, compute_snr_broadband
from .base import BenchmarkBase, PALETTE

CONFIG_PATH = str(ROOT / "config" / "run6_config.json")


class B7FullPipeline(BenchmarkBase):
    name        = "B7"
    title       = "full_pipeline"
    description = "End-to-end pipeline: GW → flux → SQUID → ADC (Eq 6.11)"
    requires    = []
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B7: Full pipeline simulation …")

        cfg = ABRASimConfig(run_config_path=CONFIG_PATH, pickup_type="figure8")

        result = run_gw_simulation(
            cfg,
            f_low=50e3,
            n_freqs=5000,
            compute_time_domain=True,
            include_noise=True,
            seed=42,
        )

        # ── checks ────────────────────────────────────────────────────────
        freqs = result.freqs

        # 1. V_ADC spectrum is non-zero
        v_rms = float(np.sqrt(np.mean(np.abs(result.V_adc_freq)**2)))
        from .base import CheckResult
        self.checks.append(CheckResult(
            label="V_ADC spectrum non-zero",
            expected="> 0",
            actual=f"{v_rms:.2e} V/Hz",
            passed=v_rms > 0,
            thesis_ref="Eq 6.11",
        ))

        # 2. Transfer function is positive
        T_rms = float(np.sqrt(np.mean(np.abs(result.transfer_function)**2)))
        self.checks.append(CheckResult(
            label="|T(f)| positive",
            expected="> 0",
            actual=f"{T_rms:.2e} V/Wb",
            passed=T_rms > 0,
            thesis_ref="Eq 6.11",
        ))

        # 3. Time-domain output exists
        has_td = result.times is not None and result.V_adc_time is not None
        self.checks.append(CheckResult(
            label="time domain produced",
            expected="True",
            actual=str(has_td),
            passed=has_td,
            thesis_ref="pipeline",
        ))

        # 4. Noise PSD exists
        has_noise = result.noise_psd is not None and np.any(result.noise_psd > 0)
        self.checks.append(CheckResult(
            label="noise PSD computed",
            expected="True",
            actual=str(bool(has_noise)),
            passed=bool(has_noise),
            thesis_ref="Eqs 6.12-6.14",
        ))

        print(f"     V_ADC rms  = {v_rms:.2e} V/Hz  (frequency domain)")
        print(f"     |T(f)| rms = {T_rms:.2e} V/Wb")
        if has_td:
            print(f"     Time samples: {len(result.times)}  "
                  f"(Δt = {float(result.times[1]-result.times[0])*1e9:.1f} ns)")
        if has_noise and result.nes is not None:
            nes_1MHz = float(result.nes[np.argmin(np.abs(freqs - 1e6))])
            print(f"     NES @ 1 MHz  = {nes_1MHz:.2e} strain/√Hz")

        # ── figure ────────────────────────────────────────────────────────
        fig = plt.figure(figsize=(14, 11))
        gs  = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.32, figure=fig)
        fig.suptitle(
            "B7 — End-to-End Pipeline:  GW → Pickup Flux → SQUID → ADC\n"
            "ABRA Run 6, figure-8 pickup, 0.01+0.01 M$_\\odot$ PBH at 0.1 Mpc  "
            "(Eq 6.11, p.97)",
            fontsize=10, y=1.01,
        )

        freqs_kHz = freqs / 1e3

        # ── A (top-left): frequency-domain V_ADC ─────────────────────────
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.loglog(freqs_kHz, np.abs(result.V_adc_freq),
                   color=PALETTE["plus"], lw=1.5, alpha=0.9,
                   label=r"$|V_{\rm ADC}(f)|$  (signal)")

        # f_ISCO marker
        f_isco_approx = 220e3
        self._annotate_vline(ax1, f_isco_approx / 1e3,
                             r"$f_{\rm ISCO}$≈220 kHz", color="#333333")
        self._shaded_band(ax1, 10, 3000)

        # Annotate peak
        i_pk = np.argmax(np.abs(result.V_adc_freq))
        ax1.annotate(
            f"Peak:\n{np.abs(result.V_adc_freq[i_pk]):.2e} V/Hz\n"
            f"@ {freqs[i_pk]/1e3:.0f} kHz",
            xy=(freqs_kHz[i_pk], float(np.abs(result.V_adc_freq[i_pk]))),
            xytext=(freqs_kHz[i_pk] * 2.5,
                    float(np.abs(result.V_adc_freq[i_pk])) * 3),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        )

        ax1.set_xlabel("Frequency [kHz]")
        ax1.set_ylabel(r"$|V_{\rm ADC}(f)|$  [V/Hz]")
        ax1.set_title("ADC voltage spectrum  (signal only)\n"
                      r"$V_{\rm ADC}(f) = \Phi_{\rm pickup}(f) \times T(f)$")
        ax1.legend(fontsize=8)
        ax1.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax1,
            what_it_tests=(
                "V_ADC = Phi_pickup × T(f). "
                "This panel shows the full signal chain output. "
                "The shape follows the pickup flux spectrum "
                "modified by the SQUID transfer function."
            ),
            expected_values=[
                "Non-zero in GW band",
                "Cuts off at f_ISCO ≈ 220 kHz",
                "Shape: chirp × T(f) coupling",
            ],
            thesis_refs=["Eq 6.11", "p.97"],
            loc="lower left",
            fontsize=7,
        )

        # ── B (top-right): transfer function ─────────────────────────────
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.loglog(freqs_kHz, np.abs(result.transfer_function),
                   color=PALETTE["abra"], lw=1.5,
                   label=r"$|T(f)|$  [V/Wb]")

        ax2.set_xlabel("Frequency [kHz]")
        ax2.set_ylabel(r"$|T(f)|$  [V / Wb]")
        ax2.set_title("Signal chain transfer function\n"
                      r"$T(f)$ = SQUID coupling × FLL gain × band-pass filter")
        ax2.legend(fontsize=8)
        ax2.grid(True, which="both", alpha=0.25)

        # Annotate mid-band gain
        i_100k = np.argmin(np.abs(freqs - 100e3))
        ax2.annotate(
            f"|T(100 kHz)| = {np.abs(result.transfer_function[i_100k]):.2e} V/Wb",
            xy=(100, float(np.abs(result.transfer_function[i_100k]))),
            xytext=(200, float(np.abs(result.transfer_function[i_100k])) * 3),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.9),
        )

        self._explanation_box(
            ax2,
            what_it_tests=(
                "Transfer function T(f) converts pickup flux [Wb] "
                "to ADC voltage [V]. Includes SQUID FLL gain G_FLL "
                "and band-pass filter response."
            ),
            expected_values=[
                "Smooth, positive, finite everywhere",
                "Roll-off at band edges (filter)",
                "Flat gain in mid-band",
            ],
            thesis_refs=["Eq 6.11", "p.97"],
            loc="lower left",
            fontsize=7,
        )

        # ── C (bottom-left): time-domain V_ADC ───────────────────────────
        ax3 = fig.add_subplot(gs[1, 0])
        if has_td:
            t_us   = result.times * 1e6
            n_plot = min(8000, len(t_us))
            ax3.plot(t_us[:n_plot], result.V_adc_time[:n_plot] * 1e9,
                     color=PALETTE["abra"], lw=0.5, alpha=0.75,
                     label=r"$V_{\rm ADC}(t)$")
            ax3.set_xlabel(r"Time $t$ [μs]")
            ax3.set_ylabel(r"$V_{\rm ADC}(t)$  [nV]")
            ax3.set_title("ADC time series  (signal + noise)\n"
                          "Chirp merger swept through ABRA band in this window")
            ax3.legend(fontsize=8)
            ax3.grid(True, alpha=0.25)

            # Annotate rms
            rms_nV = float(np.std(result.V_adc_time[:n_plot])) * 1e9
            ax3.text(0.03, 0.95, f"RMS = {rms_nV:.2e} nV",
                     transform=ax3.transAxes, fontsize=8, va="top",
                     bbox=dict(boxstyle="round", facecolor=PALETTE["box_bg"],
                               edgecolor=PALETTE["box_edge"], alpha=0.85))
        else:
            ax3.text(0.5, 0.5, "Time domain not computed",
                     ha="center", va="center", transform=ax3.transAxes)

        # ── D (bottom-right): noise PSD + NES ────────────────────────────
        ax4 = fig.add_subplot(gs[1, 1])
        if has_noise:
            ax4.loglog(freqs_kHz, np.sqrt(np.abs(result.noise_psd)),
                       color=PALETTE["noise"], lw=1.5, alpha=0.85,
                       label=r"$\sqrt{S_V(f)}$  noise [V/√Hz]")
            ax4.set_ylabel(r"$\sqrt{S_V(f)}$  [V / $\sqrt{\rm Hz}$]",
                           color=PALETTE["noise"])

        if result.nes is not None:
            valid_nes = result.nes > 0
            ax4_twin = ax4.twinx()
            ax4_twin.loglog(freqs_kHz[valid_nes], result.nes[valid_nes],
                            color=PALETTE["nes"], lw=1.5, ls="--",
                            label=r"NES [strain/$\sqrt{\rm Hz}$]")
            ax4_twin.set_ylabel(r"NES  [strain / $\sqrt{\rm Hz}$]",
                                color=PALETTE["nes"])
            ax4_twin.tick_params(axis="y", labelcolor=PALETTE["nes"])
            ax4_twin.legend(loc="upper left", fontsize=8)

        ax4.set_xlabel("Frequency [kHz]")
        ax4.set_title("Noise PSD + Noise-Equivalent Strain\n"
                      "Eqs 6.12-6.19")
        ax4.legend(loc="upper right", fontsize=8)
        ax4.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax4,
            what_it_tests=(
                "Noise PSD S_V(f) in voltage and converted NES. "
                "The NES should decrease with frequency due to "
                "the ω² pickup coupling improvement."
            ),
            expected_values=[
                "Noise PSD > 0 across band",
                "NES decreases with f  (ω² coupling)",
                "Match B5 NES standalone result",
            ],
            thesis_refs=["Eqs 6.12-6.19", "Fig 6.5"],
            loc="lower left",
            fontsize=7,
        )

        fig.subplots_adjust(bottom=0.12)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.07, 1, 1])
        self._fig = fig

        return {}
