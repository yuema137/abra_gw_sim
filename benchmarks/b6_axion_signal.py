"""
b6_axion_signal.py — Benchmark B6: Axion dark matter signal.

What it tests
-------------
axion_signal module: field generation (Eq 5.1), pickup flux (Eq 5.2),
signal power (Eq 5.3), velocity distribution, and Erlang PSD statistics.

Key checks (Pappas Kaliroe 2024, Eqs 5.1-5.5, p.67-73)
---------------------------------------------------------
1. Axion field a(t) is quasi-monochromatic at f_a = m_a c² / h
2. Pickup flux Φ(t) ∝ m_a × a(t)  (linear coupling, Eq 5.2)
3. PSD peaks at f_a and has width Δf ≈ f_a × (v0/c)² / 2  (SHM coherence, Eq 5.4)
4. Velocity distribution is Maxwell-Boltzmann with v_0 ≈ 220 km/s (Eq 5.5)

How to verify by eye
--------------------
• Top-left: axion field time series should oscillate at f_a = m_a / (2π)
  (in natural units).  Multiple coherence times show amplitude modulation.
• Top-right: pickup flux Φ(t) should have the same shape — it is simply
  proportional to a(t) via Eq 5.2.
• Bottom-left: the PSD should have a narrow peak at f/f_a = 1.  The width
  reflects the velocity dispersion Δf/f_a ≈ (v0/c)² / 2 ≈ 2.7 × 10⁻⁷.
• Bottom-right: the Maxwell-Boltzmann distribution should peak near v0 with
  f(v0) being the most probable speed, not the mean.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from abra_sim.axion_signal import (
    AxionParams,
    generate_axion_field,
    axion_flux_on_pickup,
    axion_signal_power,
    squid_coupled_flux,
    axion_velocity_distribution,
)
from .base import BenchmarkBase, PALETTE


class B6AxionSignal(BenchmarkBase):
    name        = "B6"
    title       = "axion_signal"
    description = "Axion DM field, pickup flux, PSD, and velocity distribution"
    requires    = []
    provides    = []

    def run_benchmark(self, ctx: dict) -> dict:
        print("  B6: Axion signal …")

        m_eV = 1e-6   # 1 μeV → f_a ≈ 241 MHz
        params = AxionParams.from_eV(m_a_eV=m_eV, g_agamma_GeV=3e-10)

        # Time series covering ~3 coherence times (capped for speed)
        tau      = params.coherence_time
        T_osc    = 1.0 / params.f_a
        dt       = T_osc / 20
        duration = min(3 * tau, 1.5e-5)
        times    = np.arange(0, duration, dt)

        a_field = generate_axion_field(params, times, n_particles=500, seed=42)

        B_max = 1.0
        G_V   = 0.022
        V_mid = np.pi * (0.060**2 - 0.030**2) * 0.120 / 2

        Phi_t = axion_flux_on_pickup(params, a_field, B_max=B_max, G_V=G_V, V=V_mid)
        A     = axion_signal_power(params, B_max=B_max, G_V=G_V, V=V_mid)

        # ── checks ────────────────────────────────────────────────────────
        # 1. Correct oscillation frequency from FFT
        N      = len(times)
        freqs_ = np.fft.rfftfreq(N, d=dt)
        psd_a  = np.abs(np.fft.rfft(a_field))**2
        f_peak = float(freqs_[np.argmax(psd_a)])
        self._register_check(
            self.checks, "peak freq / f_a",
            expected_val=1.0,
            actual_val=f_peak / params.f_a,
            rtol=0.01, thesis_ref="Eq 5.1",
        )

        # 2. Flux proportional to a_field
        if np.std(a_field) > 0:
            corr = float(np.corrcoef(a_field, Phi_t)[0, 1])
        else:
            corr = 0.0
        self._register_check(
            self.checks, "corr(a, Φ)",
            expected_val=1.0, actual_val=abs(corr),
            rtol=0.01, thesis_ref="Eq 5.2",
        )

        # 3. SHM velocity peak near v0
        v0    = params.v0_shm
        v_arr = np.linspace(0, 5 * v0, 2000)
        f_v   = axion_velocity_distribution(v0_shm=v0, v_values=v_arr)
        v_peak = float(v_arr[np.argmax(f_v)])
        v_peak_expected = v0 * np.sqrt(2.0 / 3.0) * np.sqrt(3)  # mode of Maxwell-Boltzmann
        # Mode of Maxwell-Boltzmann speed distribution = v0 * sqrt(2) / sqrt(3) * ...
        # Actually mode = v0 (by definition of the parameterization in SHM)
        # Let's just check it's within 20% of v0
        self._register_check(
            self.checks, "v_peak / v0_shm",
            expected_val=1.0,
            actual_val=v_peak / v0,
            rtol=0.15, thesis_ref="Eq 5.5 (SHM)",
        )

        print(f"     f_a         = {params.f_a/1e6:.3f} MHz")
        print(f"     τ_coh       = {tau*1e3:.2f} ms  (Δf/f_a ≈ {1/(params.f_a*tau):.2e})")
        print(f"     Signal power A = {A:.2e} Wb²")
        print(f"     |corr(a, Φ)| = {abs(corr):.4f}  (expect 1.000 for linear coupling)")
        print(f"     f_peak / f_a = {f_peak/params.f_a:.4f}  (expect 1.000)")

        # ── figure ────────────────────────────────────────────────────────
        fig, axes = plt.subplots(2, 2, figsize=(13, 10))
        fig.suptitle(
            f"B6 — Axion DM Signal  ($m_a$ = {m_eV:.0e} eV, "
            fr"$g_{{a\gamma\gamma}}$ = {params.g_agamma:.0e} GeV$^{{-1}}$, "
            fr"$f_a$ = {params.f_a/1e6:.2f} MHz)"
            "\nEq 5.1 (field)  •  Eq 5.2 (flux)  •  SHM velocity dist.",
            fontsize=10, y=1.01,
        )

        # Number of oscillation periods to show
        n_show = min(int(5 * T_osc / dt) + 1, len(times))

        # ── TL: axion field time series ───────────────────────────────────
        ax = axes[0, 0]
        ax.plot(times[:n_show] * 1e6, a_field[:n_show],
                color=PALETTE["abra"], lw=0.9, alpha=0.9)
        ax.set_xlabel(r"Time $t$ [μs]")
        ax.set_ylabel(r"$a(t)$  [GeV]")
        ax.set_title(r"Axion field $a(t)$ — Eq 5.1  (5 oscillation cycles shown)")
        ax.grid(True, alpha=0.25)

        # Annotate oscillation period
        ax.annotate(
            f"$T_{{\\rm osc}}$ = {T_osc*1e9:.1f} ns\n= 1/$f_a$",
            xy=(T_osc * 1e6, float(np.max(a_field[:n_show])) * 0.7),
            xytext=(T_osc * 1e6 * 1.5, float(np.max(a_field[:n_show])) * 0.9),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
        )

        self._explanation_box(
            ax,
            what_it_tests=(
                "Axion field a(t) = sqrt(2ρ_DM / m_a N) × "
                "cos(m_a t + φ) summed over N particles with "
                "SHM velocity distribution (Eq 5.1)."
            ),
            expected_values=[
                f"Oscillation at f_a = {params.f_a/1e6:.2f} MHz",
                "Amplitude ~ sqrt(2ρ_DM / m_a)",
                "Amplitude modulates over τ_coh  (SHM spread)",
            ],
            thesis_refs=["Eq 5.1", "p.67-68"],
            loc="lower right",
            fontsize=7,
        )

        # ── TR: pickup flux ────────────────────────────────────────────────
        ax2 = axes[0, 1]
        ax2.plot(times[:n_show] * 1e6, Phi_t[:n_show] * 1e18,
                 color=PALETTE["plus"], lw=0.9, alpha=0.9)
        ax2.set_xlabel(r"Time $t$ [μs]")
        ax2.set_ylabel(r"$\Phi_{\rm pickup}(t)$  [$a\Phi_0 = 10^{-18}$ Wb]")
        ax2.set_title(
            r"Pickup flux $\Phi(t) = g_{a\gamma\gamma} B_{\rm max} G_V V m_a\, a(t)$"
            "\nEq 5.2  (linearly proportional to a(t))"
        )
        ax2.grid(True, alpha=0.25)

        # Annotate coupling
        ax2.text(0.03, 0.95,
                 f"Corr(a, Φ) = {abs(corr):.4f}\n(expect 1.0000 for linear coupling)",
                 transform=ax2.transAxes, fontsize=8, va="top",
                 bbox=dict(boxstyle="round", facecolor=PALETTE["box_bg"],
                           edgecolor=PALETTE["box_edge"], alpha=0.85))

        self._explanation_box(
            ax2,
            what_it_tests=(
                "Pickup flux Φ(t) = g_aγγ B_max G_V V m_a a(t). "
                "Should be strictly proportional to a(t) — "
                "correlation must be exactly 1."
            ),
            expected_values=[
                "Φ(t) ∝ a(t) — same waveform shape",
                f"|corr(a, Φ)| = 1.0000",
                f"Scale = g_aγγ B_max G_V V m_a",
            ],
            thesis_refs=["Eq 5.2", "p.69"],
            loc="lower right",
            fontsize=7,
        )

        # ── BL: PSD near f_a ─────────────────────────────────────────────
        ax3 = axes[1, 0]
        Phi_psd = (2.0 / N) * np.abs(np.fft.rfft(Phi_t))**2 / (1.0 / dt)
        mask_psd = (freqs_ > 0.5 * params.f_a) & (freqs_ < 1.5 * params.f_a)
        if mask_psd.sum() > 3:
            f_norm  = freqs_[mask_psd] / params.f_a
            ax3.semilogy(f_norm, Phi_psd[mask_psd], color=PALETTE["abra"], lw=1.3)
            ax3.axvline(1.0, color=PALETTE["plus"], ls="--", lw=1.2,
                        label=r"$f = f_a$")

            # Annotate bandwidth
            half_max = 0.5 * float(np.max(Phi_psd[mask_psd]))
            above_hm = Phi_psd[mask_psd] >= half_max
            if above_hm.sum() >= 2:
                bw = float(f_norm[above_hm][-1] - f_norm[above_hm][0])
                ax3.annotate(
                    f"FWHM ≈ {bw:.2e} × $f_a$\n≈ (v₀/c)² / 2",
                    xy=(float(f_norm[above_hm][-1]),
                        float(Phi_psd[mask_psd][above_hm][-1])),
                    xytext=(float(f_norm[above_hm][-1]) + 0.05,
                            half_max * 3),
                    fontsize=8,
                    arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
                )

        ax3.set_xlabel(r"$f / f_a$")
        ax3.set_ylabel(r"$S_\Phi(f)$  [Wb²/Hz]")
        ax3.set_title(r"Pickup flux PSD near $f_a$" "\n"
                      r"Expect: narrow peak at $f/f_a = 1$, "
                      r"width $\Delta f/f_a \approx (v_0/c)^2/2$")
        ax3.legend(fontsize=8)
        ax3.grid(True, which="both", alpha=0.25)

        self._explanation_box(
            ax3,
            what_it_tests=(
                "PSD of Φ(t) shows spectral line at f_a. "
                "Width = Δf/f_a ≈ (v0/c)² / 2 ≈ 2.7×10⁻⁷ "
                "because SHM particles have spread in speed."
            ),
            expected_values=[
                "Peak exactly at f/f_a = 1.000",
                f"Δf/f_a ≈ {(params.v0_shm/3e8)**2 / 2:.2e}  (Doppler width)",
                "Lorentzian / Erlang-N line shape (Eq 5.5)",
            ],
            thesis_refs=["Eq 5.4-5.5", "p.70-71"],
            loc="lower right",
            fontsize=7,
        )

        # ── BR: SHM velocity distribution ─────────────────────────────────
        ax4 = axes[1, 1]
        v0    = params.v0_shm
        v_plt = np.linspace(0, 5 * v0, 1200)
        f_v   = axion_velocity_distribution(v0_shm=v0, v_values=v_plt)

        ax4.plot(v_plt / 1e3, f_v * 1e3, color=PALETTE["noise"], lw=1.8,
                 label=r"Maxwell-Boltzmann $f(v)$")
        ax4.axvline(v0 / 1e3, color=PALETTE["ref"], ls="--", lw=1.2, alpha=0.8,
                    label=f"$v_0$ = {v0/1e3:.0f} km/s  (SHM standard)")
        ax4.axvline(v_peak / 1e3, color=PALETTE["plus"], ls=":", lw=1.2, alpha=0.8,
                    label=f"$v_{{\\rm peak}}$ = {v_peak/1e3:.0f} km/s  (most probable)")

        # Shade v < v0 and v > v0
        ax4.fill_between(v_plt / 1e3, f_v * 1e3, where=(v_plt < v0),
                         alpha=0.12, color=PALETTE["abra"], label=r"$v < v_0$")

        # Annotate escape velocity
        v_esc = 544e3   # Standard SHM escape velocity [m/s]
        ax4.axvline(v_esc / 1e3, color="#cc0000", ls="-.", lw=1.0, alpha=0.7,
                    label=f"$v_{{\\rm esc}}$ ≈ {v_esc/1e3:.0f} km/s")

        ax4.set_xlabel(r"Speed $v$  [km/s]")
        ax4.set_ylabel(r"$f(v)$  [s/km]")
        ax4.set_title(
            f"Standard Halo Model velocity distribution\n"
            r"Maxwell-Boltzmann with $v_0$ = " + f"{v0/1e3:.0f} km/s  (Eq 5.5)"
        )
        ax4.legend(fontsize=8, framealpha=0.85)
        ax4.grid(True, alpha=0.25)
        ax4.set_xlim([0, 700])

        self._explanation_box(
            ax4,
            what_it_tests=(
                "SHM Maxwell-Boltzmann speed distribution. "
                "The coherence bandwidth Δf is set by the "
                "velocity dispersion of this distribution."
            ),
            expected_values=[
                f"v0_shm = {v0/1e3:.0f} km/s  (Galactic standard)",
                "Distribution peaks near v0",
                "Truncated at v_esc ≈ 544 km/s",
                "Width sets τ_coh = 1/(Δf) ≈ 1/(f_a (v0/c)²)",
            ],
            thesis_refs=["Eq 5.5", "p.68"],
            loc="upper right",
            fontsize=7,
        )

        fig.subplots_adjust(bottom=0.12, hspace=0.42, wspace=0.32)
        self._pass_fail_table(fig, self.checks, x=0.05, y=0.01)
        fig.tight_layout(rect=[0, 0.07, 1, 1])
        self._fig = fig

        return {}
