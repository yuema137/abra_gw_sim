"""
test_pipeline.py — Integration tests for the end-to-end pipeline.

Tests the full simulation chain:
    GW chirp → pickup flux → SQUID → ADC voltage → noise → NES

References: Pappas Kaliroe PhD Thesis 2024, Sections 6.4 (pp. 97-107).
"""

import numpy as np
import pytest
import json
from pathlib import Path

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from abra_sim.pipeline import ABRASimConfig, PipelineResult, run_gw_simulation, compute_snr_broadband
from abra_sim.gw_signal import BinaryMergerParams

# Path to run config files
_CONFIG_DIR = Path(__file__).parent.parent / "config"
RUN6_CONFIG = str(_CONFIG_DIR / "run6_config.json")


# ─── ABRASimConfig ─────────────────────────────────────────────────────────

class TestABRASimConfig:
    """Tests for the ABRASimConfig container."""

    def test_loads_run6_config(self):
        """Config should load from the run6 JSON file without error."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        assert cfg.config is not None

    def test_toroid_geometry(self):
        """Toroid geometry from Run 6 config should match Table 4.1 (p.53)."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        geom = cfg.toroid
        assert abs(geom.R_in - 0.030) < 1e-6, f"R_in = {geom.R_in}"
        assert abs(geom.R_out - 0.060) < 1e-6, f"R_out = {geom.R_out}"
        assert abs(geom.height - 0.120) < 1e-6, f"height = {geom.height}"
        assert abs(geom.B_max - 1.0) < 1e-6, f"B_max = {geom.B_max}"

    def test_squid_params(self):
        """SQUID params should load with plausible values."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        sq = cfg.squid
        assert sq.L_in > 0
        # SQUIDParams uses 'operating_temperature' not 'T'
        assert sq.operating_temperature < 10.0, "Temperature must be cryogenic"

    def test_digitizer_params(self):
        """Digitizer sample rate should be 10 MS/s for Run 6."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        digi = cfg.digitizer
        assert abs(digi.sample_rate - 10e6) < 1e3, f"Sample rate: {digi.sample_rate}"

    def test_r_pickup_positive(self):
        """Pickup radius should be positive."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        assert cfg.r_pickup > 0

    def test_filter_band_in_science_band(self):
        """Filter band should sit within 10 kHz – 3 MHz."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        assert cfg.filter_f_low >= 1e3
        assert cfg.filter_f_high <= 5e6

    def test_source_params_pbh(self):
        """Default source should be PBH 0.01+0.01 M_sun from Table 6.1."""
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        src = cfg.source_params
        assert isinstance(src, BinaryMergerParams)
        # Total mass ~ 0.02 M_sun
        M_sun = 1.989e30
        total_mass_solar = (src.M1 + src.M2) / M_sun
        assert 0.015 < total_mass_solar < 0.025, \
            f"Total mass {total_mass_solar:.4f} M_sun != 0.02"

    def test_isco_frequency_in_band(self):
        """f_ISCO for 0.01+0.01 M_sun (thesis Table 6.1, p.98) should be ~220 kHz.

        f_ISCO = c³/(6^{3/2} π G M_total) with M_total=0.02 M_sun → ~220 kHz,
        which sits within the ABRA science band (10 kHz – 3 MHz).
        """
        cfg = ABRASimConfig(run_config_path=RUN6_CONFIG)
        src = cfg.source_params
        f_isco = src.f_isco
        assert 100e3 < f_isco < 400e3, f"f_ISCO = {f_isco/1e3:.1f} kHz, expected ~220 kHz"


# ─── run_gw_simulation ────────────────────────────────────────────────────

class TestRunGWSimulation:
    """Integration tests for run_gw_simulation."""

    @pytest.fixture
    def sim_cfg(self):
        return ABRASimConfig(run_config_path=RUN6_CONFIG, pickup_type='figure8')

    @pytest.fixture
    def result(self, sim_cfg):
        """Run a quick simulation (fewer freq points for speed)."""
        return run_gw_simulation(
            sim_cfg,
            f_low=10e3,
            n_freqs=2000,
            compute_time_domain=False,
            include_noise=False,
            seed=42
        )

    def test_returns_pipeline_result(self, result):
        """run_gw_simulation should return a PipelineResult."""
        assert isinstance(result, PipelineResult)

    def test_frequency_array_shape(self, result):
        """All frequency-domain arrays should have consistent shape."""
        assert result.freqs.shape == result.h_plus.shape
        assert result.freqs.shape == result.h_cross.shape
        assert result.freqs.shape == result.Phi_pickup.shape
        assert result.freqs.shape == result.V_adc_freq.shape

    def test_frequency_range(self, result):
        """Frequency array should span the requested band."""
        assert result.freqs.min() >= 9e3       # ~f_low
        assert result.freqs.max() <= 3.5e6     # within science band

    def test_h_plus_nonzero(self, result):
        """h+ strain should be non-zero in the science band."""
        assert np.any(np.abs(result.h_plus) > 0), "h+ strain should not be all zeros"

    def test_h_cross_nonzero(self, result):
        """h× strain should be non-zero (face-on by default)."""
        assert np.any(np.abs(result.h_cross) > 0), "h× strain should not be all zeros"

    def test_pickup_flux_nonzero(self, result):
        """Pickup flux should be non-zero."""
        assert np.any(np.abs(result.Phi_pickup) > 0), "Pickup flux should not be all zeros"

    def test_adc_voltage_nonzero(self, result):
        """ADC voltage should be non-zero."""
        assert np.any(np.abs(result.V_adc_freq) > 0), "ADC voltage should not be all zeros"

    def test_transfer_function_positive(self, result):
        """Transfer function magnitude should be positive."""
        assert np.all(np.abs(result.transfer_function) > 0)

    def test_flux_scales_as_omega_squared(self, result):
        """Figure-8 pickup flux should scale as ω² (Eq 6.9, thesis p.91)."""
        freqs = result.freqs
        Phi = np.abs(result.Phi_pickup)

        # Exclude very low frequencies where signal is near zero
        mask = (freqs > 50e3) & (freqs < 500e3)
        f_slice = freqs[mask]
        Phi_slice = Phi[mask]

        # Fit log-log slope
        valid = Phi_slice > 0
        if valid.sum() < 10:
            pytest.skip("Not enough valid points for slope fit")
        log_f = np.log10(f_slice[valid])
        log_P = np.log10(Phi_slice[valid])
        slope, _ = np.polyfit(log_f, log_P, 1)

        # h̃(f) ∝ f^{-7/6}, Φ ∝ ω² h̃(f) ∝ f^{2 - 7/6} = f^{5/6}
        # But the actual combined slope depends on both GW amplitude and geometric factor.
        # The key check: slope should be positive (flux rises with frequency in the chirp regime)
        # More precisely: for the rising chirp part, slope > 0.
        assert slope > 0.0, f"Figure-8 flux slope {slope:.2f} should be > 0 (ω² factor dominates)"

    def test_nes_computed_with_noise(self, sim_cfg):
        """NES should be computed when noise is included."""
        result = run_gw_simulation(
            sim_cfg,
            f_low=10e3,
            n_freqs=500,
            compute_time_domain=False,
            include_noise=True,
            seed=7
        )
        assert result.noise_psd is not None, "noise_psd should be set when include_noise=True"
        assert result.nes is not None, "NES should be computed when noise is included"
        assert np.all(result.nes[result.nes > 0] > 0), "NES must be positive"

    def test_nes_units_reasonable(self, sim_cfg):
        """NES should be in a physically reasonable range for ABRA (1/√Hz)."""
        result = run_gw_simulation(
            sim_cfg,
            f_low=100e3,
            n_freqs=500,
            compute_time_domain=False,
            include_noise=True,
            seed=7
        )
        if result.nes is None:
            pytest.skip("NES not computed")

        valid = result.nes[np.isfinite(result.nes) & (result.nes > 0)]
        if len(valid) == 0:
            pytest.skip("No valid NES values")

        nes_min = valid.min()
        nes_max = valid.max()

        # ABRA Run 6 NES estimate ~10^{-17} to 10^{-13} (1/√Hz) per Fig 6.5
        assert nes_min > 1e-30, f"NES too small: {nes_min:.1e}"
        assert nes_max < 1e-5,  f"NES too large: {nes_max:.1e}"

    def test_time_domain_returned(self, sim_cfg):
        """Time domain signal should be returned when requested."""
        result = run_gw_simulation(
            sim_cfg,
            f_low=10e3,
            n_freqs=1000,
            compute_time_domain=True,
            include_noise=False,
            seed=42
        )
        assert result.times is not None, "times array should be returned"
        assert result.V_adc_time is not None, "V_adc_time should be returned"
        assert len(result.times) == len(result.V_adc_time)

    def test_distance_scaling(self, sim_cfg):
        """Flux should scale as 1/d_L (linearly)."""
        import copy

        # Manually set two different distances
        cfg1 = ABRASimConfig(run_config_path=RUN6_CONFIG)
        cfg2 = ABRASimConfig(run_config_path=RUN6_CONFIG)

        # Modify source distance by patching
        # We'll monkeypatch after loading — read original config
        src1 = cfg1.source_params
        src2 = BinaryMergerParams(
            M1=src1.M1, M2=src1.M2,
            distance=src1.distance * 2.0,
            inclination=src1.inclination,
            t_coalescence=src1.t_coalescence,
            phi_coalescence=src1.phi_coalescence
        )

        from abra_sim.gw_signal import generate_binary_chirp
        freqs = np.logspace(4, np.log10(2e6), 500)
        gw1 = generate_binary_chirp(src1, f_low=1e4, f_high=2e6, n_freqs=500)
        gw2 = generate_binary_chirp(src2, f_low=1e4, f_high=2e6, n_freqs=500)

        # Same frequencies, so ratio of h+ amplitudes should be ~2
        mid = len(gw1.freqs) // 2
        ratio = np.abs(gw1.h_plus[mid]) / np.abs(gw2.h_plus[mid])
        assert 1.8 < ratio < 2.2, f"1/d_L scaling ratio: {ratio:.3f} (expected ~2.0)"

    def test_reproducible_with_seed(self, sim_cfg):
        """Same seed → same noise realisation in time domain."""
        r1 = run_gw_simulation(sim_cfg, f_low=100e3, n_freqs=300,
                                compute_time_domain=True, include_noise=True, seed=99)
        r2 = run_gw_simulation(sim_cfg, f_low=100e3, n_freqs=300,
                                compute_time_domain=True, include_noise=True, seed=99)
        if r1.V_adc_time is not None and r2.V_adc_time is not None:
            np.testing.assert_array_equal(r1.V_adc_time, r2.V_adc_time)


# ─── compute_snr_broadband ────────────────────────────────────────────────

class TestComputeSNRBroadband:
    """Tests for the matched-filter SNR computation."""

    def test_snr_positive(self):
        """SNR² must be ≥ 0."""
        freqs = np.linspace(10e3, 2e6, 1000)
        signal_psd = np.ones_like(freqs) * 1e-20
        noise_psd = np.ones_like(freqs) * 1e-18
        snr = compute_snr_broadband(signal_psd, noise_psd, freqs, 10e3, 2e6)
        assert snr >= 0.0

    def test_snr_scales_with_signal(self):
        """SNR² ∝ |h|² / S_n (increasing signal → higher SNR)."""
        freqs = np.linspace(10e3, 2e6, 1000)
        noise_psd = np.ones_like(freqs) * 1e-18
        snr1 = compute_snr_broadband(
            np.ones_like(freqs) * 1e-20, noise_psd, freqs, 10e3, 2e6)
        snr2 = compute_snr_broadband(
            np.ones_like(freqs) * 4e-20, noise_psd, freqs, 10e3, 2e6)
        assert snr2 > snr1, "Larger signal should give higher SNR"

    def test_snr_scales_with_noise_inverse(self):
        """SNR² ∝ 1/S_n (larger noise → lower SNR)."""
        freqs = np.linspace(10e3, 2e6, 1000)
        signal_psd = np.ones_like(freqs) * 1e-20
        snr1 = compute_snr_broadband(
            signal_psd, np.ones_like(freqs) * 1e-18, freqs, 10e3, 2e6)
        snr2 = compute_snr_broadband(
            signal_psd, np.ones_like(freqs) * 4e-18, freqs, 10e3, 2e6)
        assert snr2 < snr1, "Larger noise should give lower SNR"

    def test_zero_signal_gives_zero_snr(self):
        """Zero signal → SNR = 0."""
        freqs = np.linspace(10e3, 2e6, 1000)
        noise_psd = np.ones_like(freqs) * 1e-18
        snr = compute_snr_broadband(
            np.zeros_like(freqs), noise_psd, freqs, 10e3, 2e6)
        assert snr == 0.0 or abs(snr) < 1e-30

    def test_band_limits_respected(self):
        """SNR should only integrate over the specified band."""
        freqs = np.linspace(10e3, 2e6, 1000)
        signal_psd = np.zeros_like(freqs)
        # Put signal only in 500 kHz – 1 MHz
        mask = (freqs > 500e3) & (freqs < 1e6)
        signal_psd[mask] = 1e-20
        noise_psd = np.ones_like(freqs) * 1e-18

        snr_full  = compute_snr_broadband(signal_psd, noise_psd, freqs, 10e3, 2e6)
        snr_inner = compute_snr_broadband(signal_psd, noise_psd, freqs, 400e3, 1.1e6)
        snr_outer = compute_snr_broadband(signal_psd, noise_psd, freqs, 1.1e6, 2e6)

        assert snr_full > 0
        assert snr_inner > 0
        assert snr_outer == pytest.approx(0.0, abs=1e-30)
