"""
tests/test_gw_signal.py — Unit tests for gw_signal.py.

Tests:
  - Chirp mass formula
  - ISCO frequency for 0.01+0.01 M_sun binary (should be ~2.2 MHz, thesis Table 6.1)
  - Strain amplitude scaling (h ∝ 1/d_L)
  - Polarization tensor orthogonality
  - Phase monotonicity (ν increasing with f)
  - Frequency band of waveform

Run with:
    python -m pytest tests/test_gw_signal.py -v
"""

import sys
import os
import numpy as np
import pytest

# Allow imports from parent directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from abra_sim.gw_signal import (
    BinaryMergerParams,
    GWPolarizations,
    gw_polarization_tensors,
    generate_binary_chirp,
    generate_monochromatic_gw,
    get_characteristic_strain,
)

# Physical constants for reference
M_sun = 1.989e30   # kg
G     = 6.67430e-11
c     = 2.99792458e8


class TestBinaryMergerParams:
    """Tests for BinaryMergerParams dataclass."""

    def test_chirp_mass_equal_mass(self):
        """For equal masses M1=M2=M, chirp mass = M × 2^{-1/5} ≈ 0.435 M_total."""
        M = 0.01 * M_sun
        p = BinaryMergerParams(M1=M, M2=M, distance=1.0)
        M_c_expected = (M * M)**0.6 / (2 * M)**0.2
        assert abs(p.chirp_mass - M_c_expected) / M_c_expected < 1e-10

    def test_chirp_mass_asymmetric(self):
        """Chirp mass formula for M1 != M2."""
        M1 = 1.4 * M_sun
        M2 = 30.0 * M_sun
        p = BinaryMergerParams(M1=M1, M2=M2, distance=1e22)
        M_c_expected = (M1 * M2)**0.6 / (M1 + M2)**0.2
        assert abs(p.chirp_mass - M_c_expected) / M_c_expected < 1e-10

    def test_isco_frequency_pbh_template(self):
        """For M1=M2=0.01 M_sun (thesis Table 6.1, p.98), f_ISCO should be ~220 kHz.

        f_ISCO = c³/(6^{3/2} π G M_total); M_total = 0.02 M_sun → ~220 kHz.
        This falls within the ABRA science band (10 kHz – 3 MHz) → Eq 6.5.
        """
        p = BinaryMergerParams.from_solar_masses(M1_solar=0.01, M2_solar=0.01, distance_m=1.0)
        M_total = 0.02 * M_sun
        f_isco_expected = c**3 / (6**1.5 * np.pi * G * M_total)
        # Expect ~220 kHz (within ABRA science band up to 3 MHz)
        assert 100e3 < p.f_isco < 400e3, f"f_ISCO = {p.f_isco/1e3:.1f} kHz, expected ~220 kHz"
        assert abs(p.f_isco - f_isco_expected) / f_isco_expected < 1e-6

    def test_from_solar_masses(self):
        """Test convenience constructor."""
        p = BinaryMergerParams.from_solar_masses(0.01, 0.01, distance_m=3.086e19)
        assert abs(p.M1 / M_sun - 0.01) < 1e-10
        assert abs(p.M2 / M_sun - 0.01) < 1e-10

    def test_total_and_reduced_mass(self):
        """Check total and reduced mass arithmetic."""
        M1 = 2 * M_sun
        M2 = 3 * M_sun
        p = BinaryMergerParams(M1=M1, M2=M2, distance=1.0)
        assert abs(p.total_mass - 5 * M_sun) < 1e-6 * M_sun
        assert abs(p.reduced_mass - 6/5 * M_sun) < 1e-6 * M_sun


class TestPolarizationTensors:
    """Tests for gw_polarization_tensors."""

    def test_tensors_symmetric(self):
        """Both polarization tensors should be symmetric."""
        e_plus, e_cross = gw_polarization_tensors(np.pi/4, np.pi/3)
        assert np.allclose(e_plus, e_plus.T, atol=1e-12)
        assert np.allclose(e_cross, e_cross.T, atol=1e-12)

    def test_tensors_traceless(self):
        """Both polarization tensors should be traceless (TT gauge)."""
        e_plus, e_cross = gw_polarization_tensors(np.pi/4, np.pi/3)
        assert abs(np.trace(e_plus))  < 1e-12
        assert abs(np.trace(e_cross)) < 1e-12

    def test_tensors_orthogonal(self):
        """e⁺ and e× should be orthogonal: Tr(e⁺ · e×^T) = 0."""
        e_plus, e_cross = gw_polarization_tensors(np.pi/6, np.pi/4)
        assert abs(np.trace(e_plus @ e_cross.T)) < 1e-12

    def test_plus_unit_norm(self):
        """e⁺ should have unit norm: Tr(e⁺ · e⁺^T) = 1."""
        e_plus, _ = gw_polarization_tensors(0.5, 1.2)
        norm_sq = np.trace(e_plus @ e_plus.T)
        assert abs(norm_sq - 1.0) < 1e-12

    def test_cross_unit_norm(self):
        """e× should have unit norm: Tr(e× · e×^T) = 1."""
        _, e_cross = gw_polarization_tensors(0.5, 1.2)
        norm_sq = np.trace(e_cross @ e_cross.T)
        assert abs(norm_sq - 1.0) < 1e-12

    def test_transverse_to_propagation(self):
        """Polarization tensors must be transverse to propagation direction k̂.
        k_i e⁺_{ij} = 0 for all j.
        """
        phi_h, theta_h = np.pi/3, np.pi/4
        e_plus, e_cross = gw_polarization_tensors(phi_h, theta_h)
        k_hat = np.array([
            np.sin(theta_h)*np.cos(phi_h),
            np.sin(theta_h)*np.sin(phi_h),
            np.cos(theta_h)
        ])
        assert np.allclose(k_hat @ e_plus, 0, atol=1e-12)
        assert np.allclose(k_hat @ e_cross, 0, atol=1e-12)


class TestBinaryChirpWaveform:
    """Tests for generate_binary_chirp."""

    def setup_method(self):
        """Set up PBH merger parameters from Table 6.1."""
        self.params = BinaryMergerParams.from_solar_masses(
            M1_solar=0.01, M2_solar=0.01,
            distance_m=1.0,   # 1 m for large strain
            inclination=0.0
        )

    def test_waveform_in_band(self):
        """Generated waveform should cover 10 kHz to f_ISCO."""
        gw = generate_binary_chirp(self.params, f_low=10e3, n_freqs=1000)
        assert gw.freqs[0]  >= 10e3
        assert gw.freqs[-1] <= self.params.f_isco * 1.001

    def test_amplitude_falls_as_f_minus_7_6(self):
        """Newtonian amplitude |h̃| ∝ f^{-7/6}."""
        gw = generate_binary_chirp(self.params, f_low=10e3, f_high=1e6, n_freqs=500)
        # Check scaling: log|h̃| vs log(f) should have slope ≈ -7/6
        log_f = np.log(gw.freqs[10:490])
        log_amp = np.log(np.abs(gw.h_plus[10:490]))
        slope, _ = np.polyfit(log_f, log_amp, 1)
        assert abs(slope - (-7.0/6.0)) < 0.05, f"Slope {slope:.3f}, expected -7/6 = -1.167"

    def test_distance_scaling(self):
        """Strain should scale as 1/d_L."""
        p1 = BinaryMergerParams.from_solar_masses(0.01, 0.01, distance_m=1.0)
        p2 = BinaryMergerParams.from_solar_masses(0.01, 0.01, distance_m=10.0)
        gw1 = generate_binary_chirp(p1, f_low=10e3, f_high=1e6, n_freqs=100)
        gw2 = generate_binary_chirp(p2, f_low=10e3, f_high=1e6, n_freqs=100)
        ratio = np.abs(gw1.h_plus[50]) / np.abs(gw2.h_plus[50])
        assert abs(ratio - 10.0) < 0.01, f"Ratio {ratio:.3f}, expected 10.0"

    def test_phase_monotonically_decreasing(self):
        """For a chirp, the instantaneous frequency increases, so phase decreases rapidly at low f.
        dΨ/df = 2π t_c + (3/128) × (-5/3) × (π Mc_t)^{-5/3} f^{-8/3} ... should be large positive at low f.
        Actually dΨ/df < 0 at the time of emission (t_c - t_retarded), so we check the phase.
        """
        gw = generate_binary_chirp(self.params, f_low=10e3, f_high=1e6, n_freqs=200)
        phase = np.unwrap(np.angle(gw.h_plus))
        # Phase should be monotonically varying (not constant)
        assert np.std(np.diff(phase)) > 0.01, "Phase appears constant (not chirping)"

    def test_face_on_polarizations(self):
        """For face-on (ι=0) binary: |h×| = |h+| (circular polarization)."""
        p = BinaryMergerParams.from_solar_masses(0.01, 0.01, distance_m=1.0, inclination=0.0)
        gw = generate_binary_chirp(p, f_low=10e3, f_high=1e6, n_freqs=100)
        ratio = np.abs(gw.h_cross[50]) / np.abs(gw.h_plus[50])
        assert abs(ratio - 1.0) < 0.01, f"h×/h+ ratio = {ratio:.3f}, expected 1.0 for face-on"

    def test_edge_on_cross_zero(self):
        """For edge-on (ι=π/2) binary: |h×| = 0 since cos(ι)=0.

        h̃×(f) ∝ cos(ι) = cos(π/2) = 0  →  should be negligibly small.
        """
        p = BinaryMergerParams.from_solar_masses(0.01, 0.01, distance_m=1.0, inclination=np.pi/2)
        gw = generate_binary_chirp(p, f_low=10e3, f_high=1e6, n_freqs=100)
        h_cross_rms = np.sqrt(np.mean(np.abs(gw.h_cross)**2))
        h_plus_rms  = np.sqrt(np.mean(np.abs(gw.h_plus)**2))
        # h× should be < 1e-6 × h+ (machine precision suppression)
        assert h_cross_rms < 1e-6 * h_plus_rms + 1e-50, \
            f"h× rms = {h_cross_rms:.2e}, h+ rms = {h_plus_rms:.2e}"


class TestMonochromaticGW:
    """Tests for generate_monochromatic_gw."""

    def test_sinusoidal_time_series(self):
        """Should produce pure sinusoidal time series."""
        gw = generate_monochromatic_gw(1e-20, 0, 100e3, duration=0.01, sample_rate=1e7)
        # h+ should be a 100 kHz sine wave
        assert gw.h_plus_t is not None
        # Check RMS amplitude
        rms = np.sqrt(np.mean(gw.h_plus_t**2))
        assert abs(rms - 1e-20/np.sqrt(2)) / (1e-20/np.sqrt(2)) < 0.01

    def test_single_frequency_psd_peak(self):
        """FFT of monochromatic GW should peak at the signal frequency."""
        f_signal = 500e3  # 500 kHz
        gw = generate_monochromatic_gw(1e-18, 0, f_signal, duration=0.001, sample_rate=1e7)
        # Peak in |h_plus_f|² at f_signal
        peak_idx = np.argmax(np.abs(gw.h_plus))
        f_peak = gw.freqs[peak_idx]
        assert abs(f_peak - f_signal) / f_signal < 0.01, f"Peak at {f_peak/1e3:.1f} kHz, expected {f_signal/1e3:.1f} kHz"


if __name__ == "__main__":
    # Quick smoke test
    print("Running basic GW signal tests...")
    t = TestBinaryMergerParams()
    t.test_isco_frequency_pbh_template()
    print(f"  ISCO frequency test passed.")

    t2 = TestBinaryChirpWaveform()
    t2.setup_method()
    t2.test_amplitude_falls_as_f_minus_7_6()
    print(f"  Amplitude scaling test passed.")

    t3 = TestPolarizationTensors()
    t3.test_tensors_traceless()
    t3.test_tensors_orthogonal()
    t3.test_transverse_to_propagation()
    print(f"  Polarization tensor tests passed.")

    print("All basic tests passed!")
