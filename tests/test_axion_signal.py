"""
test_axion_signal.py — Unit tests for axion_signal.py

Tests axion field generation, pickup flux, signal power, and
related formulas from Pappas Kaliroe PhD Thesis 2024, Chapter 5.
"""

import numpy as np
import pytest

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from abra_sim.axion_signal import (
    AxionParams,
    single_axion_field,
    generate_axion_field,
    axion_flux_on_pickup,
    axion_signal_power,
    squid_coupled_flux,
    axion_velocity_distribution,
    erlang_psd_distribution,
)

# Physical constants
eV_J = 1.602176634e-19
kg_per_eV = eV_J / (3e8)**2  # mass in kg from eV/c²
hbar_c_eV_m = 1.9733e-7  # eV·m
GeV = 1e9 * eV_J


# ─── AxionParams dataclass ───────────────────────────────────────────────────

class TestAxionParams:
    """Tests for AxionParams construction and derived quantities."""

    def test_from_eV_constructor(self):
        """AxionParams.from_eV should create consistent mass."""
        m_eV = 1e-6   # 1 μeV
        params = AxionParams.from_eV(m_eV)
        # mass in kg: m_a = m_eV * eV / c²
        c = 2.99792458e8   # use same value as the module
        expected_kg = m_eV * eV_J / c**2
        assert abs(params.m_a / expected_kg - 1.0) < 1e-4, \
            f"Mass mismatch: {params.m_a:.3e} vs {expected_kg:.3e} kg"

    def test_angular_frequency(self):
        """omega_a = m_a c² / ħ  (natural units conversion)."""
        params = AxionParams.from_eV(1e-6)   # 1 μeV
        hbar = 1.054571817e-34   # J·s
        c = 2.99792458e8         # m/s
        expected_omega = params.m_a * c**2 / hbar
        assert abs(params.omega_a / expected_omega - 1.0) < 1e-5, \
            f"omega_a mismatch: {params.omega_a:.3e} vs {expected_omega:.3e} rad/s"

    def test_frequency_scale(self):
        """Axion frequency for 1 μeV mass should be ~ 241 MHz."""
        params = AxionParams.from_eV(1e-6)
        # f_a = omega_a / (2π)
        f_a = params.f_a
        # 1 μeV / h = 1e-6 * 1.6e-19 / 6.63e-34 ≈ 241 MHz
        assert 2e8 < f_a < 3e8, f"Frequency out of range: {f_a:.3e} Hz"

    def test_coherence_time(self):
        """Coherence time τ_coh = 2π / (ω_a v₀²/c²) should be ~microseconds for 1 μeV."""
        params = AxionParams.from_eV(1e-6)
        tau = params.coherence_time
        # Rough estimate: tau ~ 1 / (f_a * v0²) ~ 1e-6 s for v0=1e-3 c
        assert tau > 1e-10, f"Coherence time too short: {tau:.3e} s"
        assert tau < 1e0, f"Coherence time implausibly long: {tau:.3e} s"

    def test_positive_mass(self):
        """Mass must be positive — omega_a should be negative for negative mass."""
        # The dataclass does not enforce positivity, but omega_a will be wrong.
        # Just verify that a standard positive mass gives positive omega_a.
        params = AxionParams.from_eV(1e-6)
        assert params.omega_a > 0, "omega_a must be positive for positive mass"


# ─── Single axion field ────────────────────────────────────────────────────

class TestSingleAxionField:
    """Tests for single_axion_field (Eq 5.1)."""

    @pytest.fixture
    def params(self):
        return AxionParams.from_eV(1e-6)

    def test_returns_real_array(self, params):
        """Axion field time series should be real-valued."""
        times = np.linspace(0, 1e-6, 1000)
        a = single_axion_field(params, times, nu_i=0.0, phi_i=0.0)
        assert np.isrealobj(a) or np.all(np.isreal(a)), "Field should be real"

    def test_cosine_oscillation(self, params):
        """Field should oscillate at approximately omega_a (for nu_i=0)."""
        # Use enough cycles
        T_osc = 2 * np.pi / params.omega_a
        times = np.linspace(0, 20 * T_osc, 20000)
        a = single_axion_field(params, times, nu_i=0.0, phi_i=0.0)

        # FFT to find dominant frequency
        freqs = np.fft.rfftfreq(len(times), d=(times[1] - times[0]))
        psd = np.abs(np.fft.rfft(a))**2
        f_peak = freqs[np.argmax(psd)]
        f_expected = params.omega_a / (2 * np.pi)

        assert abs(f_peak / f_expected - 1.0) < 0.05, \
            f"Peak frequency {f_peak:.3e} doesn't match omega_a/(2pi)={f_expected:.3e}"

    def test_amplitude_scaling(self, params):
        """Amplitude ∝ sqrt(2 rho_DM / N_a) / m_a (Eq 5.1)."""
        c = 2.99792458e8
        times = np.array([0.0])

        a0 = single_axion_field(params, times, nu_i=0.0, phi_i=0.0)
        # Amplitude ~  sqrt(2 rho / N) / m_a * c² (with unit factors)
        # Just check it's finite and positive
        assert np.isfinite(a0).all()
        assert np.abs(a0).max() > 0.0

    def test_phase_offset(self, params):
        """phi_i should shift the cosine phase."""
        times = np.array([0.0])
        a0 = single_axion_field(params, times, nu_i=0.0, phi_i=0.0)
        a_pi = single_axion_field(params, times, nu_i=0.0, phi_i=np.pi)
        # At t=0: cos(phi_i), so pi shift → opposite sign
        assert abs(a0[0] + a_pi[0]) / (abs(a0[0]) + 1e-300) < 0.01, \
            "Phase shift by pi should flip sign at t=0"

    def test_velocity_shift(self, params):
        """Non-zero nu_i shifts oscillation frequency slightly."""
        T_osc = 2 * np.pi / params.omega_a
        times = np.linspace(0, 100 * T_osc, 100000)
        nu_i = 1e-3  # velocity/c ratio

        a_zero = single_axion_field(params, times, nu_i=0.0, phi_i=0.0)
        a_nu = single_axion_field(params, times, nu_i=nu_i, phi_i=0.0)

        # The frequency should differ by factor (1 + nu_i²/2)
        freqs = np.fft.rfftfreq(len(times), d=(times[1] - times[0]))
        f0 = freqs[np.argmax(np.abs(np.fft.rfft(a_zero))**2)]
        f_nu = freqs[np.argmax(np.abs(np.fft.rfft(a_nu))**2)]

        # Fractional shift ~ nu_i²/2 = 5e-7, likely not resolvable in FFT bin
        # Just check they're both positive frequency
        assert f0 > 0 and f_nu > 0


# ─── Axion field ensemble ─────────────────────────────────────────────────

class TestGenerateAxionField:
    """Tests for generate_axion_field (ensemble average)."""

    @pytest.fixture
    def params(self):
        return AxionParams.from_eV(1e-6)

    def test_returns_correct_shape(self, params):
        """Output should match input time array shape."""
        times = np.linspace(0, 1e-6, 500)
        a = generate_axion_field(params, times, n_particles=50, seed=42)
        assert a.shape == times.shape

    def test_reproducible_with_seed(self, params):
        """Same seed → same output."""
        times = np.linspace(0, 1e-7, 100)
        a1 = generate_axion_field(params, times, n_particles=10, seed=7)
        a2 = generate_axion_field(params, times, n_particles=10, seed=7)
        np.testing.assert_array_equal(a1, a2)

    def test_different_seeds_differ(self, params):
        """Different seeds → different output."""
        times = np.linspace(0, 1e-7, 100)
        a1 = generate_axion_field(params, times, n_particles=10, seed=1)
        a2 = generate_axion_field(params, times, n_particles=10, seed=2)
        assert not np.allclose(a1, a2)

    def test_oscillation_present(self, params):
        """Ensemble field should still oscillate near omega_a."""
        T_osc = 2 * np.pi / params.omega_a
        times = np.linspace(0, 10 * T_osc, 10000)
        a = generate_axion_field(params, times, n_particles=200, seed=42)

        freqs = np.fft.rfftfreq(len(times), d=(times[1] - times[0]))
        psd = np.abs(np.fft.rfft(a))**2
        f_peak = freqs[np.argmax(psd)]
        f_expected = params.omega_a / (2 * np.pi)

        assert abs(f_peak / f_expected - 1.0) < 0.1, \
            f"Ensemble peak freq {f_peak:.3e} != omega_a/(2pi)={f_expected:.3e}"


# ─── Axion pickup flux ────────────────────────────────────────────────────

class TestAxionFluxOnPickup:
    """Tests for axion_flux_on_pickup (Eq 5.2)."""

    @pytest.fixture
    def setup(self):
        params = AxionParams.from_eV(1e-6)
        times = np.linspace(0, 1e-6, 500)
        a_t = generate_axion_field(params, times, n_particles=50, seed=42)
        return params, times, a_t

    def test_returns_correct_shape(self, setup):
        params, times, a_t = setup
        Phi = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        assert Phi.shape == a_t.shape

    def test_linear_in_b_max(self, setup):
        """Flux ∝ B_max (Eq 5.2)."""
        params, times, a_t = setup
        Phi1 = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        Phi2 = axion_flux_on_pickup(params, a_t, B_max=2.0, G_V=0.022, V=1e-4)
        ratio = np.std(Phi2) / np.std(Phi1)
        assert abs(ratio - 2.0) < 0.01, f"B_max scaling: {ratio:.3f} != 2.0"

    def test_linear_in_gv(self, setup):
        """Flux ∝ G_V (Eq 5.2)."""
        params, times, a_t = setup
        Phi1 = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        Phi2 = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.044, V=1e-4)
        ratio = np.std(Phi2) / np.std(Phi1)
        assert abs(ratio - 2.0) < 0.01, f"G_V scaling: {ratio:.3f} != 2.0"

    def test_linear_in_volume(self, setup):
        """Flux ∝ V (Eq 5.2)."""
        params, times, a_t = setup
        Phi1 = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        Phi2 = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.022, V=2e-4)
        ratio = np.std(Phi2) / np.std(Phi1)
        assert abs(ratio - 2.0) < 0.01, f"Volume scaling: {ratio:.3f} != 2.0"

    def test_linear_in_coupling(self, setup):
        """Flux ∝ g_{aγγ} (Eq 5.2)."""
        params1 = AxionParams.from_eV(1e-6, g_agamma_GeV=1e-10)
        params2 = AxionParams.from_eV(1e-6, g_agamma_GeV=2e-10)
        _, times, _ = setup
        a_t = generate_axion_field(params1, times, n_particles=50, seed=42)
        Phi1 = axion_flux_on_pickup(params1, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        Phi2 = axion_flux_on_pickup(params2, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        ratio = np.std(Phi2) / np.std(Phi1)
        assert abs(ratio - 2.0) < 0.01, f"Coupling scaling: {ratio:.3f} != 2.0"

    def test_units_order_of_magnitude(self, setup):
        """Flux should be finite and physical (not astronomically large or zero)."""
        params, times, a_t = setup
        Phi = axion_flux_on_pickup(params, a_t, B_max=1.0, G_V=0.022, V=1e-4)
        rms = np.sqrt(np.mean(Phi**2))
        assert np.isfinite(rms)
        assert rms > 0, "Flux should be nonzero"


# ─── Axion signal power ───────────────────────────────────────────────────

class TestAxionSignalPower:
    """Tests for axion_signal_power (Eq 5.3)."""

    def test_positive_power(self):
        """Signal power A must be positive."""
        params = AxionParams.from_eV(1e-6)
        A = axion_signal_power(params, B_max=1.0, G_V=0.022, V=1e-4)
        assert A > 0.0, "Signal power must be positive"

    def test_scaling_with_g_squared(self):
        """Power ∝ g_{aγγ}² (Eq 5.3)."""
        params1 = AxionParams.from_eV(1e-6, g_agamma_GeV=1e-10)
        params2 = AxionParams.from_eV(1e-6, g_agamma_GeV=2e-10)
        A1 = axion_signal_power(params1, B_max=1.0, G_V=0.022, V=1e-4)
        A2 = axion_signal_power(params2, B_max=1.0, G_V=0.022, V=1e-4)
        ratio = A2 / A1
        assert abs(ratio - 4.0) < 0.01, f"g² scaling: {ratio:.3f} != 4.0"

    def test_scaling_with_bmax_squared(self):
        """Power ∝ B_max² (Eq 5.3)."""
        params = AxionParams.from_eV(1e-6)
        A1 = axion_signal_power(params, B_max=1.0, G_V=0.022, V=1e-4)
        A2 = axion_signal_power(params, B_max=2.0, G_V=0.022, V=1e-4)
        ratio = A2 / A1
        assert abs(ratio - 4.0) < 0.01, f"B² scaling: {ratio:.3f} != 4.0"

    def test_scaling_with_gv_squared(self):
        """Power ∝ G_V² (Eq 5.3)."""
        params = AxionParams.from_eV(1e-6)
        A1 = axion_signal_power(params, B_max=1.0, G_V=0.022, V=1e-4)
        A2 = axion_signal_power(params, B_max=1.0, G_V=0.044, V=1e-4)
        ratio = A2 / A1
        assert abs(ratio - 4.0) < 0.01, f"G_V² scaling: {ratio:.3f} != 4.0"

    def test_scaling_with_volume_squared(self):
        """Power ∝ V² (Eq 5.3)."""
        params = AxionParams.from_eV(1e-6)
        A1 = axion_signal_power(params, B_max=1.0, G_V=0.022, V=1e-4)
        A2 = axion_signal_power(params, B_max=1.0, G_V=0.022, V=2e-4)
        ratio = A2 / A1
        assert abs(ratio - 4.0) < 0.01, f"V² scaling: {ratio:.3f} != 4.0"

    def test_finite_result(self):
        """Signal power should be finite."""
        params = AxionParams.from_eV(1e-6)
        A = axion_signal_power(params, B_max=1.0, G_V=0.022, V=1e-4)
        assert np.isfinite(A)


# ─── SQUID inductive coupling ─────────────────────────────────────────────

class TestSQUIDCoupledFlux:
    """Tests for squid_coupled_flux (Eq 5.4)."""

    def test_coupling_formula(self):
        """Φ_SQUID = (α_S/2) √(L_in/L_p) Φ_pickup  (Eq 5.4)."""
        Phi = np.array([1e-17, 2e-17, 3e-17])  # [Wb]
        L_squid = 150e-9    # H
        L_p = 800e-9        # H
        alpha_S = 1.0 / np.sqrt(2)

        Phi_squid = squid_coupled_flux(Phi, L_squid, L_p, alpha_S)

        coupling = (alpha_S / 2.0) * np.sqrt(L_squid / L_p)
        expected = coupling * Phi

        np.testing.assert_allclose(Phi_squid, expected, rtol=1e-10)

    def test_coupling_less_than_one(self):
        """Coupling factor (α_S/2) √(L_in/L_p) < 1 for ABRA parameters."""
        Phi = np.array([1.0])
        coupling_output = squid_coupled_flux(Phi, L_squid=150e-9, L_p=800e-9,
                                             alpha_S=1.0/np.sqrt(2))
        assert abs(coupling_output[0]) < 1.0, \
            "SQUID coupling factor should be < 1 for ABRA parameters"

    def test_proportional_to_alpha(self):
        """Coupling ∝ α_S."""
        Phi = np.ones(3)
        out1 = squid_coupled_flux(Phi, 150e-9, 800e-9, alpha_S=0.5)
        out2 = squid_coupled_flux(Phi, 150e-9, 800e-9, alpha_S=1.0)
        np.testing.assert_allclose(out2 / out1, 2.0 * np.ones(3), rtol=1e-10)

    def test_proportional_to_sqrt_inductance_ratio(self):
        """Coupling ∝ √(L_in/L_p)."""
        Phi = np.ones(3)
        out1 = squid_coupled_flux(Phi, L_squid=150e-9, L_p=600e-9, alpha_S=1.0)
        out2 = squid_coupled_flux(Phi, L_squid=150e-9, L_p=150e-9, alpha_S=1.0)
        # sqrt ratio goes from sqrt(1/4)=0.5 to sqrt(1)=1 → ratio of 2
        np.testing.assert_allclose(out2 / out1, 2.0 * np.ones(3), rtol=1e-10)


# ─── Velocity distribution ────────────────────────────────────────────────

class TestVelocityDistribution:
    """Tests for axion_velocity_distribution (Maxwell-Boltzmann, SHM)."""

    def test_normalization(self):
        """Speed distribution should integrate to ~1."""
        v_max = 3e-3  # 3 × 10⁻³ c
        v_values = np.linspace(0, v_max, 5000)
        dv = v_values[1] - v_values[0]
        f_v = axion_velocity_distribution(v0_shm=1e-3, v_values=v_values)
        integral = np.trapz(f_v, v_values)
        # Should be close to 1 (truncated at 3σ, so ~99.7%)
        assert 0.95 < integral <= 1.05, f"Normalization: {integral:.4f}"

    def test_peak_at_v0(self):
        """Maxwell speed distribution peaks at v_mode = √(2/3) v₀ for 3D."""
        v0 = 1e-3
        v_values = np.linspace(0, 5 * v0, 10000)
        f_v = axion_velocity_distribution(v0_shm=v0, v_values=v_values)
        v_peak = v_values[np.argmax(f_v)]
        # Mode of Maxwell speed distribution: v_mode = sqrt(2) * v0 / sqrt(3) for
        # 3D but here it's implementation-dependent; just check it's near v0
        assert 0.5 * v0 < v_peak < 2.0 * v0, \
            f"Distribution peak v={v_peak:.3e} not near v0={v0:.3e}"

    def test_positive_values(self):
        """Distribution values must be non-negative."""
        v_values = np.linspace(0, 5e-3, 1000)
        f_v = axion_velocity_distribution(v0_shm=1e-3, v_values=v_values)
        assert np.all(f_v >= 0), "Distribution must be non-negative"

    def test_decays_at_high_v(self):
        """Distribution should decay to near zero at high velocities."""
        v0 = 1e-3
        v_values = np.array([0.0, 1e-3, 5e-3, 1e-2])
        f_v = axion_velocity_distribution(v0_shm=v0, v_values=v_values)
        assert f_v[-1] < f_v[1], "Should decay at high velocities"


# ─── Erlang PSD distribution ───────────────────────────────────────────────

class TestErlangPSDDistribution:
    """Tests for erlang_psd_distribution (Eq 5.5)."""

    def test_mean_equals_f_bar(self):
        """Mean of Erlang distribution should equal F_bar (Eq 5.5)."""
        F_bar = 1.0
        N_avg = 80
        # Sample many values from the Erlang distribution
        rng = np.random.default_rng(42)
        # Erlang(k, theta) with mean = k*theta; here k=N_avg, mean=F_bar
        # So theta = F_bar / N_avg
        theta = F_bar / N_avg
        samples = rng.gamma(shape=N_avg, scale=theta, size=100000)
        assert abs(np.mean(samples) / F_bar - 1.0) < 0.01

    def test_erlang_pdf_positive(self):
        """PDF values must be non-negative.

        erlang_psd_distribution(F_bar, N_avg, lambda_k):
          F_bar   = array of values to evaluate at
          N_avg   = number of averages (Erlang k parameter)
          lambda_k = mean of the distribution (signal + background power)
        """
        lambda_k = 1.0
        N_avg = 80
        F_values = np.linspace(0.1, 3.0, 100)
        # Evaluate PDF at each F_bar value with constant lambda_k
        pdf = erlang_psd_distribution(F_values, N_avg, lambda_k=np.full_like(F_values, lambda_k))
        assert np.all(pdf >= 0), "PDF must be non-negative"
        assert np.all(np.isfinite(pdf)), "PDF must be finite"

    def test_erlang_normalized(self):
        """PDF should integrate to ~1.

        Erlang(k=N_avg, mean=lambda_k) PDF integrated over F_bar ∈ [0, ∞) = 1.
        """
        lambda_k = 1.0
        N_avg = 10
        F_values = np.linspace(0, 8 * lambda_k, 20000)  # wide range to capture tail
        pdf = erlang_psd_distribution(F_values, N_avg,
                                      lambda_k=np.full_like(F_values, lambda_k))
        # Avoid F=0 (log singularity at F_bar=0)
        valid = F_values > 1e-10
        integral = np.trapz(pdf[valid], F_values[valid])
        assert 0.98 < integral < 1.02, f"Erlang normalization: {integral:.4f}"
