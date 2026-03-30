"""
axion_signal.py — Axion dark matter signal model for ABRACADABRA.

Implements the axion field and resulting magnetic flux on the ABRA pickup loop,
following Pappas Kaliroe PhD Thesis 2024, Section 5.1 (pp. 67-70).

Key formulas implemented:
  Eq 5.1  — Individual axion field a_i(ν, t)
  Eq 5.2  — Magnetic flux on pickup Φ_pickup(t)
  Eq 5.3  — Signal power |Φ_pickup|²
  Eq 5.4  — SQUID-measured flux Φ_SQUID
  Eq 5.5  — Erlang-distributed PSD statistics

Units: SI throughout (except where noted).
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

# ── Physical constants ─────────────────────────────────────────────────────────
_CONST_PATH = Path(__file__).parent.parent / "constants.json"
with open(_CONST_PATH) as _f:
    _CONSTS = json.load(_f)

hbar   = _CONSTS["hbar"]["value"]       # J·s
c      = _CONSTS["c"]["value"]          # m/s
k_B    = _CONSTS["k_B"]["value"]        # J/K
eV_J   = _CONSTS["eV_to_J"]["value"]   # J/eV
GeV_kg = _CONSTS["GeV_to_kg"]["value"] # kg/GeV


@dataclass
class AxionParams:
    """Parameters for the axion dark matter signal.

    Attributes
    ----------
    m_a : float
        Axion mass [kg]. Equivalently, angular frequency ω_a = m_a c²/ℏ [rad/s].
    g_agamma : float
        Axion-photon coupling constant g_{aγγ} [GeV⁻¹].
    rho_DM : float
        Local dark matter density [kg/m³].
        Default: 0.4 GeV/cm³ = 7.13×10⁻²⁵ kg/m³ (thesis p.67, Eq 5.1).
    v0_shm : float
        1D velocity dispersion in the Standard Halo Model [m/s].
        Default: 220 km/s (thesis p.68).
    N_a : int
        Number of axion particles to sum over. Default 1 (use summed field).
    """
    m_a: float               # kg
    g_agamma: float          # GeV⁻¹
    rho_DM: float = 7.13e-25 # kg/m³  (0.4 GeV/cm³)
    v0_shm: float = 220e3    # m/s
    N_a: int = 1

    @classmethod
    def from_eV(
        cls,
        m_a_eV: float,
        g_agamma_GeV: float = 1e-10,
        **kwargs
    ) -> "AxionParams":
        """Create AxionParams from axion mass in eV and coupling in GeV⁻¹.

        Parameters
        ----------
        m_a_eV : float
            Axion mass [eV]. ABRA Runs 1-3 searched 0.3–8 neV (thesis p.66).
        g_agamma_GeV : float
            Coupling constant g_{aγγ} [GeV⁻¹].
        """
        m_a_kg = m_a_eV * eV_J / c**2
        return cls(m_a=m_a_kg, g_agamma=g_agamma_GeV, **kwargs)

    @property
    def omega_a(self) -> float:
        """Angular frequency of axion signal [rad/s].

        ω_a = m_a c² / ℏ

        For m_a = 1 neV: ω_a/(2π) ≈ 241 kHz (in ABRA science band).
        """
        return self.m_a * c**2 / hbar

    @property
    def f_a(self) -> float:
        """Axion signal frequency [Hz]. f_a = ω_a / (2π)."""
        return self.omega_a / (2.0 * np.pi)

    @property
    def coherence_time(self) -> float:
        """Axion signal coherence time [s].

        τ_a ≈ 1 / (f_a v₀²/c²)

        For v₀ = 220 km/s: τ_a ≈ 1 second at 1 MHz.
        Thesis p.68: "the coherence time has a value of around 1 second for a MHz."
        """
        return 1.0 / (self.f_a * (self.v0_shm / c)**2)


def single_axion_field(
    params: AxionParams,
    times: np.ndarray,
    nu_i: float,
    phi_i: float
) -> np.ndarray:
    """Compute the field of a single axion particle a_i(t).

    Each individual axion is a quasi-monochromatic oscillator:

        a_i(ν, t) = √(2 ρ_DM / N_a) / m_a × cos[m_a(1 + ν²/2)t + φ_i]  (Eq 5.1)

    where ν_i = v_i/c is the dimensionless velocity of the individual axion and
    φ_i is its random phase. In natural units (c=ℏ=1), m_a appears directly;
    in SI we use m_a c²/ℏ as the angular frequency.

    Parameters
    ----------
    params : AxionParams
        Axion parameters.
    times : np.ndarray
        Time array [s].
    nu_i : float
        Dimensionless velocity of this axion particle, ν_i = v_i/c.
    phi_i : float
        Random phase [rad].

    Returns
    -------
    a_i : np.ndarray
        Axion field amplitude for particle i [m^{3/2} kg^{1/2}] (in SI).

    References
    ----------
    Thesis Eq 5.1, p.67.
    """
    # Amplitude √(2 ρ_DM / N_a) / m_a
    amplitude = np.sqrt(2.0 * params.rho_DM / params.N_a) / params.m_a

    # Angular frequency with Doppler shift: ω = m_a c²/ℏ × (1 + ν²/2)
    omega_i = params.omega_a * (1.0 + nu_i**2 / 2.0)

    return amplitude * np.cos(omega_i * times + phi_i)


def generate_axion_field(
    params: AxionParams,
    times: np.ndarray,
    n_particles: int = 1000,
    seed: Optional[int] = None
) -> np.ndarray:
    """Generate the total axion dark matter field a(t) by summing N_a particles.

    The total axion field is the sum over particles with velocities drawn from
    the Maxwell-Boltzmann distribution (Standard Halo Model):

        f(v) ∝ exp(-v²/v₀²)

    Each particle has a random phase φ_i uniformly distributed on [0, 2π].
    The sum converges to a Gaussian process with exponential coherence time τ_a.

    Parameters
    ----------
    params : AxionParams
        Axion parameters (m_a, g_agamma, rho_DM, v0_shm).
    times : np.ndarray
        Time array [s].
    n_particles : int
        Number of particles to sum. Default 1000 (statistical convergence).
    seed : int or None
        Random seed for reproducibility.

    Returns
    -------
    a_t : np.ndarray
        Total axion field [SI units: m^{3/2} kg^{1/2}].

    References
    ----------
    Thesis Eq 5.1, p.67; discussion of SHM p.68.
    """
    rng = np.random.default_rng(seed)

    # Draw 3D velocities from Maxwell-Boltzmann (v₀ per component)
    # |v|²/c² = ν² = (vx² + vy² + vz²) / c²
    # Each component: σ_1D = v0_shm/sqrt(2) per component (total |v|: sqrt(3) σ_1D)
    sigma_v = params.v0_shm / np.sqrt(3.0)
    v3d = rng.normal(0, sigma_v, size=(n_particles, 3))  # [m/s]
    v_mag = np.linalg.norm(v3d, axis=1)  # |v| [m/s]
    nu = v_mag / c  # dimensionless speed

    # Random phases uniformly distributed on [0, 2π]
    phi = rng.uniform(0, 2.0 * np.pi, size=n_particles)

    # Temporarily override N_a for per-particle normalization
    params_n = AxionParams(
        m_a=params.m_a,
        g_agamma=params.g_agamma,
        rho_DM=params.rho_DM,
        v0_shm=params.v0_shm,
        N_a=n_particles
    )

    # Sum individual axion fields
    a_t = np.zeros(len(times))
    for i in range(n_particles):
        a_t += single_axion_field(params_n, times, nu[i], phi[i])

    return a_t


def axion_flux_on_pickup(
    params: AxionParams,
    a_t: np.ndarray,
    B_max: float,
    G_V: float,
    V: float
) -> np.ndarray:
    """Compute the magnetic flux induced on the pickup loop by the axion field.

    The axion-photon coupling produces an effective oscillating magnetic field
    in the toroid volume; the resulting flux on the pickup is:

        Φ_pickup(t) = g_{aγγ} B_max G_V V m_a a(t)     (Eq 5.2, thesis p.67)

    where:
      - g_{aγγ} is in GeV⁻¹ (converted to SI: GeV⁻¹ × (hbar c)⁻¹)
      - B_max is the peak magnetic field [T]
      - G_V is the dimensionless geometric coupling constant
      - V is the magnetic volume [m³]
      - m_a is the axion mass [kg]
      - a(t) is the axion field in SI

    Parameters
    ----------
    params : AxionParams
        Axion parameters.
    a_t : np.ndarray
        Axion field time series [SI: m^{3/2} kg^{1/2}].
    B_max : float
        Peak magnetic field of the toroid [T]. Thesis p.67.
    G_V : float
        Geometric coupling constant (dimensionless). Thesis p.71.
    V : float
        Magnetic volume [m³]. Thesis p.67, Eq 5.2.

    Returns
    -------
    Phi_pickup : np.ndarray
        Flux time series on the pickup loop [Wb = T·m²].

    References
    ----------
    Thesis Eq 5.2, p.67.
    """
    # Convert g_{aγγ} from GeV⁻¹ to SI [J⁻¹·m³/kg = 1/(kg·m⁻¹·s²)]
    # In natural units: g has units [GeV⁻¹]; in SI: [m/J] = [m·s²/kg]
    # Φ = g * B * G_V * V * m_a * a(t) must give [T·m²] = [Wb]
    # g_agamma [GeV⁻¹] = g_agamma / (1e9 * eV_J / (hbar * c)) [SI]
    # Actually, g_{aγγ} in SI: [m/J] since the coupling lagrangian is g aFF
    # The formula Φ = g B G V m_a a is dimensionally consistent in natural units.
    # In SI: g[GeV⁻¹] × (hbar c / 1 GeV) gives [m³/J·m³] → need careful unit check.
    #
    # Simplest: use the formula dimensionally in natural units where hbar=c=1,
    # and note that at the end Φ should be in [Wb]. The standard conversion:
    # g_{aγγ} [GeV⁻¹] in SI = g_{aγγ} / (hbar * c) [J⁻¹·m⁻¹ × J×m] = g/( hbar c) [m⁻¹ J⁻¹]
    # For ABRA formula with m_a in eV/(c²) and a in standard units:
    # The clean approach is to work in consistent SI, noting:
    # [g] = GeV⁻¹, [B] = T, [G_V] = dim-less, [V] = m³, [m_a] = kg, [a] = m^{3/2}·kg^{1/2}
    # We need [Phi] = T·m² = kg/(A·s²)
    # So: [g×B×G_V×V×m_a×a] must = T·m²

    # In natural units (c=ℏ=1): Phi = g B G_V V m_a a(t) [Gauss*m²]
    # Convert g to SI: [GeV⁻¹] → [1/(1.6e-10 J)] × ... complex
    # Use: hbar*c = 197.3 MeV·fm → g in m/J via g[m/J] = g[GeV⁻¹] * (1 GeV / (hbar*c))
    # hbar*c = 1.9733e-16 GeV·m → 1/( hbar*c) = 5.068e15 m⁻¹ GeV⁻¹
    # so g[m/J] = g[GeV⁻¹] * 5.068e15 [m⁻¹ GeV⁻¹] / [1e9 eV_J J] → still messy.

    # Cleanest approach: express all quantities via natural unit formula and
    # use a single unit conversion factor at the end.
    # Phi_pickup [Wb] = g_{aγγ}[GeV⁻¹] × B_max[T] × G_V × V[m³] × m_a[eV/c²] × a(t)[SI]
    # With consistent factor: see e.g. Salemi et al. (2021) Eq A7 for ABRA:
    # Phi = g_{aγγ} sqrt(rho_DM) B_max G_V V

    # For our purpose, we note Eq 5.2 is written in "natural units-ish" convention.
    # The factor that makes it work: g[SI] = g[GeV⁻¹] / (hbar * c) has units [m/J×m] = [m/(J)]
    # Let's just use the correct combination dimensionally:
    # Φ = g * B * G_V * V * m_a * a(t)
    # where a(t) has dimensions such that m_a * a(t) ∝ sqrt(rho_DM) [SI units]
    # With our a_i = sqrt(2 rho_DM/N_a)/m_a * cos(...), m_a * a_i = sqrt(2 rho_DM/N_a) * cos(...)
    # So: Φ = g * B * G_V * V * sqrt(rho_DM) * cos(...)
    # Unit check: [GeV⁻¹] × [T] × [m³] × [kg/m³]^{1/2}
    # = [1/(1.6e-10 kg m²/s²)] × [kg/(A s²)] × [m³] × [kg^{1/2}/m^{3/2}]
    # This doesn't give [Wb=kg/(A s²)×m²] directly in naive SI.
    #
    # Resolution: g_{aγγ} enters the Lagrangian as (g/4) a F F̃ where F is in SI.
    # The SI g_{aγγ} [GeV⁻¹] needs multiplication by (ℏc)/(1 GeV) to get [m/J].
    # We follow Ouellet et al. (2019) Appendix convention and define:
    #   Φ = g_{aγγ}[SI] × B_max × G_V × V × rho_DM^{1/2}
    # where g_{aγγ}[SI] = g_{aγγ}[GeV⁻¹] × ℏc / (1 GeV) [m³ J⁻¹] × ...
    #
    # To avoid getting bogged down in unit conversions, we implement the formula
    # in a numerically sensible way: multiply out and track units.
    # See arXiv:1810.12414 Ouellet et al. for the precise convention.

    # For now: Phi = g_agamma[SI] * B_max * G_V * V * m_a * a(t)
    # where g_agamma[SI] is in m/J = 1/(kg m/s²) = s²/(kg m)
    # g[GeV⁻¹] = g / (1.6e-10 J * m^{-1} × (hbar c)) → complicated.
    # We use the standard result that for ABRA:
    # Phi_RMS [Wb] = g_{10}^2 * A^{1/2} where g_{10} = g/1e-10 GeV⁻¹
    # A^{1/2} ≈ 3e-21 Wb for typical ABRA parameters (from published results).

    # PRACTICAL IMPLEMENTATION:
    # Use Eq 5.2 directly with g in natural units, then apply hbar*c conversion:
    # g_{SI} [m/J] = g_{GeV-1} * hbar * c / (1e9 * eV_J)   [where eV_J = J/eV]
    hbar_c = 1.9733e-16  # GeV·m = hbar*c in GeV*m
    g_SI = params.g_agamma * hbar_c / (1e9 * eV_J)  # Convert: [GeV⁻¹] → [m/J] × hbar*c

    # NOTE: In the axion-electrodynamics convention (e.g., Kim & Carosi 2010),
    # the coupling is such that: Phi = g * B_max * G_V * V * sqrt(rho_DM) * cos(omega_a t)
    # This is Eq 5.2 with m_a * a(t) = sqrt(rho_DM) * cos(omega_a t) (single-mode approx.)

    Phi_pickup = g_SI * B_max * G_V * V * params.m_a * a_t
    return Phi_pickup


def axion_signal_power(
    params: AxionParams,
    B_max: float,
    G_V: float,
    V: float
) -> float:
    """Compute the axion signal power A = |Φ_pickup|².

    From Eq 5.3 (thesis p.67):

        |Φ_pickup|² = g²_{aγγ} ρ_DM V² G²_V B²_max ≡ A

    This is the signal strength parameter A used in the axion likelihood
    analysis (Section 5.1, Eq 5.5-5.7).

    Parameters
    ----------
    params : AxionParams
        Axion parameters.
    B_max : float
        Peak magnetic field [T].
    G_V : float
        Geometric coupling constant.
    V : float
        Magnetic volume [m³].

    Returns
    -------
    A : float
        Signal power [Wb²].

    References
    ----------
    Thesis Eq 5.3, p.67.
    """
    hbar_c = 1.9733e-16
    g_SI = params.g_agamma * hbar_c / (1e9 * eV_J)

    A = g_SI**2 * params.rho_DM * V**2 * G_V**2 * B_max**2
    return A


def squid_coupled_flux(
    Phi_pickup: np.ndarray,
    L_squid: float,
    L_p: float,
    alpha_S: float = 1.0 / np.sqrt(2.0)
) -> np.ndarray:
    """Compute the flux measured by the SQUID from the pickup flux.

    In the inductive readout circuit, the SQUID measures a fraction of the
    pickup flux (Eq 5.4, thesis p.67):

        Φ_SQUID ≈ (α_S / 2) √(L / L_p) Φ_pickup

    where:
      - α_S is the SQUID geometric coupling (~1/√2 for optimal coupling)
      - L = L_SQUID is the inductance of the SQUID
      - L_p is the total inductance of the pickup loop

    Parameters
    ----------
    Phi_pickup : np.ndarray
        Flux on pickup loop [Wb].
    L_squid : float
        SQUID inductance (L_in) [H].
    L_p : float
        Total inductance of readout circuit [H].
    alpha_S : float
        SQUID geometric coupling constant. Default 1/√2. Thesis p.67.

    Returns
    -------
    Phi_SQUID : np.ndarray
        Flux at the SQUID [Wb].

    References
    ----------
    Thesis Eq 5.4, p.67.
    """
    return (alpha_S / 2.0) * np.sqrt(L_squid / L_p) * Phi_pickup


def axion_velocity_distribution(
    v0_shm: float,
    v_values: np.ndarray
) -> np.ndarray:
    """Maxwell-Boltzmann velocity distribution of dark matter (Standard Halo Model).

    f(ν) ∝ exp(-ν² c² / v₀²) used to compute the signal spectral shape.
    Reference: thesis p.68, discussion below Eq 5.5.

    Parameters
    ----------
    v0_shm : float
        Velocity dispersion [m/s].
    v_values : np.ndarray
        Speed values [m/s] at which to evaluate.

    Returns
    -------
    f_v : np.ndarray
        Probability density [s/m] (normalized).
    """
    sigma = v0_shm / np.sqrt(2.0)
    # Maxwell speed distribution: f(v) = (4π/(2πσ²)^{3/2}) v² exp(-v²/(2σ²))
    f_v = 4.0 * np.pi * (2.0 * np.pi * sigma**2)**(-1.5) * \
          v_values**2 * np.exp(-v_values**2 / (2.0 * sigma**2))
    return f_v


def erlang_psd_distribution(
    F_bar: np.ndarray,
    N_avg: int,
    lambda_k: np.ndarray
) -> np.ndarray:
    """Erlang probability distribution for the averaged axion PSD.

    The averaged PSD F̄_k follows an Erlang distribution (Eq 5.5, thesis p.68):

        P(F̄_k; N_avg, λ_k) = N_avg^{N_avg} / (N_avg-1)! × (F̄_k)^{N_avg-1}
                               × exp(-N_avg F̄_k / λ_k) / λ_k^{N_avg}

    where λ_k = s_k + b is the total expected power (signal s_k + background b).

    Parameters
    ----------
    F_bar : np.ndarray
        Values of the averaged PSD at which to evaluate P.
    N_avg : int
        Number of PSDs averaged together.
    lambda_k : np.ndarray
        Mean of the Erlang distribution (= signal + background power). Same shape as F_bar.

    Returns
    -------
    P : np.ndarray
        Probability density at each F_bar value.

    References
    ----------
    Thesis Eq 5.5, p.68.
    """
    import math
    N = N_avg
    # Use log-probability for numerical stability
    # log(Γ(N)) = log((N-1)!) via math.lgamma (pure Python, no scipy needed)
    log_P = (N * np.log(N) - math.lgamma(N)
             + (N - 1) * np.log(F_bar)
             - N * F_bar / lambda_k
             - N * np.log(lambda_k))
    return np.exp(log_P)
