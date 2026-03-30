"""
gw_signal.py — Gravitational wave strain waveform generation.

Implements:
  1. GW polarization tensors (Eq 6.2, thesis p.89)
  2. Plane monochromatic GW strain (Eq 6.1, thesis p.89)
  3. Binary inspiral chirp waveform (TaylorF2/Newtonian SPA)
     used to model the primordial black hole merger template
     described in thesis Section 6.4.1, Table 6.1 (p.97-98)

All formulas follow Pappas Kaliroe PhD Thesis 2024 (Chapters 6),
with supplementary derivations from:
  - Maggiore, "Gravitational Waves: Theory and Experiments" (2007)
  - Cutler & Flanagan (1994), Phys. Rev. D 49, 2658

Units convention: SI throughout (strain is dimensionless).
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional

# ── Load physical constants ────────────────────────────────────────────────────
_CONST_PATH = Path(__file__).parent.parent / "constants.json"
with open(_CONST_PATH) as _f:
    _CONSTS = json.load(_f)

G  = _CONSTS["G_newton"]["value"]   # m³ kg⁻¹ s⁻²
c  = _CONSTS["c"]["value"]          # m/s
M_sun = _CONSTS["M_sun"]["value"]   # kg
Mpc   = _CONSTS["Mpc"]["value"]     # m


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class GWPolarizations:
    """Container for GW polarization waveforms.

    Attributes
    ----------
    freqs : np.ndarray
        Frequency array [Hz] (one-sided, starting from 0 or f_low).
    h_plus : np.ndarray
        h⁺ polarization strain (complex, frequency domain) [dimensionless].
    h_cross : np.ndarray
        h× polarization strain (complex, frequency domain) [dimensionless].
    times : np.ndarray or None
        Time array [s] for time-domain representation (if computed).
    h_plus_t : np.ndarray or None
        h⁺ in time domain [dimensionless].
    h_cross_t : np.ndarray or None
        h× in time domain [dimensionless].
    """
    freqs: np.ndarray
    h_plus: np.ndarray
    h_cross: np.ndarray
    times: Optional[np.ndarray] = None
    h_plus_t: Optional[np.ndarray] = None
    h_cross_t: Optional[np.ndarray] = None


@dataclass
class BinaryMergerParams:
    """Parameters for a compact binary merger (primordial black hole or NS/BH).

    Attributes
    ----------
    M1 : float
        Mass of primary object [kg].
    M2 : float
        Mass of secondary object [kg].
    distance : float
        Luminosity distance to source [m].
    inclination : float
        Inclination of orbital plane w.r.t. line of sight [rad].
        0 = face-on (optimal), π/2 = edge-on.
    t_coalescence : float
        Time of coalescence (merger) [s].
    phi_coalescence : float
        Orbital phase at coalescence [rad].
    """
    M1: float           # kg
    M2: float           # kg
    distance: float     # m
    inclination: float = 0.0    # rad
    t_coalescence: float = 0.0  # s
    phi_coalescence: float = 0.0  # rad

    @classmethod
    def from_solar_masses(
        cls,
        M1_solar: float,
        M2_solar: float,
        distance_m: float,
        **kwargs
    ) -> "BinaryMergerParams":
        """Convenience constructor using solar masses."""
        return cls(
            M1=M1_solar * M_sun,
            M2=M2_solar * M_sun,
            distance=distance_m,
            **kwargs
        )

    @property
    def total_mass(self) -> float:
        """Total mass M = M1 + M2 [kg]."""
        return self.M1 + self.M2

    @property
    def reduced_mass(self) -> float:
        """Reduced mass μ = M1*M2/(M1+M2) [kg]."""
        return self.M1 * self.M2 / self.total_mass

    @property
    def chirp_mass(self) -> float:
        """Chirp mass M_c = (M1*M2)^(3/5) / (M1+M2)^(1/5) [kg].

        The chirp mass controls the leading-order GW amplitude and phase evolution.
        Reference: Maggiore (2007), Eq 4.28.
        """
        return (self.M1 * self.M2) ** (3.0 / 5.0) / self.total_mass ** (1.0 / 5.0)

    @property
    def f_isco(self) -> float:
        """Innermost stable circular orbit (ISCO) frequency [Hz].

        For a test particle around a Schwarzschild black hole:
            f_ISCO = c³ / (6^(3/2) π G M)

        Reference: Maggiore (2007), Eq 4.158. Corresponds to the approximate
        merger frequency used as upper cutoff in the waveform.
        """
        return c**3 / (6.0**1.5 * np.pi * G * self.total_mass)


# ── Polarization tensors ───────────────────────────────────────────────────────

def gw_polarization_tensors(
    phi_h: float,
    theta_h: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the GW polarization tensors e⁺_ij and e×_ij.

    For a GW propagating in direction k̂ = sin(θ_h)ê_ρ^{φ_h} + cos(θ_h)ê_z,
    with azimuthal angle φ_h and polar angle θ_h, the polarization tensors are:

        e⁺_ij = (1/√2) [Û_i Û_j - V̂_i V̂_j]
        e×_ij = (1/√2) [Û_i V̂_j + V̂_i Û_j]      (Eq 6.2, thesis p.89)

    where:
        V̂ = ê_φ^{φ_h}  (azimuthal unit vector at angle φ_h)
        Û = V̂ × k̂

    Parameters
    ----------
    phi_h : float
        Azimuthal angle of GW propagation direction [rad]. Thesis Eq 6.2.
    theta_h : float
        Polar (inclination) angle of GW propagation direction [rad]. Thesis Eq 6.2.

    Returns
    -------
    e_plus : np.ndarray, shape (3,3)
        Plus polarization tensor e⁺_ij [dimensionless].
    e_cross : np.ndarray, shape (3,3)
        Cross polarization tensor e×_ij [dimensionless].

    References
    ----------
    Thesis Eq 6.2, p.89.
    """
    # GW propagation direction k̂
    k_hat = np.array([
        np.sin(theta_h) * np.cos(phi_h),
        np.sin(theta_h) * np.sin(phi_h),
        np.cos(theta_h)
    ])

    # V̂ = ê_φ at azimuthal angle φ_h (thesis Eq 6.2)
    V_hat = np.array([-np.sin(phi_h), np.cos(phi_h), 0.0])

    # Û = V̂ × k̂
    U_hat = np.cross(V_hat, k_hat)
    U_hat = U_hat / np.linalg.norm(U_hat)  # normalize in case of numerical error

    # Build 3×3 polarization tensors
    e_plus  = (np.outer(U_hat, U_hat) - np.outer(V_hat, V_hat)) / np.sqrt(2.0)
    e_cross = (np.outer(U_hat, V_hat) + np.outer(V_hat, U_hat)) / np.sqrt(2.0)

    return e_plus, e_cross


# ── Newtonian chirp mass amplitude ────────────────────────────────────────────

def _chirp_amplitude(params: BinaryMergerParams, freqs: np.ndarray) -> np.ndarray:
    """Frequency-domain strain amplitude A(f) for a Newtonian point-mass binary.

    Leading-order (Newtonian) chirp amplitude in the stationary phase
    approximation (SPA):

        A(f) = √(5π/24) × (G M_c / c³)^{5/6} × (π f)^{-7/6} / (c / d_L)

    where M_c is the chirp mass and d_L is the luminosity distance.

    Reference: Maggiore (2007), Eq 4.189; Cutler & Flanagan (1994), Eq 3.6.

    Parameters
    ----------
    params : BinaryMergerParams
        Binary system parameters.
    freqs : np.ndarray
        Frequency array [Hz].

    Returns
    -------
    A : np.ndarray
        Amplitude array [1/Hz] (one-sided). Same shape as freqs.
    """
    M_c = params.chirp_mass
    d_L = params.distance

    # Geometric factor from Newtonian SPA
    prefactor = np.sqrt(5.0 * np.pi / 24.0)

    # (G M_c / c³)^{5/6} in seconds^{5/6}
    Mc_t = G * M_c / c**3   # chirp mass in geometric units [s]

    # Amplitude (Cutler & Flanagan 1994, Eq 3.6)
    A = prefactor * Mc_t**(5.0/6.0) * (np.pi * freqs)**(-7.0/6.0) * (c / d_L)

    return A


def _spa_phase(params: BinaryMergerParams, freqs: np.ndarray) -> np.ndarray:
    """Stationary phase approximation (SPA) phase for the TaylorF2 waveform.

    Newtonian (leading-order) phase:
        Ψ(f) = 2π f t_c - φ_c - π/4 + (3/128) (π G M_c f / c³)^{-5/3}

    Reference: Maggiore (2007), Eq 4.190; Buonanno et al. (2009).

    Parameters
    ----------
    params : BinaryMergerParams
        Binary system parameters.
    freqs : np.ndarray
        Frequency array [Hz].

    Returns
    -------
    Psi : np.ndarray
        Phase array [rad].
    """
    M_c = params.chirp_mass
    t_c = params.t_coalescence
    phi_c = params.phi_coalescence

    # Chirp mass in geometric (time) units [s]
    Mc_t = G * M_c / c**3

    # Leading-order (Newtonian) phase term
    psi_newton = (3.0 / 128.0) * (np.pi * Mc_t * freqs)**(-5.0/3.0)

    # Full phase
    psi = 2.0 * np.pi * freqs * t_c - phi_c - np.pi / 4.0 + psi_newton

    return psi


# ── Main waveform generators ───────────────────────────────────────────────────

def generate_binary_chirp(
    params: BinaryMergerParams,
    f_low: float = 10.0,
    f_high: Optional[float] = None,
    n_freqs: int = 100000,
    log_spacing: bool = True
) -> GWPolarizations:
    """Generate the frequency-domain GW strain waveform for a compact binary merger.

    Uses the restricted post-Newtonian (TaylorF2) waveform at Newtonian order
    in the stationary phase approximation (SPA). This is the approach used by
    the ripple code to generate the ABRA-GW templates (thesis Section 6.4.1, p.97).

    The waveform is:
        h̃⁺(f) = -A(f) × (1 + cos²ι)/2 × e^{iΨ(f)}
        h̃×(f) = -A(f) × cos(ι) × e^{iΨ(f)+iπ/2}     (Maggiore 2007, Eq 4.188)

    for f_low ≤ f ≤ f_ISCO, and zero outside this range.

    Parameters
    ----------
    params : BinaryMergerParams
        Binary system parameters (masses, distance, inclination, etc.).
    f_low : float
        Lower frequency cutoff [Hz]. Default 10 Hz.
    f_high : float or None
        Upper frequency cutoff [Hz]. If None, uses f_ISCO.
    n_freqs : int
        Number of frequency points.
    log_spacing : bool
        If True, use logarithmic frequency spacing (better for chirp signals).

    Returns
    -------
    GWPolarizations
        Waveform container with frequency-domain h⁺ and h×.

    Notes
    -----
    For the ABRA merger template (M1=M2=0.01 M_sun), f_ISCO ≈ 2.2 MHz,
    placing the merger at the top of the ABRA science band (10 kHz – 3 MHz).
    Thesis Table 6.1, p.98; Section 6.4.1.
    """
    if f_high is None:
        f_high = params.f_isco

    if log_spacing:
        freqs = np.geomspace(f_low, f_high, n_freqs)
    else:
        freqs = np.linspace(f_low, f_high, n_freqs)

    # Amplitude A(f) ∝ f^{-7/6}
    A = _chirp_amplitude(params, freqs)

    # Phase Ψ(f)
    psi = _spa_phase(params, freqs)

    iota = params.inclination
    cos_iota = np.cos(iota)

    # Frequency-domain strains (Maggiore 2007, Eq 4.188)
    h_plus  = -A * (1.0 + cos_iota**2) / 2.0 * np.exp(1j * psi)
    h_cross = -A * cos_iota * np.exp(1j * (psi + np.pi / 2.0))

    return GWPolarizations(freqs=freqs, h_plus=h_plus, h_cross=h_cross)


def generate_monochromatic_gw(
    h_plus_amp: float,
    h_cross_amp: float,
    frequency: float,
    duration: float,
    sample_rate: float,
    phi_0: float = 0.0
) -> GWPolarizations:
    """Generate a monochromatic (single-frequency) plane GW in time domain.

    A monochromatic plane GW with angular frequency ω = 2π f and strain
    amplitudes h⁺ and h× gives (proper detector frame, thesis Section 6.1):

        h⁺(t) = h⁺_amp × cos(ωt + φ₀)
        h×(t) = h×_amp × cos(ωt + φ₀ + π/2)

    Useful for testing detector response at a single frequency.

    Parameters
    ----------
    h_plus_amp : float
        Amplitude of h⁺ polarization [dimensionless].
    h_cross_amp : float
        Amplitude of h× polarization [dimensionless].
    frequency : float
        GW frequency [Hz].
    duration : float
        Duration of time series [s].
    sample_rate : float
        Sample rate [Hz].
    phi_0 : float
        Initial phase offset [rad].

    Returns
    -------
    GWPolarizations
        Contains time series (times, h_plus_t, h_cross_t) and frequency-domain.
    """
    dt = 1.0 / sample_rate
    times = np.arange(0, duration, dt)
    omega = 2.0 * np.pi * frequency

    h_plus_t  = h_plus_amp  * np.cos(omega * times + phi_0)
    h_cross_t = h_cross_amp * np.cos(omega * times + phi_0 + np.pi / 2.0)

    # Also compute frequency domain via FFT
    n = len(times)
    freqs = np.fft.rfftfreq(n, d=dt)
    h_plus_f  = np.fft.rfft(h_plus_t)  / sample_rate
    h_cross_f = np.fft.rfft(h_cross_t) / sample_rate

    return GWPolarizations(
        freqs=freqs,
        h_plus=h_plus_f,
        h_cross=h_cross_f,
        times=times,
        h_plus_t=h_plus_t,
        h_cross_t=h_cross_t
    )


def chirp_to_time_domain(
    gw_pol: GWPolarizations,
    sample_rate: float,
    f_low: float = 10.0,
    f_high: Optional[float] = None,
    bandpass: bool = True
) -> GWPolarizations:
    """Convert frequency-domain chirp to time domain via inverse real FFT.

    The method used in ABRA-GW analysis (thesis p.98-99): transform h⁺/×(ω)
    from frequency domain to time domain via irfft, then band-pass filter.

    Parameters
    ----------
    gw_pol : GWPolarizations
        Frequency-domain polarizations (from generate_binary_chirp).
    sample_rate : float
        Desired output sample rate [Hz].
    f_low : float
        Band-pass lower cutoff [Hz].
    f_high : float or None
        Band-pass upper cutoff [Hz]. None = no upper filter.
    bandpass : bool
        If True, apply band-pass filter after IFFT.

    Returns
    -------
    GWPolarizations
        Updated object including time-domain waveforms.

    Notes
    -----
    Thesis p.98: "We transform the arrays output from Ripple to the detector
    frame (mV on the digitizer) in the frequency domain before adding them
    together and taking a real inverse fast Fourier transform (irfft)."
    """
    # Build evenly-spaced frequency grid for irfft
    f_max = gw_pol.freqs[-1]
    n_fft = int(2 * f_max / (gw_pol.freqs[1] - gw_pol.freqs[0]))
    freqs_uniform = np.fft.rfftfreq(n_fft, d=1.0 / (2 * f_max))

    # Interpolate h+ and h× onto uniform grid
    h_plus_re = np.interp(freqs_uniform, gw_pol.freqs, gw_pol.h_plus.real, left=0, right=0)
    h_plus_im = np.interp(freqs_uniform, gw_pol.freqs, gw_pol.h_plus.imag, left=0, right=0)
    h_cross_re = np.interp(freqs_uniform, gw_pol.freqs, gw_pol.h_cross.real, left=0, right=0)
    h_cross_im = np.interp(freqs_uniform, gw_pol.freqs, gw_pol.h_cross.imag, left=0, right=0)

    h_plus_f  = h_plus_re  + 1j * h_plus_im
    h_cross_f = h_cross_re + 1j * h_cross_im

    # IRFFT to time domain (thesis p.98: "taking a real inverse fast Fourier transform")
    dt_out = 1.0 / (2 * f_max)
    h_plus_t  = np.fft.irfft(h_plus_f  * len(freqs_uniform) * 2)
    h_cross_t = np.fft.irfft(h_cross_f * len(freqs_uniform) * 2)
    times = np.arange(len(h_plus_t)) * dt_out

    # Optional band-pass filter — FFT-domain Butterworth (no scipy needed)
    # (thesis p.98: "band-pass filtered from 10 kHz to 3 MHz")
    if bandpass and f_high is not None:
        order = 4
        f_safe = np.where(freqs_uniform > 0, freqs_uniform, 1e-30)
        H_lp = 1.0 / np.sqrt(1.0 + (f_safe / f_high) ** (2 * order))
        x_hp = f_safe / f_low
        H_hp = (x_hp ** order) / np.sqrt(1.0 + x_hp ** (2 * order))
        H_bp = H_lp * H_hp
        h_plus_t  = np.fft.irfft(np.fft.rfft(h_plus_t)  * H_bp, n=len(h_plus_t))
        h_cross_t = np.fft.irfft(np.fft.rfft(h_cross_t) * H_bp, n=len(h_cross_t))

    return GWPolarizations(
        freqs=gw_pol.freqs,
        h_plus=gw_pol.h_plus,
        h_cross=gw_pol.h_cross,
        times=times,
        h_plus_t=h_plus_t,
        h_cross_t=h_cross_t
    )


def get_characteristic_strain(gw_pol: GWPolarizations) -> np.ndarray:
    """Compute the characteristic strain h_c(f) = f × |h̃(f)|.

    Useful for comparing to noise-equivalent strain curves.

    Parameters
    ----------
    gw_pol : GWPolarizations
        Frequency-domain GW polarizations.

    Returns
    -------
    h_c : np.ndarray
        Characteristic strain [dimensionless].

    Notes
    -----
    h_c² = (2/5) × 2 × f² × (|h̃⁺|² + |h̃×|²) for an optimally oriented source.
    Convention: Maggiore (2007), Eq 7.172.
    """
    f = gw_pol.freqs
    h_c = f * np.sqrt(np.abs(gw_pol.h_plus)**2 + np.abs(gw_pol.h_cross)**2)
    return h_c
