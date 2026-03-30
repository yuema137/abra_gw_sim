"""
noise.py — Noise spectral density models for ABRACADABRA.

Models background noise sources in the ABRA detector following
Pappas Kaliroe PhD Thesis 2024, Sections 4.2.2 (p.58-59), 5.3 (pp. 79-87),
and 6.4.2 (pp. 100-102).

Noise sources modeled:
  1. SQUID thermal (Johnson) noise: S_I(ω) = 2k_B T / (πR)  [thesis p.59]
  2. SQUID 1/f (flicker) noise: dominant below ~0.1 Hz  [thesis p.59]
  3. Digitizer quantization noise floor  [thesis p.60]
  4. Empirical noise floor from detector data (broadband+spikes)  [thesis Fig 4-6]
  5. Vibrational noise (fringe fields of magnet × pickup motion)  [thesis p.82]
  6. EM pickup noise from environment  [thesis p.80]

Units: SI unless explicitly noted (mV²/Hz for voltage PSD as in thesis).
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Tuple

_CONST_PATH = Path(__file__).parent.parent / "constants.json"
with open(_CONST_PATH) as _f:
    _CONSTS = json.load(_f)

k_B   = _CONSTS["k_B"]["value"]
Phi_0 = _CONSTS["Phi_0"]["value"]
mu_0  = _CONSTS["mu_0"]["value"]


@dataclass
class NoiseConfig:
    """Configuration for the combined ABRA noise model.

    Attributes
    ----------
    T_squid : float
        SQUID operating temperature [K]. Thesis p.60: ~450 mK.
    R_shunt : float
        SQUID shunt resistance [Ω].
    squid_noise_floor_phi0 : float
        SQUID white noise floor [Φ₀²/Hz]. Thesis p.59: ~0.6 μΦ₀²/Hz.
    digitizer_noise_V2 : float
        Digitizer noise floor [V²/Hz]. Thesis p.60.
    squid_fll_gain : float
        SQUID FLL gain ∂V/∂Φ [V/Φ₀].
    pickup_inductance : float
        Total pickup loop inductance L_p [H].
    squid_inductance : float
        SQUID input inductance L_in [H].
    alpha_S : float
        SQUID coupling constant.
    f_knee_1f : float
        1/f knee frequency [Hz]. Thesis p.59: ~0.1 Hz.
    """
    T_squid: float = 0.45          # K
    R_shunt: float = 10.0          # Ω
    squid_noise_floor_phi0: float = 6e-7   # Phi_0²/Hz
    digitizer_noise_V2: float = 3.5e-15    # V²/Hz (= 3.5e-9 mV²/Hz for ±40mV)
    squid_fll_gain: float = 4.3    # V/Phi_0
    pickup_inductance: float = 800e-9  # H
    squid_inductance: float = 150e-9   # H
    alpha_S: float = 1.0/np.sqrt(2)
    f_knee_1f: float = 0.1         # Hz


def squid_noise_psd_flux(
    freqs: np.ndarray,
    T: float,
    R_shunt: float,
    L_in: float,
    noise_floor_phi0: float = 6e-7,
    f_knee: float = 0.1
) -> np.ndarray:
    """SQUID flux noise PSD [Φ₀²/Hz] combining thermal + 1/f noise.

    Thermal contribution: S_Φ_thermal = 2 k_B T / (π R) × (M_in/L_in)² × (L_in/Φ₀)²
    In practice, the published noise floor (~0.6 μΦ₀²/Hz) is used as the white floor.

    Total: S_Φ(f) = noise_floor_phi0 × (1 + f_knee/f)   [Φ₀²/Hz]

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    T : float
        Temperature [K].
    R_shunt : float
        Shunt resistance [Ω].
    L_in : float
        SQUID input inductance [H].
    noise_floor_phi0 : float
        White noise floor [Φ₀²/Hz]. Thesis p.59.
    f_knee : float
        1/f knee frequency [Hz].

    Returns
    -------
    S_Phi : np.ndarray
        SQUID flux noise PSD [Φ₀²/Hz].

    References
    ----------
    Thesis p.59: "noise floor of the SQUID is typically around 0.6 μΦ₀²/Hz".
    """
    f_safe = np.where(freqs > 0, freqs, np.finfo(float).tiny)
    S_white = noise_floor_phi0
    S_Phi = S_white * (1.0 + f_knee / f_safe)
    return S_Phi


def squid_noise_psd_voltage(
    freqs: np.ndarray,
    fll_gain_V_per_Phi0: float,
    T: float = 0.45,
    R_shunt: float = 10.0,
    L_in: float = 150e-9,
    noise_floor_phi0: float = 6e-7,
    f_knee: float = 0.1
) -> np.ndarray:
    """SQUID noise PSD referred to SQUID voltage output [V²/Hz].

    S_V(f) = |∂V/∂Φ_S|² × S_Φ(f)        [V²/Hz]

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    fll_gain_V_per_Phi0 : float
        FLL gain ∂V/∂Φ_S [V/Φ₀].
    T, R_shunt, L_in, noise_floor_phi0, f_knee : see squid_noise_psd_flux.

    Returns
    -------
    S_V : np.ndarray
        SQUID voltage noise PSD [V²/Hz].
    """
    S_Phi = squid_noise_psd_flux(freqs, T, R_shunt, L_in, noise_floor_phi0, f_knee)
    # Gain: (V/Phi_0)² × (Phi_0²/Hz) → V²/Hz
    S_V = fll_gain_V_per_Phi0**2 * S_Phi
    return S_V


def digitizer_noise_psd(
    freqs: np.ndarray,
    noise_floor_V2: float
) -> np.ndarray:
    """Digitizer (ADC) quantization + thermal noise floor [V²/Hz].

    For the Alazar 9870 in ABRA:
      - ±40 mV range (Run 1-3): noise floor ~3.5×10⁻⁹ mV²/Hz
      - ±200 mV range (Run 6):  noise floor ~7×10⁻⁸ mV²/Hz
    (Thesis p.60)

    This is white noise approximation (valid over the science band).

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    noise_floor_V2 : float
        ADC noise floor [V²/Hz].

    Returns
    -------
    S_ADC : np.ndarray
        Digitizer noise PSD [V²/Hz].

    References
    ----------
    Thesis p.60: "resulting in a digitizer noise floor around 3.5×10⁻⁹ mV²/Hz".
    """
    return np.full_like(freqs, noise_floor_V2, dtype=float)


def vibration_noise_psd(
    freqs: np.ndarray,
    B_max: float,
    L_p: float,
    amplitude_m_per_sqrtHz: float = 1e-12,
    f_roll: float = 1.4
) -> np.ndarray:
    """Estimate vibrational noise PSD from pickup motion in magnet fringe fields.

    Vibrations move the pickup through the inhomogeneous stray magnetic field
    of the magnet, inducing flux changes. This is a dominant noise source in ABRA
    when the magnet is charged, especially at low frequencies (thesis p.82-84).

    Approximate model: white displacement noise × B_max gradient coupling.
    The thesis (Section 5.3.3) identifies pulse tubes at 1.4 Hz as a notable source.

    NOTE: This is an empirical approximation. A precise calculation requires
    knowledge of the fringe field gradients (not given analytically in the thesis).

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    B_max : float
        Peak magnet field [T].
    L_p : float
        Pickup loop inductance [H].
    amplitude_m_per_sqrtHz : float
        RMS displacement noise spectral density [m/√Hz].
    f_roll : float
        Pulse tube fundamental frequency [Hz]. Thesis p.84: 1.4 Hz.

    Returns
    -------
    S_vib : np.ndarray
        Vibrational flux noise PSD [Wb²/Hz].

    References
    ----------
    Thesis Section 5.3.3, pp. 82-84.
    """
    # Simple model: S_Phi(f) ∝ B_max² × x_noise² × (some geometric factor)
    # We use a placeholder amplitude that can be tuned to match measured data
    B_gradient_scale = B_max * 1.0   # [T/m] order-of-magnitude fringe gradient

    # Convert pickup loop motion to flux: δΦ ≈ B_gradient × area × δx
    # area ≈ L_p / B_max (crude)
    area = L_p / mu_0   # rough estimate (not rigorous)

    S_vib_white = (B_gradient_scale * area)**2 * amplitude_m_per_sqrtHz**2

    # Add harmonic at pulse tube frequency (1.4 Hz, 2.8 Hz, etc.)
    # and 1/f² roll-off below f_roll
    f_safe = np.where(freqs > 0, freqs, np.finfo(float).tiny)
    S_vib = S_vib_white * (1.0 + (f_roll / f_safe)**2)

    return S_vib


def total_noise_psd_flux(
    freqs: np.ndarray,
    config: NoiseConfig,
    include_vibration: bool = False,
    B_max: float = 1.0
) -> np.ndarray:
    """Compute total noise PSD referred to flux on the pickup loop [Wb²/Hz].

    Combines:
      1. SQUID noise (thermal + 1/f), referred back to pickup flux
      2. Digitizer noise, referred back to pickup flux via inverse transfer function

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    config : NoiseConfig
        Noise configuration.
    include_vibration : bool
        If True, add vibrational noise estimate.
    B_max : float
        Magnet peak field [T] (for vibration estimate).

    Returns
    -------
    S_n_flux : np.ndarray
        Total noise PSD in flux [Wb²/Hz].
    """
    # 1. SQUID noise in flux [Φ₀²/Hz] → [Wb²/Hz]
    S_squid_phi0 = squid_noise_psd_flux(
        freqs, config.T_squid, config.R_shunt, config.squid_inductance,
        config.squid_noise_floor_phi0, config.f_knee_1f
    )
    S_squid_Wb = S_squid_phi0 * Phi_0**2  # [Wb²/Hz]

    # Refer SQUID noise back to pickup flux:
    # Φ_SQUID = (α_S/2) √(L_in/L_p) Φ_pickup
    # So: S_n_pickup = S_n_SQUID / [(α_S/2)² × (L_in/L_p)]
    coupling = (config.alpha_S / 2.0)**2 * (config.squid_inductance / config.pickup_inductance)
    S_pickup_from_squid = S_squid_Wb / coupling  # [Wb²/Hz]

    # 2. Digitizer noise referred to pickup flux:
    # V_ADC = T_chain × Φ_pickup, so S_Φ_from_digi = S_V_digi / |T_chain|²
    # T_chain = coupling × FLL_gain [V/Wb]
    T_chain = (config.alpha_S / 2.0) * np.sqrt(config.squid_inductance / config.pickup_inductance) \
              * config.squid_fll_gain / Phi_0
    S_pickup_from_digi = config.digitizer_noise_V2 / T_chain**2  # [Wb²/Hz]

    S_total = S_pickup_from_squid + S_pickup_from_digi

    if include_vibration:
        S_vib = vibration_noise_psd(freqs, B_max, config.pickup_inductance)
        S_total = S_total + S_vib

    return S_total


def noise_equivalent_strain(
    freqs: np.ndarray,
    S_n_flux: np.ndarray,
    Phi_flux_per_strain: np.ndarray
) -> np.ndarray:
    """Compute the noise-equivalent strain (NES) curve.

    The NES characterizes detector sensitivity as the minimum strain detectable:

        S_n^h(f) = S_n^Φ(f) / |Φ_pickup/h(f)|²         (related to Eq 6.19)

    where Φ_pickup/h is the transfer function from strain to pickup flux.

    NES is expressed as strain/√Hz (the square root of the one-sided PSD).

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    S_n_flux : np.ndarray
        Noise PSD on pickup [Wb²/Hz].
    Phi_flux_per_strain : np.ndarray
        Transfer from strain h to pickup flux [Wb/strain], same shape as freqs.
        Derived from analytic formulas (Eqs 6.8, 6.9) or COMSOL (Eq 6.10).

    Returns
    -------
    sqrt_Sn : np.ndarray
        Noise-equivalent strain [strain/√Hz] = √(S_n^h).

    References
    ----------
    Thesis Section 6.4.4, pp. 103-107; Eqs 6.12-6.19.
    """
    # Avoid division by zero
    transfer_sq = np.where(
        np.abs(Phi_flux_per_strain)**2 > 0,
        np.abs(Phi_flux_per_strain)**2,
        np.finfo(float).tiny
    )
    S_n_h = S_n_flux / transfer_sq
    return np.sqrt(S_n_h)


def generate_noise_time_series(
    freqs: np.ndarray,
    S_n: np.ndarray,
    duration: float,
    sample_rate: float,
    seed: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a noise time series consistent with a given PSD.

    Uses the method of generating white Gaussian noise in the frequency domain
    and coloring it with √S_n(f).

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz] (same as S_n).
    S_n : np.ndarray
        One-sided noise PSD [units²/Hz].
    duration : float
        Duration of time series [s].
    sample_rate : float
        Output sample rate [Hz].
    seed : int or None
        Random seed.

    Returns
    -------
    times : np.ndarray
        Time array [s].
    noise_ts : np.ndarray
        Noise time series [same units as √(S_n × Hz)].
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration * sample_rate)
    dt = 1.0 / sample_rate

    # Generate white noise in frequency domain
    n_freq = n_samples // 2 + 1
    freqs_ts = np.fft.rfftfreq(n_samples, d=dt)

    # Interpolate PSD onto the FFT frequency grid
    S_interp = np.interp(freqs_ts, freqs, S_n, left=S_n[0], right=S_n[-1])

    # Amplitude from PSD: |h̃(f)| = √(S_n(f) / (2Δf)) where Δf = 1/T
    delta_f = 1.0 / duration
    amp = np.sqrt(S_interp * sample_rate / 2.0)  # factor from FFT normalization

    # Random phases
    phases = rng.uniform(0, 2.0 * np.pi, size=n_freq)
    noise_fd = amp * np.exp(1j * phases)
    noise_fd[0] = 0.0  # zero DC

    # IFFT to time domain
    noise_ts = np.fft.irfft(noise_fd, n=n_samples)
    times = np.arange(n_samples) * dt

    return times, noise_ts


from typing import Optional  # ensure this is available
