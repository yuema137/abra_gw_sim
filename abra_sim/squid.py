"""
squid.py — SQUID noise model and flux-to-voltage transfer function.

Models the DC SQUID response for the ABRACADABRA detector, following
Pappas Kaliroe PhD Thesis 2024, Section 4.2.2 (pp. 58-60).

Key formulas implemented:
  Eq 4.2  — Josephson phase evolution dδ/dt = 2eU/ℏ
  Eq 4.3  — Stewart-McCumber parameter β_C
  Eq 4.4  — IV characteristic V = R(I²-I₀²)^{1/2}
  Eq 5.4  — SQUID-coupled flux Φ_SQUID ≈ (α_S/2) √(L/L_p) Φ_pickup

Units: SI throughout.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

_CONST_PATH = Path(__file__).parent.parent / "constants.json"
with open(_CONST_PATH) as _f:
    _CONSTS = json.load(_f)

Phi_0  = _CONSTS["Phi_0"]["value"]   # Wb (flux quantum)
k_B    = _CONSTS["k_B"]["value"]     # J/K
e_ch   = _CONSTS["e_charge"]["value"] # C
hbar   = _CONSTS["hbar"]["value"]    # J·s


@dataclass
class SQUIDParams:
    """Parameters for the DC Magnicon SQUID used in ABRA.

    Attributes
    ----------
    L_in : float
        SQUID input inductance [H]. Table 4.1: 150 nH.
    M_in : float
        Mutual inductance between pickup and SQUID input coil [H]. Table 4.1: 2.5 nH.
    alpha_S : float
        Geometric coupling constant (dimensionless). Thesis p.67: α_S ≈ 1/√2.
    flux_to_voltage_gain : float
        FLL flux-to-voltage conversion: ∂V/∂Φ_S [V/Φ₀].
        Run 3: 4.3 V/Φ₀, Run 1: 1.29 V/Φ₀. Thesis p.60.
    operating_temperature : float
        SQUID operating temperature [K]. Thesis p.60: ~450 mK.
    noise_floor_flux_squid_per_Hz : float
        SQUID intrinsic flux noise floor [Φ₀²/Hz]. Thesis p.59: ~0.6 μΦ₀²/Hz at 4.2K.
    shunt_resistance : float
        SQUID shunt resistance [Ω]. Typical: 5–20 Ω.
    critical_current : float
        Junction critical current I₀ [A]. Typical: 1–10 μA.
    """
    L_in: float = 150e-9             # H
    M_in: float = 2.5e-9             # H
    alpha_S: float = 1.0/np.sqrt(2)  # dimensionless
    flux_to_voltage_gain: float = 4.3  # V/Phi_0
    operating_temperature: float = 0.45  # K
    noise_floor_flux_squid_per_Hz: float = 6e-7  # Phi_0²/Hz
    shunt_resistance: float = 10.0   # Ω  (typical for Magnicon)
    critical_current: float = 5e-6   # A  (typical for Magnicon)

    @classmethod
    def from_config(cls, config: dict) -> "SQUIDParams":
        """Construct SQUIDParams from a run config dict."""
        sq = config.get("squid", {})
        return cls(
            L_in=sq.get("L_in", {}).get("value", 150e-9),
            M_in=sq.get("M_in", {}).get("value", 2.5e-9),
            alpha_S=sq.get("alpha_S", {}).get("value", 1.0/np.sqrt(2)),
            flux_to_voltage_gain=sq.get("flux_to_voltage_gain", {}).get("value", 4.3),
            operating_temperature=sq.get("operating_temperature", {}).get("value", 0.45),
            noise_floor_flux_squid_per_Hz=sq.get("noise_floor_flux", {}).get("value", 6e-7),
        )

    @property
    def flux_to_voltage_gain_SI(self) -> float:
        """FLL gain in SI units [V/Wb] = (V/Φ₀) / Φ₀."""
        return self.flux_to_voltage_gain / Phi_0   # [V/Wb]

    @property
    def josephson_frequency_at_I0R(self) -> float:
        """Josephson frequency at voltage V = I₀ R [Hz].

        ω_J = 2πV/Φ₀  (Eq 4.2)
        """
        V = self.critical_current * self.shunt_resistance
        return 2.0 * np.pi * V / Phi_0


def stewart_mccumber_parameter(
    critical_current: float,
    shunt_resistance: float,
    junction_capacitance: float
) -> float:
    """Compute the Stewart-McCumber parameter β_C.

    β_C ≡ 2π I₀ R² C / Φ₀ = ω_J RC                             (Eq 4.3)

    For β_C ≪ 1 (no hysteresis), the IV characteristic approaches V ≈ IR.

    Parameters
    ----------
    critical_current : float
        Junction critical current I₀ [A].
    shunt_resistance : float
        Shunt resistance R [Ω].
    junction_capacitance : float
        Junction self-capacitance C [F].

    Returns
    -------
    beta_C : float
        Stewart-McCumber parameter [dimensionless].

    References
    ----------
    Thesis Eq 4.3, p.58.
    """
    omega_j = 2.0 * np.pi * critical_current * shunt_resistance / Phi_0
    return omega_j * shunt_resistance * junction_capacitance


def squid_iv_characteristic(
    current: np.ndarray,
    critical_current: float,
    shunt_resistance: float
) -> np.ndarray:
    """IV characteristic in the low-hysteresis limit (β_C ≪ 1).

    V = R (I² - I₀²)^{1/2}    for |I| > I₀              (Eq 4.4)
    V = 0                       for |I| ≤ I₀

    Parameters
    ----------
    current : np.ndarray
        Bias current [A].
    critical_current : float
        Critical current I₀ [A].
    shunt_resistance : float
        Shunt resistance R [Ω].

    Returns
    -------
    voltage : np.ndarray
        Junction voltage [V].

    References
    ----------
    Thesis Eq 4.4, p.58.
    """
    I = np.asarray(current)
    I0 = critical_current
    R = shunt_resistance
    V = np.where(np.abs(I) > I0,
                 R * np.sqrt(I**2 - I0**2),
                 0.0)
    return V


def squid_thermal_noise_psd(
    freqs: np.ndarray,
    shunt_resistance: float,
    temperature: float
) -> np.ndarray:
    """Compute the SQUID thermal (Johnson) noise current PSD.

    Thermal noise from shunt resistors:
        S_I(ω) = 2 k_B T / (π R)     [A²/Hz]

    This is white noise (no ω dependence) in the relevant frequency range.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    shunt_resistance : float
        Shunt resistance R [Ω].
    temperature : float
        Temperature [K].

    Returns
    -------
    S_I : np.ndarray
        Noise current PSD [A²/Hz].

    References
    ----------
    Thesis p.59: "S_I(ω) = 2k_B T / (πR)".
    """
    S_I = np.full_like(freqs, 2.0 * k_B * temperature / (np.pi * shunt_resistance))
    return S_I


def squid_flux_noise_psd(
    freqs: np.ndarray,
    params: SQUIDParams,
    f_knee: float = 0.1
) -> np.ndarray:
    """Compute the total SQUID flux noise spectral density.

    Combines:
      1. Thermal (white) noise floor: S_Φ_white ≈ 0.6 μΦ₀²/Hz at 4.2K (thesis p.59)
      2. 1/f (flicker) noise: dominant below ~0.1 Hz (thesis p.59)

    Total: S_Φ(f) = S_Φ_white × (1 + f_knee/f)

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    params : SQUIDParams
        SQUID parameters.
    f_knee : float
        1/f knee frequency [Hz]. Thesis p.59: "flicker noise below 0.1 Hz".

    Returns
    -------
    S_Phi : np.ndarray
        SQUID flux noise PSD [Φ₀²/Hz].

    References
    ----------
    Thesis p.59 (noise floor), Section 5.3 (noise sources).
    """
    S_white = params.noise_floor_flux_squid_per_Hz
    S_Phi = S_white * (1.0 + f_knee / np.where(freqs > 0, freqs, np.finfo(float).tiny))
    return S_Phi


def squid_flux_noise_in_wb(
    freqs: np.ndarray,
    params: SQUIDParams,
    f_knee: float = 0.1
) -> np.ndarray:
    """SQUID flux noise PSD in SI units [Wb²/Hz].

    Converts from Φ₀²/Hz to Wb²/Hz.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    params : SQUIDParams
        SQUID parameters.
    f_knee : float
        1/f knee frequency [Hz].

    Returns
    -------
    S_Phi_wb : np.ndarray
        Flux noise PSD [Wb²/Hz].
    """
    return squid_flux_noise_psd(freqs, params, f_knee) * Phi_0**2


def flux_to_voltage(
    Phi_signal: np.ndarray,
    params: SQUIDParams
) -> np.ndarray:
    """Convert flux signal to SQUID voltage output in FLL mode.

    In flux-locked loop (FLL) mode, the SQUID output voltage is linear in flux:

        V_SQUID(t) = (∂V/∂Φ_S) × Φ_SQUID(t)        [V/Φ₀ × Φ₀ = V]

    where ∂V/∂Φ_S is the FLL gain and Φ_SQUID is in units of Φ₀.

    Parameters
    ----------
    Phi_signal : np.ndarray
        SQUID flux signal [Wb].
    params : SQUIDParams
        SQUID parameters.

    Returns
    -------
    V_squid : np.ndarray
        SQUID voltage output [V].
    """
    # Convert flux [Wb] → flux in units of Φ₀, then apply FLL gain [V/Φ₀]
    Phi_in_Phi0 = Phi_signal / Phi_0
    return params.flux_to_voltage_gain * Phi_in_Phi0


def squid_transfer_function(
    freqs: np.ndarray,
    params: SQUIDParams,
    L_p: float,
    f_bandwidth: float = 6e6
) -> np.ndarray:
    """Transfer function for flux-on-pickup to voltage at SQUID output.

    The full chain: Φ_pickup → (inductive coupling) → Φ_SQUID → (FLL) → V_out

    Transfer function magnitude (frequency-independent below bandwidth):

        T(f) = (α_S/2) √(L_in/L_p) × (∂V/∂Φ_S) / Φ₀  [V/Wb]

    Limited to f < f_bandwidth (SQUID bandwidth, thesis p.60: 6 MHz).

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    params : SQUIDParams
        SQUID parameters.
    L_p : float
        Total pickup loop inductance [H].
    f_bandwidth : float
        SQUID/amplifier bandwidth [Hz]. Thesis p.60: 6 MHz.

    Returns
    -------
    T : np.ndarray
        Transfer function magnitude [V/Wb].
    """
    # Coupling factor (Eq 5.4): (α_S/2) √(L_in/L_p)
    coupling = (params.alpha_S / 2.0) * np.sqrt(params.L_in / L_p)

    # FLL gain [V/Wb]
    fll_gain = params.flux_to_voltage_gain_SI

    # Total: [V/Wb]
    T_dc = coupling * fll_gain

    # Apply bandwidth roll-off (simple 1-pole low-pass)
    T = T_dc / np.sqrt(1.0 + (freqs / f_bandwidth)**2)

    return T
