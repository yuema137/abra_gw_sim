"""
readout.py — Electronics chain: filters, digitizer, and calibration.

Models the signal processing chain from SQUID voltage output to ADC digitizer,
following Pappas Kaliroe PhD Thesis 2024, Sections 4.2.3 (p.60) and 4.3 (p.61).

Key formulas implemented:
  Eq 4.5  — Calibration gain chain V_ADC/V_Sig = (V_ADC/V_SQUID)(V_SQUID/V_Φp)(V_Φp/V_C)(I_C/V_Sig)
  Eq 6.11 — GW template: Φ_pickup × T(f)_{Φ→V_ADC} = V_ADC

Units: SI throughout.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple


# ── Pure-numpy filter helpers (replaces scipy.signal) ─────────────────────

def _butterworth_lp_response(freqs: np.ndarray, f_high: float, order: int) -> np.ndarray:
    """Analytic magnitude response of Butterworth low-pass filter.

    |H(f)|² = 1 / (1 + (f/f_c)^{2n})

    Parameters
    ----------
    freqs : np.ndarray  Frequency array [Hz].
    f_high : float      Cutoff frequency [Hz].
    order : int         Filter order n.
    """
    return 1.0 / np.sqrt(1.0 + (freqs / f_high) ** (2 * order))


def _butterworth_hp_response(freqs: np.ndarray, f_low: float, order: int) -> np.ndarray:
    """Analytic magnitude response of Butterworth high-pass filter.

    |H(f)| = (f/f_c)^n / sqrt(1 + (f/f_c)^{2n})
    """
    x = freqs / f_low
    return (x ** order) / np.sqrt(1.0 + x ** (2 * order))


def _butterworth_bp_response(
    freqs: np.ndarray, f_low: float, f_high: float, order: int
) -> np.ndarray:
    """Magnitude response of cascaded HP × LP Butterworth band-pass filter."""
    freqs_safe = np.where(freqs > 0, freqs, 1e-30)
    H_lp = _butterworth_lp_response(freqs_safe, f_high, order)
    H_hp = _butterworth_hp_response(freqs_safe, f_low, order)
    return H_lp * H_hp

_CONST_PATH = Path(__file__).parent.parent / "constants.json"
with open(_CONST_PATH) as _f:
    _CONSTS = json.load(_f)


@dataclass
class DigitizerParams:
    """Parameters for the Alazar 9870 digitizer used in ABRA.

    Attributes
    ----------
    sample_rate : float
        Sampling rate [Hz]. Thesis p.60: 10 MS/s.
    voltage_range : float
        Full-scale voltage range (peak-to-peak / 2) [V]. Thesis p.60.
    n_bits : int
        ADC bit depth. Thesis p.60: 8 bits.
    noise_floor_mV2_per_Hz : float
        Digitizer noise floor [mV²/Hz]. Thesis p.60.
    """
    sample_rate: float = 1e7           # Hz (10 MS/s)
    voltage_range: float = 0.040       # V (±40 mV, Run 3)
    n_bits: int = 8
    noise_floor_mV2_per_Hz: float = 3.5e-9  # mV²/Hz (±40mV, Run 3)

    @classmethod
    def from_config(cls, config: dict) -> "DigitizerParams":
        """Build from run config dict."""
        digi = config.get("digitizer", {})
        return cls(
            sample_rate=digi.get("sample_rate", {}).get("value", 1e7),
            voltage_range=digi.get("voltage_range_pm", {}).get("value", 0.04),
            n_bits=digi.get("bits", {}).get("value", 8),
            noise_floor_mV2_per_Hz=digi.get("noise_floor", {}).get("value", 3.5e-9),
        )

    @property
    def nyquist_frequency(self) -> float:
        """Nyquist frequency = sample_rate / 2 [Hz]."""
        return self.sample_rate / 2.0

    @property
    def lsb_voltage(self) -> float:
        """Voltage per LSB = 2 × voltage_range / 2^n_bits [V]."""
        return 2.0 * self.voltage_range / (2**self.n_bits)

    @property
    def noise_floor_SI(self) -> float:
        """Digitizer noise floor in SI [V²/Hz] = noise_floor_mV2_per_Hz × 1e-6."""
        return self.noise_floor_mV2_per_Hz * 1e-6


def butter_bandpass(
    f_low: float,
    f_high: float,
    sample_rate: float,
    order: int = 4
):
    """Design a Butterworth band-pass filter.

    Implements the 5 MHz low-pass + 10/70 kHz high-pass combination used in ABRA.
    Thesis p.60: "5 MHz low-pass filter ... 70 kHz high-pass filter."

    Parameters
    ----------
    f_low : float
        High-pass cutoff frequency [Hz].
    f_high : float
        Low-pass cutoff frequency [Hz].
    sample_rate : float
        Sampling rate [Hz].
    order : int
        Filter order.

    Returns
    -------
    b, a : np.ndarray
        Filter coefficients (numerator, denominator).
    """
    # Return (f_low, f_high, order) as a filter "descriptor" — used by apply_bandpass_filter
    return (f_low, f_high, order, sample_rate)


def apply_bandpass_filter(
    signal: np.ndarray,
    f_low: float,
    f_high: float,
    sample_rate: float,
    order: int = 4
) -> np.ndarray:
    """Apply Butterworth band-pass filter to a time-series signal.

    Mimics the ABRA signal conditioning chain:
    "We use a 5 MHz low-pass filter ... band-pass filter from 10 kHz to 3 MHz."
    Thesis p.60, Section 6.4.2.

    Parameters
    ----------
    signal : np.ndarray
        Input time series [V or other units].
    f_low : float
        High-pass cutoff [Hz]. E.g., 70e3 (ABRA-GW).
    f_high : float
        Low-pass cutoff [Hz]. E.g., 3e6 (ABRA-GW science band).
    sample_rate : float
        Sampling rate [Hz].
    order : int
        Filter order. Default 4 (Butterworth).

    Returns
    -------
    filtered : np.ndarray
        Filtered time series.

    References
    ----------
    Thesis p.60 (filter chain), Section 6.4.2 (GW band-pass 10kHz–3MHz).
    """
    # FFT-domain band-pass filter (zero-phase, equivalent to forward-backward IIR)
    N = len(signal)
    freqs_fft = np.fft.rfftfreq(N, d=1.0 / sample_rate)
    H = _butterworth_bp_response(freqs_fft, f_low, f_high, order)
    sig_f = np.fft.rfft(signal)
    return np.fft.irfft(sig_f * H, n=N)


def filter_frequency_response(
    f_low: float,
    f_high: float,
    sample_rate: float,
    n_points: int = 10000,
    order: int = 4
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute frequency response of the band-pass filter.

    Parameters
    ----------
    f_low, f_high : float
        Filter cutoffs [Hz].
    sample_rate : float
        Sample rate [Hz].
    n_points : int
        Number of frequency points.
    order : int
        Filter order.

    Returns
    -------
    freqs : np.ndarray
        Frequency array [Hz].
    H : np.ndarray
        Complex frequency response (magnitude² = power transfer).
    """
    freqs_out = np.linspace(0, sample_rate / 2.0, n_points)
    H = _butterworth_bp_response(freqs_out, f_low, f_high, order)
    return freqs_out, H.astype(complex)


def digitize(
    voltage: np.ndarray,
    params: DigitizerParams
) -> np.ndarray:
    """Quantize an analog voltage to ADC units.

    Clips and quantizes to n_bits over ±voltage_range.

    Parameters
    ----------
    voltage : np.ndarray
        Analog voltage [V].
    params : DigitizerParams
        Digitizer parameters.

    Returns
    -------
    adc_counts : np.ndarray
        Quantized voltage [V] (same unit but discretized).
    """
    # Clip to range
    v_clip = np.clip(voltage, -params.voltage_range, params.voltage_range)
    # Quantize
    lsb = params.lsb_voltage
    return np.round(v_clip / lsb) * lsb


def calibration_gain(
    V_ADC_rms: float,
    V_SQUID_rms: float,
    V_Phi_p_rms: float,
    I_C_rms: float,
    V_Sig_rms: float
) -> dict:
    """Decompose the calibration gain chain into its components (Eq 4.5).

    The calibration measures the gain from signal generator voltage to ADC:

        V_ADC / V_Sig = (V_ADC/V_SQUID) × (V_SQUID/V_Φp) × (V_Φp/V_C) × (I_C/V_Sig)
                                                                              (Eq 4.5)

    where:
      - V_ADC/V_SQUID  : FLL electronics and filter gain
      - V_SQUID/V_Φp   : SQUID FLL flux-to-voltage gain (can be solved for)
      - V_Φp/V_C       : mutual inductance between cal loop and pickup (from COMSOL)
      - I_C/V_Sig      : attenuation from signal generator to cal loop (known)

    Parameters
    ----------
    V_ADC_rms : float
        RMS voltage measured on digitizer [V].
    V_SQUID_rms : float
        RMS voltage measured on SQUID [V]. This is the unknown to solve for.
    V_Phi_p_rms : float
        RMS voltage on pickup loop (from mutual inductance) [V].
    I_C_rms : float
        RMS current entering calibration loop [A].
    V_Sig_rms : float
        RMS voltage output from signal generator [V].

    Returns
    -------
    gains : dict
        Dictionary with individual gain terms and total gain.

    References
    ----------
    Thesis Eq 4.5, p.61.
    """
    g_adc_squid = V_ADC_rms  / V_SQUID_rms  # term 1: FLL/filter electronics
    g_squid_phi = V_SQUID_rms / V_Phi_p_rms  # term 2: SQUID flux-to-voltage
    g_phi_ic    = V_Phi_p_rms / I_C_rms      # term 3: mutual inductance M_CP [V/A = Ω]
    g_ic_vsig   = I_C_rms    / V_Sig_rms     # term 4: signal gen to cal loop [A/V = 1/Ω]

    total = g_adc_squid * g_squid_phi * g_phi_ic * g_ic_vsig

    return {
        "V_ADC_over_V_SQUID":  g_adc_squid,
        "V_SQUID_over_V_Phi_p": g_squid_phi,
        "V_Phi_p_over_I_C_SI": g_phi_ic,
        "I_C_over_V_Sig_SI":   g_ic_vsig,
        "total_gain_V_ADC_per_V_Sig": total
    }


def flux_to_adc_voltage(
    Phi_pickup: np.ndarray,
    transfer_function: np.ndarray,
) -> np.ndarray:
    """Convert pickup flux to ADC voltage using the calibrated transfer function.

    V_ADC(f) = Φ_pickup(f) × T(f)_{Φ_pickup→V_ADC}             (Eq 6.11)

    Parameters
    ----------
    Phi_pickup : np.ndarray
        Pickup flux (frequency domain) [Wb].
    transfer_function : np.ndarray
        Transfer function T(f) [V/Wb] (frequency domain, same shape as Phi_pickup).

    Returns
    -------
    V_ADC : np.ndarray
        ADC voltage (frequency domain) [V].

    References
    ----------
    Thesis Eq 6.11, p.98.
    """
    return Phi_pickup * transfer_function


def attenuator_gain(attenuation_dB: float) -> float:
    """Convert attenuation in dB to linear voltage gain.

    Parameters
    ----------
    attenuation_dB : float
        Attenuation [dB]. E.g., -40 dB means 1/100 voltage.

    Returns
    -------
    gain : float
        Linear voltage gain (< 1 for attenuation).
    """
    return 10.0**(attenuation_dB / 20.0)


def signal_chain_transfer_function(
    freqs: np.ndarray,
    squid_gain_V_per_Wb: float,
    filter_f_low: float,
    filter_f_high: float,
    sample_rate: float,
    filter_order: int = 4
) -> np.ndarray:
    """Full signal chain transfer function: flux on pickup → voltage on ADC.

    Combines SQUID coupling + FLL gain + band-pass filter:

        T(f) = T_SQUID(f) × H_filter(f)    [V/Wb]

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    squid_gain_V_per_Wb : float
        SQUID + FLL transfer function (DC value) [V/Wb].
    filter_f_low : float
        High-pass cutoff [Hz].
    filter_f_high : float
        Low-pass cutoff [Hz].
    sample_rate : float
        ADC sample rate [Hz].
    filter_order : int
        Butterworth filter order.

    Returns
    -------
    T : np.ndarray
        Complex transfer function [V/Wb].
    """
    # Filter frequency response
    _, H_filt = filter_frequency_response(
        filter_f_low, filter_f_high, sample_rate,
        n_points=len(freqs), order=filter_order
    )
    # Interpolate to requested freqs if needed (freqz returns uniform grid)
    f_filt = np.linspace(0, sample_rate / 2, len(H_filt))
    H_real = np.interp(freqs, f_filt, np.abs(H_filt))

    # SQUID gain (flat over science band)
    T = squid_gain_V_per_Wb * H_real
    return T
