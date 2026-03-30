"""
daq.py — Data acquisition simulation: time series and PSD generation.

Simulates the ABRA data acquisition system following
Pappas Kaliroe PhD Thesis 2024, Section 4.4 (pp. 62-64).

Key functionality:
  - Time series collection (Section 4.4.1)
  - Power spectral density (PSD) construction (Section 4.4.2)
  - PSD averaging (F_10M and F_1M streams)
  - Frequency resolution: Δf = 1/T where T = segment length

Units: follows ABRA convention (output in mV²/Hz on the digitizer side).
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List, Tuple


@dataclass
class DAQConfig:
    """Configuration for the ABRA data acquisition system.

    Attributes
    ----------
    sample_rate : float
        ADC sampling rate [Hz]. Thesis p.60: 10 MS/s.
    segment_duration : float
        Duration of each PSD segment [s]. F_10M: 10 s. Thesis p.64.
    n_avg : int
        Number of PSDs to average. F_10M: 80 (→ 800 s), F_1M: 16 (→ 1600 s). Thesis p.64.
    window : str
        Window function for FFT. Default: 'hann'. Applied to reduce spectral leakage.
    """
    sample_rate: float = 1e7         # Hz (10 MS/s)
    segment_duration: float = 10.0   # s
    n_avg: int = 80                  # number of averages
    window: str = 'hann'

    @property
    def n_samples_per_segment(self) -> int:
        """Number of samples per PSD segment."""
        return int(self.segment_duration * self.sample_rate)

    @property
    def delta_f(self) -> float:
        """Frequency resolution Δf = 1/T [Hz].

        Thesis p.64: "The frequency step is determined by the sampling rate and
        the length of the data being transformed, Δf = 1/T."
        """
        return 1.0 / self.segment_duration

    @property
    def nyquist_frequency(self) -> float:
        """Nyquist frequency [Hz]."""
        return self.sample_rate / 2.0


def compute_psd_segment(
    time_series: np.ndarray,
    sample_rate: float,
    window: str = 'hann',
    units: str = 'V'
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the one-sided PSD of a single time-series segment.

    Uses the periodogram method: PSD = |FFT|² / (N × Δf) where the
    result is a one-sided (positive frequencies only) power spectrum.

    The ABRA PSD is in units of mV²/Hz (thesis p.62, Fig 4-6).

    Parameters
    ----------
    time_series : np.ndarray
        Single segment of voltage time series [V].
    sample_rate : float
        Sampling rate [Hz].
    window : str
        Window function: 'hann', 'hamming', 'boxcar', 'blackman'.
    units : str
        Input units: 'V' (default) or 'mV'. Output will be in [units²/Hz].

    Returns
    -------
    freqs : np.ndarray
        Frequency array [Hz] (one-sided, length N//2+1).
    psd : np.ndarray
        One-sided PSD [units²/Hz].

    Notes
    -----
    Thesis p.62: "averaged power spectral densities (PSDs) ...
    formed from squared fast Fourier transforms ... units of mV²/Hz."

    The frequency step is Δf = sample_rate / N = 1 / (N × dt).
    """
    n = len(time_series)
    dt = 1.0 / sample_rate

    # Apply window function
    if window == 'hann':
        win = np.hanning(n)
    elif window == 'hamming':
        win = np.hamming(n)
    elif window == 'blackman':
        win = np.blackman(n)
    else:  # 'boxcar' or none
        win = np.ones(n)

    # Window normalization factor (to preserve power)
    win_norm = np.sum(win**2)

    # FFT and one-sided PSD
    fft_vals = np.fft.rfft(time_series * win)
    freqs = np.fft.rfftfreq(n, d=dt)

    # PSD: |FFT|² × 2 / (sample_rate × win_norm)
    # Factor 2 for one-sided spectrum (except DC and Nyquist)
    psd = 2.0 * np.abs(fft_vals)**2 / (sample_rate * win_norm)

    # DC and Nyquist components are not doubled
    psd[0]  /= 2.0
    if n % 2 == 0:
        psd[-1] /= 2.0

    return freqs, psd


def compute_averaged_psd(
    time_series: np.ndarray,
    config: DAQConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute the averaged PSD from a long time series.

    Divides the time series into segments, computes a PSD for each,
    and averages them together (Bartlett/Welch method).

    This implements the F_10M or F_1M data stream described in thesis p.64.

    Parameters
    ----------
    time_series : np.ndarray
        Full time series [V] (length ≥ N_samples_per_segment × n_avg).
    config : DAQConfig
        DAQ configuration.

    Returns
    -------
    freqs : np.ndarray
        Frequency array [Hz].
    psd_avg : np.ndarray
        Averaged PSD [V²/Hz].
    n_averaged : int
        Actual number of segments averaged.

    Notes
    -----
    Thesis p.64: "The first stream performed an FFT on 10 seconds of data at
    a time to get the PSDs, then averaged 80 PSDs together."
    """
    seg_len = config.n_samples_per_segment
    n_total = len(time_series)
    n_segs = min(n_total // seg_len, config.n_avg)

    if n_segs == 0:
        raise ValueError(
            f"Time series too short: need {seg_len} samples per segment, "
            f"got {n_total} total."
        )

    psd_sum = None
    for i in range(n_segs):
        seg = time_series[i * seg_len : (i + 1) * seg_len]
        freqs, psd = compute_psd_segment(seg, config.sample_rate, config.window)
        if psd_sum is None:
            psd_sum = psd.copy()
        else:
            psd_sum += psd

    psd_avg = psd_sum / n_segs
    return freqs, psd_avg, n_segs


def inject_signal_into_timeseries(
    noise_ts: np.ndarray,
    signal_ts: np.ndarray,
    injection_time: float,
    sample_rate: float
) -> np.ndarray:
    """Inject a signal waveform into a noise time series at a specified time.

    Used to simulate the signal injection recovery test described in
    thesis Section 6.4.6.

    Parameters
    ----------
    noise_ts : np.ndarray
        Background noise time series [V].
    signal_ts : np.ndarray
        Signal waveform to inject [V].
    injection_time : float
        Time at which to place the signal [s].
    sample_rate : float
        Sample rate [Hz].

    Returns
    -------
    data_ts : np.ndarray
        Noise + signal time series [V].
    """
    data = noise_ts.copy()
    idx_start = int(injection_time * sample_rate)
    idx_end   = idx_start + len(signal_ts)

    if idx_end > len(data):
        # Truncate signal if it extends beyond the time series
        sig_len = len(data) - idx_start
        data[idx_start:] += signal_ts[:sig_len]
    else:
        data[idx_start:idx_end] += signal_ts

    return data


def psd_to_flux_psd(
    freqs: np.ndarray,
    psd_V: np.ndarray,
    transfer_function_V_per_Wb: np.ndarray
) -> np.ndarray:
    """Convert voltage PSD to flux PSD on pickup loop.

    S_Φ(f) = S_V(f) / |T(f)|²    [Wb²/Hz]

    Used in NES calculation (Eq 6.19, thesis p.106):

        F̄_{V_ADC}(f) × T⁻¹(f)² = F_{Φ_pickup}(f)

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    psd_V : np.ndarray
        Voltage PSD on ADC [V²/Hz].
    transfer_function_V_per_Wb : np.ndarray
        Transfer function magnitude [V/Wb] at each frequency.

    Returns
    -------
    psd_flux : np.ndarray
        Flux PSD on pickup [Wb²/Hz].

    References
    ----------
    Thesis Eq 6.19, p.106.
    """
    T_sq = np.where(
        np.abs(transfer_function_V_per_Wb)**2 > 0,
        np.abs(transfer_function_V_per_Wb)**2,
        np.finfo(float).tiny
    )
    return psd_V / T_sq


def simulate_timeseries_with_signal(
    signal_ts: np.ndarray,
    noise_psd: np.ndarray,
    noise_freqs: np.ndarray,
    sample_rate: float,
    seed: Optional[int] = None
) -> np.ndarray:
    """Generate a simulated time series = signal + colored noise.

    Parameters
    ----------
    signal_ts : np.ndarray
        Deterministic signal time series [V] (output of pipeline).
    noise_psd : np.ndarray
        One-sided noise PSD [V²/Hz] at frequencies noise_freqs.
    noise_freqs : np.ndarray
        Frequency array for noise PSD [Hz].
    sample_rate : float
        Sample rate [Hz].
    seed : int or None
        Random seed.

    Returns
    -------
    data_ts : np.ndarray
        Simulated data = signal + noise [V].
    """
    from .noise import generate_noise_time_series
    duration = len(signal_ts) / sample_rate
    _, noise_ts = generate_noise_time_series(
        noise_freqs, noise_psd, duration, sample_rate, seed=seed
    )
    # Align lengths
    min_len = min(len(signal_ts), len(noise_ts))
    return signal_ts[:min_len] + noise_ts[:min_len]


from typing import Optional  # ensure Optional is available
