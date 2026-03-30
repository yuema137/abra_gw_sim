"""
pipeline.py — End-to-end simulation pipeline for ABRACADABRA-GW.

Connects all modules into a complete signal chain:

  GW source → [GW flux on pickup] → [SQUID response] → [Filter + digitizer] → [ADC data]

and equivalently for the axion signal. Follows the analysis pipeline described in
Pappas Kaliroe PhD Thesis 2024, Sections 6.4 (pp. 97-107).

Pipeline steps:
  1. Generate GW strain h+(f), h×(f) for binary merger (Section 6.4.1)
  2. Compute pickup flux Φ_pickup(f) from analytic formulas (Eqs 6.8, 6.9)
  3. Apply SQUID transfer function → V_SQUID(f)
  4. Apply readout chain (filters, digitizer) → V_ADC(t)
  5. Add noise → simulated data V_data(t)
  6. Compute PSD → F̄_{V_ADC}(f)

For the NES calculation, the inverse chain maps noise back to strain sensitivity.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Dict

from .gw_signal import (
    BinaryMergerParams, GWPolarizations,
    generate_binary_chirp, chirp_to_time_domain
)
from .detector_geometry import (
    ToroidGeometry, gw_flux_spectrum,
    geometric_constant_gv_flux_method
)
from .squid import SQUIDParams, squid_transfer_function
from .readout import DigitizerParams, apply_bandpass_filter, signal_chain_transfer_function
from .noise import NoiseConfig, total_noise_psd_flux, noise_equivalent_strain
from .daq import DAQConfig, compute_averaged_psd, simulate_timeseries_with_signal


@dataclass
class ABRASimConfig:
    """Complete configuration for one ABRA simulation run.

    Loads all parameters from JSON config files + physical constants.
    """
    run_config_path: str
    pickup_type: str = 'figure8'   # 'figure8' (GW) or 'circular' (axion)
    theta_h: float = np.pi / 2.0   # optimal GW angle (thesis p.99)
    phi_h: float   = np.pi / 2.0   # optimal GW angle (thesis p.99)

    def __post_init__(self):
        with open(self.run_config_path) as f:
            self.config = json.load(f)

    @property
    def toroid(self) -> ToroidGeometry:
        m = self.config["magnet"]
        return ToroidGeometry(
            R_in=m["R_in"]["value"],
            R_out=m["R_out"]["value"],
            height=m["height"]["value"],
            B_max=m["B_max"]["value"]
        )

    @property
    def squid(self) -> SQUIDParams:
        return SQUIDParams.from_config(self.config)

    @property
    def digitizer(self) -> DigitizerParams:
        return DigitizerParams.from_config(self.config)

    @property
    def r_pickup(self) -> float:
        if self.pickup_type == 'figure8':
            return self.config["gw_pickup"]["r_fig8"]["value"]
        else:
            return self.config["axion_pickup"]["radius"]["value"]

    @property
    def L_p(self) -> float:
        return self.config["readout_circuit"]["L_p"]["value"]

    @property
    def filter_f_low(self) -> float:
        return self.config["filters"]["highpass_cutoff"]["value"]

    @property
    def filter_f_high(self) -> float:
        return self.config["filters"]["science_band_high"]["value"]

    @property
    def source_params(self) -> BinaryMergerParams:
        src = self.config["gw_source_template"]
        return BinaryMergerParams.from_solar_masses(
            M1_solar=src["M1_solar"]["value"],
            M2_solar=src["M2_solar"]["value"],
            distance_m=src["distance_Mpc"]["value"] * 3.085677581e22,
            inclination=src["inclination"]["value"],
            t_coalescence=src["t_coalescence"]["value"]
        )


@dataclass
class PipelineResult:
    """Container for end-to-end simulation results."""
    freqs: np.ndarray           # Frequency array [Hz]
    h_plus: np.ndarray          # GW h+ strain [dimensionless]
    h_cross: np.ndarray         # GW h× strain [dimensionless]
    Phi_pickup: np.ndarray      # Pickup flux [Wb]
    V_adc_freq: np.ndarray      # ADC voltage (frequency domain) [V]
    transfer_function: np.ndarray  # Full chain T(f) [V/Wb]
    times: Optional[np.ndarray] = None
    V_adc_time: Optional[np.ndarray] = None
    noise_psd: Optional[np.ndarray] = None
    nes: Optional[np.ndarray] = None


def run_gw_simulation(
    sim_config: ABRASimConfig,
    f_low: float = 10e3,
    f_high: Optional[float] = None,
    n_freqs: int = 50000,
    compute_time_domain: bool = True,
    include_noise: bool = True,
    seed: Optional[int] = 42
) -> PipelineResult:
    """Run the full GW signal simulation pipeline.

    Implements the signal chain from thesis Section 6.4.1 (pp. 97-99):

      h+(ω), h×(ω)  →  Φ_pickup(ω)  →  V_ADC(ω)

    Steps:
      1. Generate binary chirp waveform h+, h× [Eq 6.10 setup]
      2. Compute pickup flux via analytic formula [Eq 6.9 for figure-8]
      3. Apply SQUID + readout transfer function [Eq 6.11]
      4. (Optional) Convert to time domain and add noise

    Parameters
    ----------
    sim_config : ABRASimConfig
        Full simulation configuration.
    f_low : float
        Lower frequency bound [Hz]. Default 10 kHz (ABRA GW science band).
    f_high : float or None
        Upper frequency bound [Hz]. Default: f_ISCO of source.
    n_freqs : int
        Number of frequency points.
    compute_time_domain : bool
        If True, convert frequency-domain signal to time domain.
    include_noise : bool
        If True, add simulated noise to time-domain data.
    seed : int
        Random seed for noise.

    Returns
    -------
    PipelineResult
        All intermediate and final simulation products.

    References
    ----------
    Thesis Section 6.4.1 (templates), Eq 6.10-6.11, pp. 97-99.
    """
    geom    = sim_config.toroid
    squid   = sim_config.squid
    digi    = sim_config.digitizer
    source  = sim_config.source_params

    if f_high is None:
        f_high = min(source.f_isco, sim_config.filter_f_high)

    # Step 1: Generate GW strain waveform
    gw_pol = generate_binary_chirp(
        source,
        f_low=f_low,
        f_high=f_high,
        n_freqs=n_freqs,
        log_spacing=True
    )

    # Step 2: Pickup flux from GW strain (analytic formula)
    # Eq 6.9 for figure-8 or Eq 6.8 for circular
    Phi_pickup = gw_flux_spectrum(
        freqs=gw_pol.freqs,
        h_plus=gw_pol.h_plus,
        h_cross=gw_pol.h_cross,
        theta_h=sim_config.theta_h,
        phi_h=sim_config.phi_h,
        pickup_type=sim_config.pickup_type,
        r_pickup=sim_config.r_pickup,
        geom=geom
    )

    # Step 3: SQUID + readout transfer function T(f) [V/Wb]
    # T(f) = coupling × FLL gain × filter
    squid_gain_V_per_Wb = squid.flux_to_voltage_gain_SI * \
                          (squid.alpha_S / 2.0) * \
                          np.sqrt(squid.L_in / sim_config.L_p)

    T_chain = signal_chain_transfer_function(
        freqs=gw_pol.freqs,
        squid_gain_V_per_Wb=squid_gain_V_per_Wb,
        filter_f_low=sim_config.filter_f_low,
        filter_f_high=sim_config.filter_f_high,
        sample_rate=digi.sample_rate,
        filter_order=4
    )

    # V_ADC(f) = Φ_pickup(f) × T(f)   [Eq 6.11]
    V_adc_freq = Phi_pickup * T_chain

    result = PipelineResult(
        freqs=gw_pol.freqs,
        h_plus=gw_pol.h_plus,
        h_cross=gw_pol.h_cross,
        Phi_pickup=Phi_pickup,
        V_adc_freq=V_adc_freq,
        transfer_function=T_chain
    )

    # Step 4: Noise PSD
    noise_cfg = NoiseConfig(
        T_squid=squid.operating_temperature,
        R_shunt=squid.shunt_resistance,
        squid_noise_floor_phi0=squid.noise_floor_flux_squid_per_Hz,
        digitizer_noise_V2=digi.noise_floor_SI,
        squid_fll_gain=squid.flux_to_voltage_gain,
        pickup_inductance=sim_config.L_p,
        squid_inductance=squid.L_in,
        alpha_S=squid.alpha_S,
    )
    noise_psd_flux = total_noise_psd_flux(gw_pol.freqs, noise_cfg, include_vibration=False)
    result.noise_psd = noise_psd_flux

    # NES calculation (Eq 6.19)
    # Transfer: strain → flux = Phi_pickup / h_cross (at optimal angle h_cross dominates)
    h_cross_ref = np.where(np.abs(gw_pol.h_cross) > 0, np.abs(gw_pol.h_cross), np.finfo(float).tiny)
    phi_per_strain = np.abs(Phi_pickup) / h_cross_ref  # [Wb/strain]
    result.nes = noise_equivalent_strain(gw_pol.freqs, noise_psd_flux, phi_per_strain)

    # Step 5: Time domain (optional)
    if compute_time_domain:
        gw_td = chirp_to_time_domain(
            gw_pol,
            sample_rate=digi.sample_rate,
            f_low=f_low,
            f_high=f_high,
            bandpass=True
        )
        if gw_td.h_plus_t is not None:
            # Convert frequency-domain V_ADC to time domain using irfft.
            # Match the length of the time-domain GW signal array.
            n_td = len(gw_td.h_plus_t)
            freqs_uniform = np.fft.rfftfreq(n_td, d=1.0 / digi.sample_rate)
            V_adc_interp = (
                np.interp(freqs_uniform, gw_pol.freqs, V_adc_freq.real, left=0.0, right=0.0)
                + 1j * np.interp(freqs_uniform, gw_pol.freqs, V_adc_freq.imag, left=0.0, right=0.0)
            )
            V_signal_t = np.fft.irfft(V_adc_interp * n_td, n=n_td)
            t_arr = gw_td.times if gw_td.times is not None else np.arange(n_td) / digi.sample_rate
            result.times      = t_arr[:n_td]
            result.V_adc_time = V_signal_t

    return result


def compute_snr_broadband(
    signal_psd: np.ndarray,
    noise_psd: np.ndarray,
    freqs: np.ndarray,
    f_low: float,
    f_high: float
) -> float:
    """Compute matched-filter SNR for a broadband signal (frequency-domain).

    SNR² = 4 ∫_{f_low}^{f_high} |h̃(f)|² / S_n(f) df

    (Optimal matched-filter statistic, Maggiore 2007, Eq 7.167.)

    Parameters
    ----------
    signal_psd : np.ndarray
        Signal PSD |h̃(f)|² or |Φ̃(f)|² [units²/Hz].
    noise_psd : np.ndarray
        Noise PSD S_n(f) [same units²/Hz].
    freqs : np.ndarray
        Frequency array [Hz].
    f_low, f_high : float
        Integration band [Hz].

    Returns
    -------
    snr : float
        Signal-to-noise ratio [dimensionless].
    """
    mask = (freqs >= f_low) & (freqs <= f_high)
    df = np.diff(freqs[mask])[0] if np.sum(mask) > 1 else (freqs[1] - freqs[0])
    snr_sq = 4.0 * np.sum(signal_psd[mask] / np.where(noise_psd[mask] > 0, noise_psd[mask], np.finfo(float).tiny)) * df
    return np.sqrt(max(snr_sq, 0.0))


from typing import Optional  # ensure available
