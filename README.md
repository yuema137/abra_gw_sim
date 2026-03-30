# abra_gw_sim

A Python simulation library for the **ABRACADABRA-10cm** (ABRA) detector's gravitational-wave sensitivity, built strictly from the formulas in:

> Pappas Kaliroe, *PhD Thesis*, 2024 — Chapters 5 & 6

All physics, scaling exponents, and numerical constants trace directly back to equations cited inline throughout the codebase.

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Installation](#installation)
4. [Modules (`abra_sim/`)](#modules)
   - [gw_signal](#gw_signal)
   - [detector_geometry](#detector_geometry)
   - [axion_signal](#axion_signal)
   - [squid](#squid)
   - [noise](#noise)
   - [readout](#readout)
   - [daq](#daq)
   - [pipeline](#pipeline)
5. [Configuration Files](#configuration-files)
6. [Physical Constants](#physical-constants)
7. [Benchmark Suite](#benchmark-suite)
8. [Tests](#tests)
9. [Quick Start](#quick-start)
10. [References](#references)

---

## Overview

ABRACADABRA is a lumped-element detector designed to search for axion dark matter via the oscillating magnetic flux they induce on a toroidal pickup coil. This library extends the ABRA simulation framework to also model its sensitivity to **gravitational waves** from compact binary mergers, following the analysis in Thesis Chapter 6.

The signal chain modelled is:

```
GW source (TaylorF2 chirp)
    → GW pickup flux  Φ_pickup(f)       [Eqs. 6.8, 6.9]
    → SQUID coupling  Φ_SQUID(f)        [Eq. 5.4]
    → Readout chain   V_ADC(f)          [Eq. 6.11]
    → Noise floor     S_Φ(f)            [Eqs. 6.12–6.14]
    → Sensitivity     NES(f)  [Φ/h]⁻²  [Eqs. 6.15–6.19]
```

The axion signal path (Chapter 5) is also fully implemented and benchmarked.

---

## Project Structure

```
abra_gw_sim/
│
├── abra_sim/                   # Core physics library
│   ├── __init__.py             # Public API exports
│   ├── gw_signal.py            # TaylorF2 GW waveforms
│   ├── detector_geometry.py    # Toroidal B field & GW pickup flux
│   ├── axion_signal.py         # Axion DM field & SHM statistics
│   ├── squid.py                # SQUID noise model & coupling
│   ├── noise.py                # Noise-equivalent strain
│   ├── readout.py              # FLL + bandpass transfer function
│   ├── daq.py                  # ADC simulation & PSD construction
│   └── pipeline.py             # End-to-end simulation pipeline
│
├── benchmarks/                 # Modular benchmark suite
│   ├── base.py                 # BenchmarkBase + annotation helpers
│   ├── b1_gw_strain.py         # B1: TaylorF2 waveform verification
│   ├── b2_toroidal_field.py    # B2: DC toroidal field profile
│   ├── b3_pickup_flux.py       # B3: GW pickup flux spectra
│   ├── b4_squid_noise.py       # B4: SQUID flux noise PSD
│   ├── b5_nes.py               # B5: Noise-equivalent strain
│   ├── b6_axion_signal.py      # B6: Axion DM signal
│   ├── b7_full_pipeline.py     # B7: Full end-to-end pipeline
│   ├── b8_frequency_scaling.py # B8: ω³/ω² scaling verification
│   ├── run_benchmarks.py       # Auto-discovering runner (CLI)
│   ├── docs/                   # Per-benchmark markdown docs
│   │   ├── README.md
│   │   ├── B1_gw_strain.md
│   │   ├── ...
│   │   └── B8_frequency_scaling.md
│   └── figures/                # Generated benchmark plots (git-ignored)
│
├── tests/                      # pytest unit & integration tests
│   ├── test_gw_signal.py
│   ├── test_detector_geometry.py
│   ├── test_axion_signal.py
│   └── test_pipeline.py
│
├── config/
│   ├── run6_config.json        # ABRA Run 6 detector parameters (Table 4.1)
│   └── run3_config.json        # ABRA Run 3 detector parameters
│
├── constants.json              # All SI physical constants used by the library
├── run_tests.py                # Convenience test runner
└── pytest.py                   # pytest shim for direct invocation
```

---

## Installation

The library has no mandatory external dependencies beyond the scientific Python stack:

```bash
pip install numpy scipy matplotlib pytest
```

Then add the project root to your Python path:

```bash
export PYTHONPATH=/path/to/abra_gw_sim:$PYTHONPATH
```

Or install in editable mode if you add a `pyproject.toml`:

```bash
pip install -e .
```

---

## Modules

### `gw_signal`

**File:** `abra_sim/gw_signal.py` | **Thesis:** Section 6.4.1, Eqs. 6.1–6.10

Generates gravitational-wave strain spectra and time series for compact binary inspirals using the **TaylorF2 / Newtonian Stationary Phase Approximation (SPA)** waveform model.

| Symbol | Formula | Thesis ref |
|--------|---------|-----------|
| h̃(f) | ∝ f^{−7/6} exp(iΨ(f)) | Eq. 6.1 |
| f_ISCO | c³ / (6^{3/2} π G M_total) | Eq. 6.3 |
| h×/h+ | 2i cos(ι) / (1 + cos²(ι)) | Eq. 6.2 |

**Key dataclasses:**

- `GWParams` — source parameters: component masses, sky position, distance, inclination
- `GWPolarizations` — container for h+(f), h×(f), h+(t), h×(t) arrays

**Key functions:**

```python
generate_binary_chirp(params: GWParams, freqs: np.ndarray) -> GWPolarizations
chirp_to_time_domain(pol: GWPolarizations) -> GWPolarizations
```

---

### `detector_geometry`

**File:** `abra_sim/detector_geometry.py` | **Thesis:** Section 6.1, Eqs. 6.5–6.9

Implements the ABRA toroidal magnet geometry and the analytic formulae for GW-induced magnetic flux on the two pickup coil geometries.

| Coil type | Flux scaling | Thesis ref |
|-----------|-------------|-----------|
| Circular pickup | Φ ∝ ω³ h× | Eq. 6.8 |
| Figure-8 pickup | Φ ∝ ω² (h+ + h×) | Eq. 6.9 |
| DC toroidal field | B₀(ρ) = B_max (R_in/ρ) ê_φ | Eq. 6.5 |

**Key dataclasses:**

- `ToroidGeometry` — R_in, R_out, height, B_max (ABRA Run 6 defaults)
- `DetectorGeometry` — full detector config wrapping `ToroidGeometry`

**Key functions:**

```python
B0_toroidal(rho: float, geom: ToroidGeometry) -> float
gw_flux_circular_pickup(h_cross, freqs, geom) -> np.ndarray
gw_flux_figure8_pickup(h_plus, h_cross, freqs, geom) -> np.ndarray
gw_flux_spectrum(pol: GWPolarizations, geom: DetectorGeometry) -> dict
```

---

### `axion_signal`

**File:** `abra_sim/axion_signal.py` | **Thesis:** Section 5.1, Eqs. 5.1–5.5

Models the coherent axion dark matter field and its coupling to the ABRA pickup, along with the Standard Halo Model (SHM) Maxwell-Boltzmann velocity distribution that shapes the axion signal lineshape.

| Quantity | Description | Thesis ref |
|----------|-------------|-----------|
| a_i(ν, t) | Individual axion field realisation | Eq. 5.1 |
| Φ_pickup(t) | Axion-induced flux on pickup | Eq. 5.2 |
| |Φ_pickup|² | Signal power | Eq. 5.3 |
| P(v) | SHM Maxwell-Boltzmann distribution | Eq. 5.5 |

**Key dataclasses:**

- `AxionParams` — mass m_a, coupling g_aγγ, DM density ρ_DM, velocity dispersion

**Key functions:**

```python
generate_axion_field(params: AxionParams, times: np.ndarray) -> np.ndarray
axion_flux_on_pickup(params: AxionParams, geom: DetectorGeometry, times) -> np.ndarray
axion_signal_power(params: AxionParams, geom: DetectorGeometry) -> float
axion_velocity_distribution(v: np.ndarray, v0: float) -> np.ndarray
```

---

### `squid`

**File:** `abra_sim/squid.py` | **Thesis:** Section 4.2.2, Eqs. 4.2–4.4, 5.4, 6.7, 6.12–6.14

Models the DC Magnicon SQUID response: flux-to-voltage transfer function and the two-component (white + 1/f) noise spectral density.

| Quantity | Formula | Thesis ref |
|----------|---------|-----------|
| S_Φ(f) | S_white × (1 + f_knee/f) | Eq. 6.12 |
| Φ_SQUID | (α_S/2) √(L/L_p) × Φ_pickup | Eq. 5.4 |
| β_C | Stewart-McCumber parameter | Eq. 4.3 |

**Key dataclasses:**

- `SQUIDParams` — L_in, L_SQUID, α_S, S_white, f_knee, T_noise

**Key functions:**

```python
squid_flux_noise_psd(freqs: np.ndarray, params: SQUIDParams) -> np.ndarray
squid_coupling_factor(params: SQUIDParams) -> float
squid_coupled_flux(phi_pickup: np.ndarray, params: SQUIDParams) -> np.ndarray
squid_transfer_function(freqs: np.ndarray, params: SQUIDParams) -> np.ndarray
```

---

### `noise`

**File:** `abra_sim/noise.py` | **Thesis:** Sections 4.2.2, 5.3, 6.4.2, Eqs. 6.15–6.19

Computes the **Noise-Equivalent Strain (NES)** — the minimum detectable GW strain as a function of frequency — from the SQUID noise floor and the flux-per-unit-strain coupling coefficient.

| Quantity | Formula | Thesis ref |
|----------|---------|-----------|
| S_h(f) | S_Φ(f) / \|Φ/h\|²(f) | Eq. 6.15 |
| NES | √S_h(f) [strain/√Hz] | Eq. 6.19 |
| \|Φ/h\|² | ∝ ω⁴ for figure-8 | Eq. 6.9 |

**Key dataclasses:**

- `NoiseConfig` — SQUID params, temperature, vibrational noise, digitizer floor

**Key functions:**

```python
total_noise_psd_flux(freqs, config: NoiseConfig) -> np.ndarray
noise_equivalent_strain(freqs, S_n_flux, Phi_flux_per_strain) -> np.ndarray
noise_time_series(duration, sample_rate, config: NoiseConfig) -> np.ndarray
```

---

### `readout`

**File:** `abra_sim/readout.py` | **Thesis:** Sections 4.2.3, 4.3, Eqs. 4.5, 6.11

Models the complete electronics readout chain from SQUID voltage output through bandpass filter to ADC digitizer, yielding the frequency-domain transfer function T(f) used to convert flux to V_ADC.

```
Φ_pickup → [SQUID coupling] → V_SQUID → [FLL gain] → [bandpass filter] → V_ADC
                                                                 ↑
                                                           Eq. 6.11
```

**Key dataclasses:**

- `ReadoutConfig` — FLL bandwidth, bandpass [f_low, f_high], filter order, ADC gain
- `DigitizerParams` — sample rate, bit depth, full-scale voltage, input impedance

**Key functions:**

```python
fll_transfer_function(freqs, config: ReadoutConfig) -> np.ndarray
apply_bandpass_filter(freqs, config: ReadoutConfig) -> np.ndarray
signal_chain_transfer_function(freqs, config: ReadoutConfig) -> np.ndarray
```

---

### `daq`

**File:** `abra_sim/daq.py` | **Thesis:** Section 4.4, pp. 62–64

Simulates the ABRA data acquisition system: ADC digitisation, PSD construction by Welch averaging, and SNR estimation in the time domain.

| Parameter | Run 6 value | Thesis ref |
|-----------|-------------|-----------|
| Sample rate | 10 MS/s | p.60 |
| Segment duration | 10 s (F_10M stream) | p.64 |
| Averages | 80 (→ 800 s total) | p.64 |

**Key dataclasses:**

- `DAQConfig` — sample_rate, segment_duration, n_avg, window function

**Key functions:**

```python
simulate_adc(signal: np.ndarray, config: DAQConfig) -> np.ndarray
frequency_to_time_domain(spectrum, freqs, config: DAQConfig) -> tuple
compute_snr_time_domain(signal, noise_std) -> float
```

---

### `pipeline`

**File:** `abra_sim/pipeline.py` | **Thesis:** Section 6.4, pp. 97–107

Orchestrates the full end-to-end simulation by chaining all modules together. Accepts a single config object and returns the complete output dictionary: GW spectrum, pickup flux, transfer function, V_ADC(f), noise PSD, NES curve, and broadband SNR.

**Key dataclasses:**

- `ABRASimConfig` — wraps `GWParams`, `DetectorGeometry`, `SQUIDParams`, `ReadoutConfig`, `NoiseConfig`, `DAQConfig`

**Key functions:**

```python
run_gw_simulation(config: ABRASimConfig) -> dict
compute_snr_broadband(config: ABRASimConfig) -> float
```

The returned dictionary contains keys: `freqs`, `h_plus`, `h_cross`, `Phi_gw`, `V_adc`, `S_noise`, `NES`, `snr`.

---

## Configuration Files

Two detector configurations from the thesis are provided as JSON:

| File | Description | Thesis ref |
|------|-------------|-----------|
| `config/run6_config.json` | ABRA Run 6 — R_in=30 mm, B_max=1 T, 10 MS/s ADC | Table 4.1, p.53 |
| `config/run3_config.json` | ABRA Run 3 — earlier geometry, lower field | Thesis p.50 |

Load a config:

```python
import json
with open("config/run6_config.json") as f:
    cfg = json.load(f)
```

---

## Physical Constants

All SI constants used by the library are stored in `constants.json` and loaded at import time by each module (no hard-coded magic numbers in physics code).

| Key | Symbol | Value |
|-----|--------|-------|
| `c` | Speed of light | 2.998 × 10⁸ m/s |
| `G_newton` | Gravitational constant | 6.674 × 10⁻¹¹ m³ kg⁻¹ s⁻² |
| `hbar` | Reduced Planck constant | 1.055 × 10⁻³⁴ J·s |
| `k_B` | Boltzmann constant | 1.381 × 10⁻²³ J/K |
| `Phi_0` | Magnetic flux quantum | 2.068 × 10⁻¹⁵ Wb |
| `M_sun` | Solar mass | 1.989 × 10³⁰ kg |
| `mu_0` | Vacuum permeability | 4π × 10⁻⁷ T·m/A |
| `Mpc` | Megaparsec | 3.086 × 10²² m |

---

## Benchmark Suite

Eight self-contained benchmark scripts verify every stage of the physics against analytic predictions. Each benchmark is a subclass of `BenchmarkBase`, produces a matplotlib figure with embedded pass/fail annotations, and communicates results through a shared context dictionary.

```
benchmarks/
├── base.py               ← abstract base class + annotation helpers
├── b1_gw_strain.py       ← TaylorF2 slope, f_ISCO, |h×/h+|
├── b2_toroidal_field.py  ← 1/ρ field profile, zero outside winding
├── b3_pickup_flux.py     ← ω³ vs ω² slope, slope difference = 1.000
├── b4_squid_noise.py     ← white floor, S_Φ(f_knee)/floor = 2
├── b5_nes.py             ← NES finite and decreasing with f
├── b6_axion_signal.py    ← axion field oscillation, SHM lineshape
├── b7_full_pipeline.py   ← end-to-end V_ADC, T(f), noise+NES
└── b8_frequency_scaling.py ← pure ω³ and ω² residuals
```

### Running benchmarks

```bash
# Run all 8 benchmarks (figures saved to benchmarks/figures/)
python benchmarks/run_benchmarks.py

# Run a subset by name
python benchmarks/run_benchmarks.py B1 B3 B5

# List available benchmarks and their dependencies
python benchmarks/run_benchmarks.py --list

# Save figures to a custom directory
python benchmarks/run_benchmarks.py --outdir /tmp/figs
```

### Adding a new benchmark

1. Create `benchmarks/b9_my_check.py`
2. Subclass `BenchmarkBase`:

```python
from benchmarks.base import BenchmarkBase, CheckResult

class B9MyCheck(BenchmarkBase):
    name        = "B9"
    title       = "My new check"
    description = "One-line description."
    requires    = ["gw"]        # keys needed from context dict
    provides    = ["my_result"] # keys this benchmark adds to context

    def run_benchmark(self, ctx: dict) -> dict:
        gw = ctx["gw"]
        # ... physics ...
        self._register_check(CheckResult("slope", -7/6, measured_slope, abs(err) < 0.01))
        self._pass_fail_table(self._ax, self.checks)
        return {"my_result": value}
```

3. The runner auto-discovers it via `importlib` — no registration needed.

### Benchmark documentation

Each benchmark has a detailed markdown doc in `benchmarks/docs/`:

- What the plot shows and how to verify it by eye
- Numeric pass/fail criteria and expected values
- Physical background and relevant thesis equations
- Common failure modes and how to diagnose them

See `benchmarks/docs/README.md` for an overview and dependency graph.

---

## Tests

95 unit and integration tests covering all modules:

```bash
# Run all tests
python run_tests.py

# Or directly with pytest
pytest tests/ -v

# Run a specific test file
pytest tests/test_gw_signal.py -v
```

| Test file | Coverage |
|-----------|---------|
| `test_gw_signal.py` | TaylorF2 slope, f_ISCO, polarisation ratio, time series |
| `test_detector_geometry.py` | B₀ profile, ω³/ω² scaling, zero outside winding |
| `test_axion_signal.py` | Field generation, linear coupling, SHM normalization |
| `test_pipeline.py` | Full pipeline integration, NES shape, SNR positivity |

---

## Quick Start

```python
import numpy as np
from abra_sim.pipeline import ABRASimConfig, run_gw_simulation
from abra_sim.gw_signal import GWParams
from abra_sim.detector_geometry import DetectorGeometry, ToroidGeometry
from abra_sim.squid import SQUIDParams
from abra_sim.noise import NoiseConfig
from abra_sim.readout import ReadoutConfig
from abra_sim.daq import DAQConfig

# Build a config for an equal-mass 1.4 M☉ binary at 1 Mpc
config = ABRASimConfig(
    gw=GWParams(m1_solar=1.4, m2_solar=1.4, distance_Mpc=1.0),
    detector=DetectorGeometry(torus=ToroidGeometry()),
    squid=SQUIDParams(),
    readout=ReadoutConfig(),
    noise=NoiseConfig(),
    daq=DAQConfig(),
)

result = run_gw_simulation(config)

print(f"Broadband SNR: {result['snr']:.2f}")
print(f"Peak NES at 1 kHz: {result['NES'][result['freqs'] > 1e3][0]:.2e} strain/√Hz")
```

To reproduce all benchmark plots:

```bash
python benchmarks/run_benchmarks.py
ls benchmarks/figures/
```

---

## References

- **Pappas Kaliroe, PhD Thesis (2024)** — primary source for all formulas (Chapters 5 & 6)
- Maggiore, *Gravitational Waves: Theory and Experiments* (2007) — TaylorF2 SPA waveform
- Cutler & Flanagan (1994), Phys. Rev. D 49, 2658 — binary inspiral amplitude conventions
- ABRACADABRA collaboration papers — detector parameters (Run 3, Run 6)
