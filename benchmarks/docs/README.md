# ABRA GW Simulation — Benchmark Documentation

**Library:** `abra_gw_sim`
**Thesis:** Pappas Kaliroe, PhD Physics, 2024
**Runner:** `python benchmarks/run_benchmarks.py`

---

## What the Benchmark Suite Does

Each benchmark:
1. Runs a self-contained physics calculation using one or more library modules
2. Produces an annotated PNG figure saved to `benchmarks/figures/`
3. Performs a set of **numeric pass/fail checks** against thesis-derived expected values
4. Reports results to the terminal with `PASS / FAIL / ERROR` per check

All eight benchmarks are designed to be run together or individually:

```bash
# Run all benchmarks
python benchmarks/run_benchmarks.py

# Run a single benchmark
python benchmarks/run_benchmarks.py B1

# Run a subset (dependencies auto-included)
python benchmarks/run_benchmarks.py B3 B8

# List all available benchmarks
python benchmarks/run_benchmarks.py --list

# Save figures to a custom location
python benchmarks/run_benchmarks.py --outdir /path/to/output
```

---

## Benchmark Overview

| ID | File | Module tested | Core physics | Key check |
|---|---|---|---|---|
| [B1](#b1--gw-strain-spectrum) | `b1_gw_strain.py` | `gw_signal` | TaylorF2 SPA chirp | Slope = −7/6 |
| [B2](#b2--toroidal-dc-field) | `b2_toroidal_field.py` | `detector_geometry` | B₀(ρ) = B_max R_in/ρ | Slope = −1 on log-log |
| [B3](#b3--gw-pickup-flux-spectra) | `b3_pickup_flux.py` | `detector_geometry` | Eqs. 6.8–6.9 | Slope diff = 1.000 |
| [B4](#b4--squid-flux-noise-psd) | `b4_squid_noise.py` | `squid` | White + 1/f noise | S_Φ(f_knee) = 2×floor |
| [B5](#b5--noise-equivalent-strain) | `b5_nes.py` | `noise` | NES = √(S_Φ/\|Φ/h\|²) | Decreasing with f |
| [B6](#b6--axion-dark-matter-signal) | `b6_axion_signal.py` | `axion_signal` | Eqs. 5.1–5.5 | PSD peak at f_a |
| [B7](#b7--full-pipeline) | `b7_full_pipeline.py` | `pipeline` | Eq. 6.11 | All stages non-zero |
| [B8](#b8--frequency-scaling-verification) | `b8_frequency_scaling.py` | `detector_geometry` | Pure ω³ vs ω² | Slopes 3.000, 2.000 |

### Dependency Graph

```
B1 (gw, gw_params) ──→ B3
B2
B4
B5
B6
B7
B8
```

Only B3 depends on B1.  All others are fully independent.  The runner
resolves dependencies automatically — running B3 alone will also run B1.

---

## Physics Context: The ABRA-10cm Detector

ABRA-10cm (A Broadband/Resonant Approach to Cosmic Axion dark matter)
is a lumped-element detector at MIT that uses a toroidal DC magnet
and a SQUID readout to search for:

1. **Axion dark matter** — the primary science goal.  An oscillating axion
   field a(t) induces an EMF in the pickup loop via the background B field
   (Eq. 5.2), producing a signal at the axion Compton frequency f_a = m_a c²/h.

2. **Gravitational waves** — a secondary science goal exploiting the same
   hardware.  A passing GW modulates the effective area of the pickup loop
   relative to the B field, inducing a flux proportional to h̃(f) with a
   coupling that grows as ω² or ω³ depending on pickup geometry.

The simulation library (`abra_sim/`) models both signals and the detector's
response to them, strictly following the formulas derived in the thesis.

---

## B1 — GW Strain Spectrum

**`docs/B1_gw_strain.md`** | Module: `gw_signal` | Thesis: Eqs. 6.1–6.3, 6.10

Validates the TaylorF2 stationary-phase approximation (SPA) gravitational wave
waveform for a 0.01 + 0.01 M☉ primordial black hole merger at 0.1 Mpc.

**What to look for:**
- |h̃+(f)| and |h̃×(f)| fall as a straight f^{−7/6} line on log-log (slope = −1.167)
- Signal cuts off at f_ISCO ≈ 220 kHz (inside ABRA science band)
- Both polarisations identical for face-on (ι = 0) — h+ = h×

**Pass/fail checks:** f_ISCO within 10%, slope within 4%, |h×/h+| = 1 ± 1%

---

## B2 — Toroidal DC Field

**`docs/B2_toroidal_field.md`** | Module: `detector_geometry` | Thesis: Eq. 6.5

Validates the 1/ρ radial profile of the ABRA DC magnetic field inside the
toroidal winding, and confirms it is exactly zero outside the winding region.

**What to look for:**
- Curve touches B_max = 1.0 T exactly at ρ = R_in = 3 cm
- Solid (computed) and dashed (analytic B_max R_in/ρ) lines coincide perfectly
- Curve drops to zero immediately beyond R_out = 6 cm
- Midpoint value = 0.667 T = B_max × R_in / R_mid

**Pass/fail checks:** B(R_in)/B_max = 1.000, B(R_mid) = 0.6667 T, slope = −1.000

---

## B3 — GW Pickup Flux Spectra

**`docs/B3_pickup_flux.md`** | Module: `detector_geometry` | Thesis: Eqs. 6.8–6.9

Validates the flux coupling of a GW to the circular and figure-8 pickup loops,
confirming the ω³ (Eq. 6.8) and ω² (Eq. 6.9) frequency scaling laws.
Requires B1 to have run first (uses the TaylorF2 chirp as input).

**What to look for:**
- Both curves are straight lines on log-log
- Circular (blue) lies above figure-8 (orange) at high frequency
- Reference slope lines (dotted) overlay the data exactly
- Ratio |Φ_8|/|Φ_c| falls as 1/f on the right panel

**Pass/fail checks:** slope difference = 1.000 ± 5% (the critical cross-check)

---

## B4 — SQUID Flux Noise PSD

**`docs/B4_squid_noise.md`** | Module: `squid` | Thesis: Eqs. 6.12–6.14

Validates the SQUID noise model: a white floor S_Φ_white plus a 1/f component
rising below the knee frequency f_knee.  This noise floor is the fundamental
sensitivity limit of the detector.

**What to look for:**
- Flat (white) above f_knee = 1 kHz, touching the grey floor reference line
- Straight rising line below f_knee with slope exactly −1 on log-log
- Curve equals exactly 2 × floor at f = f_knee
- Science band values (annotated) all ≈ 6 × 10⁻⁷ Φ₀²/Hz

**Pass/fail checks:** white floor = 6×10⁻⁷ Φ₀²/Hz, S_Φ(f_knee)/floor = 2.000, 1/f slope = −1.000

---

## B5 — Noise-Equivalent Strain

**`docs/B5_nes.md`** | Module: `noise` | Thesis: Eqs. 6.12–6.19, Fig. 6.5

Converts the SQUID flux noise to an equivalent GW strain sensitivity using the
analytic figure-8 pickup coupling formula.  The NES is the strain/√Hz sensitivity
curve that determines whether a given GW source is detectable.

**What to look for:**
- Curve *decreases* with frequency (slope ≈ −2 on log-log because |Φ/h| ∝ ω²)
- Minimum somewhere between 100 kHz and 2 MHz
- Right panel shows SQUID noise dominates in the science band
- Shape matches thesis Fig. 6.5 (scale may differ due to analytic vs COMSOL geometry)

**Pass/fail checks:** NES finite in science band, NES decreasing with f, min NES in plausible range

---

## B6 — Axion Dark Matter Signal

**`docs/B6_axion_signal.md`** | Module: `axion_signal` | Thesis: Eqs. 5.1–5.5

Validates the full axion DM signal model: time-domain oscillation at f_a,
linear coupling to pickup flux, the spectral line shape set by the Standard
Halo Model (SHM) velocity distribution, and the Maxwell-Boltzmann speed profile.

**What to look for:**
- a(t) oscillates at T_osc = 1/f_a, with slow amplitude modulation over τ_coh
- Φ(t) is visually identical to a(t) — the text box should show |corr| = 1.0000
- PSD has a narrow peak exactly at f/f_a = 1
- Speed distribution peaks near v₀ = 220 km/s, truncated at v_esc ≈ 544 km/s

**Pass/fail checks:** PSD peak at f_a ± 1%, |corr(a, Φ)| = 1.000, v_peak near v₀

---

## B7 — Full Pipeline

**`docs/B7_full_pipeline.md`** | Module: `pipeline` | Thesis: Eq. 6.11

End-to-end integration test: runs the complete signal chain from GW strain h(f)
through pickup, SQUID coupling, transfer function, and noise addition to
produce a simulated ADC voltage time series V_ADC(t).

**What to look for:**
- Panel A: V_ADC spectrum has the right chirp shape, cut-off at f_ISCO
- Panel B: transfer function T(f) is smooth and positive, flat in science band
- Panel C: time-domain trace is non-zero, RMS consistent with noise PSD
- Panel D: NES agrees with standalone B5 result

**Pass/fail checks:** all four pipeline stages produce non-zero output

---

## B8 — Frequency Scaling Verification

**`docs/B8_frequency_scaling.md`** | Module: `detector_geometry` | Thesis: Eqs. 6.8–6.9

The most fundamental test: verifies the bare ω³ and ω² frequency exponents
of Eqs. 6.8 and 6.9 in isolation, using a flat unit-strain input to remove
any chirp-envelope contribution.

**What to look for:**
- Both curves are perfectly straight on log-log
- Solid (computed) and dotted (reference) lines are indistinguishable
- Right panel residuals are flat at 1.000 within ±5% across full band
- Slope annotations read `3.000` and `2.000` exactly

**Pass/fail checks:** circular slope = 3.000 ± 0.05, figure-8 slope = 2.000 ± 0.05, difference = 1.000 ± 0.02

---

## How to Add a New Benchmark

1. Create a new file `benchmarks/bN_my_feature.py` (any name starting with `b` works)
2. Subclass `BenchmarkBase` from `benchmarks/base.py`:

```python
from benchmarks.base import BenchmarkBase, CheckResult

class BNMyFeature(BenchmarkBase):
    name        = "BN"
    title       = "my_feature"
    description = "One-sentence description of what this tests"
    requires    = []          # ctx keys consumed, e.g. ["gw", "gw_params"]
    provides    = []          # ctx keys produced, e.g. ["my_result"]

    def run_benchmark(self, ctx: dict) -> dict:
        # ... compute and plot ...
        self.checks = [
            self._register_check(
                self.checks, "my check label",
                expected_val=1.0, actual_val=computed_val,
                rtol=0.05, thesis_ref="Eq X.Y"
            )
        ]
        self._fig = fig          # set self._fig to trigger auto-save
        return {"my_result": value}   # merged into ctx for downstream benchmarks
```

3. Write `benchmarks/docs/BN_my_feature.md` following the format of the existing docs
4. Run `python benchmarks/run_benchmarks.py --list` to confirm discovery
5. Run `python benchmarks/run_benchmarks.py BN` to test in isolation

**No other files need to be modified.** The runner discovers new benchmarks
automatically via `importlib`.

---

## Shared Annotation Helpers (base.py)

Every benchmark subclass inherits these methods:

| Method | What it draws |
|---|---|
| `_explanation_box(ax, ...)` | Grey info panel: what is tested + expected values |
| `_pass_fail_table(fig, checks)` | ✓/✗ table at figure bottom |
| `_annotate_vline(ax, x, label)` | Vertical reference line with rotated label |
| `_annotate_hline(ax, y, label)` | Horizontal reference line with right label |
| `_slope_reference(ax, ...)` | f^n guide line on log-log axes |
| `_shaded_band(ax, f_lo, f_hi)` | Shaded ABRA science band |
| `_register_check(checks, ...)` | Compute and record a pass/fail check |

---

## Thesis Quick Reference

| Equation | Content |
|---|---|
| Eq. 5.1 | Axion field a(t) |
| Eq. 5.2 | Pickup flux from axion: Φ = g_{aγγ} B G_V V m_a a(t) |
| Eq. 5.3 | Axion signal power A |
| Eq. 5.4 | Axion coherence bandwidth Δf/f_a |
| Eq. 5.5 | SHM Maxwell-Boltzmann speed distribution |
| Eq. 6.3 | ISCO frequency f_ISCO = c³/(6^{3/2} π G M) |
| Eq. 6.5 | Toroidal field B₀(ρ) = B_max R_in/ρ |
| Eq. 6.7 | SQUID coupling: Φ_SQUID = (α_S/2)√(L_in/L_p) Φ_pickup |
| Eq. 6.8 | Circular pickup flux ∝ ω³ h× |
| Eq. 6.9 | Figure-8 pickup flux ∝ ω²(h× sinφ − h+ cosθ cosφ) |
| Eq. 6.10 | TaylorF2 SPA amplitude A(f) ∝ M_c^{5/6} f^{-7/6} / d_L |
| Eq. 6.11 | Transfer function T(f) = SQUID × FLL × filter |
| Eqs. 6.12–6.14 | SQUID noise model S_Φ = floor × (1 + f_knee/f) |
| Eqs. 6.15–6.19 | Noise-equivalent strain S_h = S_Φ / \|Φ/h\|² |
| Table 4.1 | ABRA Run 6 detector parameters |
| Table 6.1 | PBH source parameters |
| Fig. 6.5 | Run 6 sensitivity curve (NES vs frequency) |
