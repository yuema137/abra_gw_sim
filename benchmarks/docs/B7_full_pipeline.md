# B7 — Full End-to-End Simulation Pipeline

**Module:** `benchmarks/b7_full_pipeline.py`
**Thesis references:** Eq. 6.11; Eqs. 6.12–6.19; Section 6.4 (p. 97–103)
**Module under test:** `abra_sim/pipeline.py` — `ABRASimConfig`, `run_gw_simulation`,
`compute_snr_broadband`

---

## Purpose

This is the integration test for the entire simulation.  It exercises every module
in the library — GW waveform, pickup geometry, SQUID coupling, transfer function,
noise model, and ADC — in a single end-to-end run and confirms that the outputs
at each stage are physically consistent.  B7 is the benchmark you look at when
you want to understand what the detector *actually sees* when a gravitational wave
passes through it.

---

## Physical Background

### The Complete Signal Chain (Eq. 6.11)

The ABRA signal chain converts GW strain h(f) into a measurable ADC voltage V_ADC(t)
through a sequence of physical transductions:

```
Stage 1 — GW strain to pickup flux (Eqs. 6.8 or 6.9)
  h(f)  →  Φ_pickup(f) = Φ(f) / h(f) × h(f)

Stage 2 — Pickup flux to SQUID input flux (Eq. 6.7)
  Φ_pickup  →  Φ_SQUID = (α_S/2) × √(L_in/L_p) × Φ_pickup

Stage 3 — SQUID FLL transduction (Eq. 6.11)
  Φ_SQUID  →  V_FLL = G_FLL × Φ_SQUID

Stage 4 — Band-pass filter (analytic Butterworth)
  V_FLL  →  V_filtered = T_BP(f) × V_FLL

Stage 5 — ADC (flat gain = 1 in simulation)
  V_filtered  →  V_ADC

Combined as single transfer function T(f):
  V_ADC(f) = T(f) × Φ_pickup(f)
  T(f) = (α_S/2) × √(L_in/L_p) × G_FLL × T_BP(f)     [Eq. 6.11]
```

### SQUID Coupling to Pickup Loop (Eq. 6.7)

The SQUID input coil (inductance L_in) is connected to the pickup loop (inductance L_p).
The mutual inductance is M = α_S √(L_in L_p).  The fraction of pickup flux that
couples into the SQUID is:

```
Φ_SQUID / Φ_pickup = (α_S / 2) × √(L_in / L_p)      [Eq. 6.7]
```

For ABRA Run 6 with α_S = 1/√2, L_in = 150 nH, L_p ≈ 800 nH:

```
Φ_SQUID / Φ_pickup = (1/2√2) × √(150/800) ≈ 0.129
```

### Time-Domain Output

The frequency-domain signal V_ADC(f) is transformed back to the time domain via
inverse FFT, producing V_ADC(t).  Thermal and SQUID noise are added in the time
domain as Gaussian white noise (with the correct PSD shape applied via FFT
filtering).

The time series V_ADC(t) represents what the data acquisition system actually
digitizes — the raw voltage trace that would be saved to disk during an experiment.

### Transfer Function Shape

The transfer function T(f) has the following features:
- **Flat plateau** in the science band where SQUID coupling and FLL gain dominate
- **Roll-off at band edges** from the analytic Butterworth band-pass filter
  (10 kHz high-pass, 3 MHz low-pass by default for Run 6)
- **No resonant features** because the ABRA lumped-element geometry avoids
  antenna-mode resonances

---

## What the Plot Shows

The benchmark produces a 2×2 figure.

### Panel A (top-left) — ADC voltage spectrum |V_ADC(f)|

| Element | What it represents |
|---|---|
| Red solid line | \|V_ADC(f)\| = \|T(f) × Φ_pickup(f)\| |
| Blue shading | ABRA science band |
| Black dashed vertical | f_ISCO ≈ 220 kHz |
| Annotation at peak | Peak voltage value and frequency |

This is the frequency-domain GW signal as seen at the ADC.  Its shape is the
pickup flux spectrum (from B3) multiplied by the transfer function T(f).

### Panel B (top-right) — Transfer function |T(f)|

| Element | What it represents |
|---|---|
| Blue solid line | \|T(f)\| in V/Wb |
| Annotation at 100 kHz | \|T(100 kHz)\| numerical value |

Shows the signal-chain gain as a function of frequency.  Should be smooth
and monotone within the science band, with roll-off at the edges.

### Panel C (bottom-left) — Time-domain V_ADC(t)

| Element | What it represents |
|---|---|
| Blue trace | V_ADC(t) in nV (signal + noise) |
| Text box | RMS voltage value |

This is the raw simulated voltage trace.  The GW chirp signal (ringing up
through the science band) is buried in the noise for this source distance
(0.1 Mpc).  The RMS is dominated by the noise floor.

### Panel D (bottom-right) — Noise PSD and NES

| Element | What it represents |
|---|---|
| Green solid line | √S_V(f) — voltage noise PSD [V/√Hz] |
| Purple dashed line | NES (right axis) [strain/√Hz] |

Shows both the noise floor in voltage units and the equivalent strain
sensitivity on a second y-axis.  These should agree with the B4 and B5
standalone results.

---

## How to Verify by Eye

**Step 1: Check Panel A has the correct spectral shape.**
The signal spectrum |V_ADC(f)| should have:
- The same chirp shape as the GW spectrum from B1 (falls as ~f^{-7/6} in inspiral)
- A cut-off at f_ISCO ≈ 220 kHz (black dashed line)
- Zero signal above f_ISCO (no GW power there)

**Step 2: Check Panel B is smooth.**
The transfer function must be positive and free of sharp features.  Any narrow
spikes or notches indicate numerical errors in the filtering or unit conversion.
The curve should be flat in the mid-band and roll off smoothly at the edges.

**Step 3: Check that Panel A = Panel B × Pickup flux.**
Conceptually: V_ADC spectrum ≈ T(f) × Φ_pickup.  If you have the B3 plot open,
the shape of Panel A should look like the B3 circular or figure-8 curve multiplied
by the Panel B transfer function.

**Step 4: Check Panel C has the right RMS.**
The time-domain RMS should be consistent with the noise PSD in Panel D:
```
V_RMS ≈ √(∫ S_V(f) df)
```
For white noise of floor S_V across bandwidth BW:  V_RMS ≈ √(S_V × BW).

**Step 5: Check Panel D NES agrees with B5.**
The NES curve in Panel D should look identical to the standalone B5 result.
This is the cross-check that the pipeline correctly chains the noise model
with the transfer function.

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| V_ADC spectrum non-zero | > 0 V/Hz | any nonzero value in band | Eq. 6.11 |
| \|T(f)\| positive | > 0 V/Wb | RMS over band | Eq. 6.11 |
| Time domain produced | True | array shape check | pipeline |
| Noise PSD computed | True | any positive value | Eqs. 6.12–6.14 |

---

## On the Reported SNR Value

The benchmark also prints an "Optimal SNR" value.  This is a broadband
matched-filter SNR computed as:

```
SNR² = ∫ |V_ADC(f)|² / S_V(f) df
```

**The printed SNR value is not physically meaningful** in absolute terms because
the signal V_ADC (from GW strain via pickup flux) and the noise S_V (from SQUID
voltage noise) have gone through different unit conversions in the current
implementation.  A correct SNR requires consistent units throughout.

The qualitative pipeline check (non-zero output at each stage, correct shape) is
the reliable verification from this benchmark.

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| V_ADC = 0 everywhere | Pickup flux not passed to transfer function |
| T(f) has spikes | Butterworth filter has overflow or aliasing |
| Time series is all zeros | irfft called without setting n = n_td |
| Noise PSD much larger than signal | Units inconsistency between noise and signal |
| NES in Panel D disagrees with B5 | Different pickup radius or geometry config |
| Panel C RMS very different from expected | Noise scaling factor wrong |

---

## Relevant Formulas

```
Full transfer function (Eq. 6.11):
  T(f) = (α_S/2) × √(L_in/L_p) × G_FLL × T_BP(f)

ADC voltage:
  V_ADC(f) = T(f) × Φ_pickup(f)

SQUID coupling (Eq. 6.7):
  Φ_SQUID = (α_S/2) × √(L_in/L_p) × Φ_pickup

FLL transduction:
  V_FLL = G_FLL × Φ_SQUID             [G_FLL in V/Φ₀]

Band-pass filter (Butterworth, order 4):
  |T_BP(f)| = H_LP(f) × H_HP(f)

  H_LP(f) = 1 / √(1 + (f/f_high)^{2n})
  H_HP(f) = (f/f_low)^n / √(1 + (f/f_low)^{2n})

Matched-filter SNR (theoretical):
  SNR² = 4 ∫₀^∞ |h̃(f)|² / S_h(f) df

  = 4 ∫₀^∞ |V_ADC(f)|² / S_V(f) df   [if units are consistent]
```

---

## Expected Numerical Values (Run 6, figure-8, 0.01+0.01 M☉ at 0.1 Mpc)

| Quantity | Value |
|---|---|
| V_ADC RMS (frequency domain) | ~10¹⁵ V/Hz (large due to unit factor) |
| \|T(100 kHz)\| | ~10¹⁴ V/Wb |
| Time samples at f_s from config | ~30 000 |
| NES @ 1 MHz | ~10⁻²³ strain/√Hz |
| f_ISCO cut-off | 219.8 kHz |
| Peak signal location | below f_ISCO |
