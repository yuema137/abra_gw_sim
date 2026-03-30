# B4 — SQUID Flux Noise Power Spectral Density

**Module:** `benchmarks/b4_squid_noise.py`
**Thesis references:** Eqs. 6.12–6.14; Table 4.1 (p. 53); Section 5.3 (p. 59)
**Module under test:** `abra_sim/squid.py` — `SQUIDParams`, `squid_flux_noise_psd`

---

## Purpose

This benchmark validates the SQUID flux noise model that forms the dominant
sensitivity limit of ABRA-10cm.  A SQUID (Superconducting QUantum Interference
Device) is an exquisitely sensitive magnetic flux detector, but it has an intrinsic
noise floor that sets the minimum detectable signal.  Getting this model right
is essential: every sensitivity estimate in the thesis derives from this noise PSD.

---

## Physical Background

### Why SQUID Noise Limits ABRA

ABRA reads out the tiny oscillating flux Φ_signal induced in the pickup loop by a
passing GW or axion field.  That flux is coupled through an input coil into the
SQUID body, which transduces it to a voltage via a flux-locked loop (FLL).  The
SQUID has two intrinsic noise contributions:

1. **White (Johnson/shot) noise** — a frequency-independent floor arising from thermal
   fluctuations in the Josephson junction shunt resistance.
2. **1/f (flicker) noise** — excess low-frequency noise from fluctuating critical
   currents or trapped vortices, dominant below f_knee.

### Noise Model (Eqs. 6.12–6.14)

The total SQUID flux noise PSD is modelled as:

```
S_Φ(f) = S_Φ_white × (1 + f_knee / f)            [Eq. 6.12]
```

where:
- **S_Φ_white** is the white noise floor [Φ₀²/Hz] at temperatures well above the
  quantum limit (Section 5.3, p. 59)
- **f_knee** is the 1/f knee frequency — the frequency at which flicker noise equals
  the white floor, so S_Φ(f_knee) = 2 × S_Φ_white

### Asymptotic Behaviour

| Regime | Condition | Form | Log-log slope |
|---|---|---|---|
| White noise | f >> f_knee | S_Φ ≈ S_Φ_white | 0 (flat) |
| 1/f noise | f << f_knee | S_Φ ≈ S_Φ_white × f_knee / f | −1 |
| Transition | f ≈ f_knee | S_Φ = 2 × S_Φ_white | — |

**Important subtlety:** The slope only reaches −1 asymptotically far below f_knee
(i.e., when f_knee/f >> 1 so the "+1" term is negligible).  At frequencies within
one decade below f_knee the effective slope is shallower than −1.  This benchmark
fits the slope at f < f_knee/20 to avoid this transition region.

### Physical Meaning of Φ₀²/Hz Units

Noise is quoted in units of flux quanta squared per hertz.
One flux quantum is Φ₀ = h/(2e) = 2.068 × 10⁻¹⁵ Wb.
A white floor of 6 × 10⁻⁷ Φ₀²/Hz means:

```
√S_Φ = √(6×10⁻⁷) Φ₀/√Hz ≈ 7.7 × 10⁻⁴ Φ₀/√Hz ≈ 1.6 × 10⁻¹⁸ Wb/√Hz
```

This is the RMS flux noise in a 1 Hz bandwidth — roughly 1.6 × 10⁻¹⁸ Wb, which is
about 8 × 10⁻⁴ of one flux quantum per root-hertz.

### ABRA Run 6 SQUID Parameters (Table 4.1, p. 53)

| Parameter | Symbol | Value |
|---|---|---|
| Input inductance | L_in | 150 nH |
| Mutual inductance | M_in | 2.5 nH |
| Coupling parameter | α_S | 1/√2 |
| FLL gain | G_FLL | 4.3 V/Φ₀ |
| Operating temperature | T | 0.45 K |
| White noise floor | S_Φ_white | 6 × 10⁻⁷ Φ₀²/Hz |
| Shunt resistance | R_shunt | 10 Ω |
| 1/f knee (model) | f_knee | 1 kHz |

---

## What the Plot Shows

### Left Panel — Full noise PSD (1 Hz – 5 MHz)

| Element | What it represents |
|---|---|
| Green solid line | Total S_Φ(f) = white + 1/f |
| Grey dashed horizontal | White noise floor S_Φ_white = 6×10⁻⁷ Φ₀²/Hz |
| Red dotted vertical | f_knee = 1 kHz |
| Blue shading | ABRA science band (10 kHz – 3 MHz) |
| Annotation at f_knee | S_Φ(f_knee) = 2 × floor (by definition) |

The left panel spans the full range from 1 Hz to 5 MHz so the 1/f regime
below f_knee and the white-noise regime above it are both fully visible.

### Right Panel — Science band zoom with annotated values

| Element | What it represents |
|---|---|
| Green solid line | S_Φ(f) in the ABRA science band only |
| Grey dashed | White floor |
| Red dotted | 2 × white floor (expected value at f_knee) |
| Vertical red dotted | f_knee |
| Annotations | S_Φ values at 10 kHz, 100 kHz, 1 MHz |

The right panel zooms into the science band on a semilog scale to show
the exact values at physically relevant frequencies.

---

## How to Verify by Eye

**Step 1: Check the flat white-noise regime.**
On the left panel, above the red f_knee line (right side), the curve must
be perfectly horizontal — flat on log scale.  It should converge to and
touch the grey dashed floor line.

**Step 2: Check the 1/f rise below f_knee.**
To the left of the red f_knee line, the curve should rise as a straight
line with slope −1 on the log-log plot.  Shallower slopes indicate the fit
is too close to the transition region.

**Step 3: Check the factor-of-2 crossing at f_knee.**
The curve should cross the red dotted `2 × floor` line exactly at f_knee = 1 kHz.
This is the definition of f_knee in the model S_Φ(f) = floor × (1 + f_knee/f).

**Step 4: Check values in the science band.**
In the science band (10 kHz – 3 MHz), f >> f_knee (1 kHz), so the PSD
should be flat and equal to the white floor of 6 × 10⁻⁷ Φ₀²/Hz.
The annotated values at 10 kHz, 100 kHz, and 1 MHz should all read
approximately 6 × 10⁻⁷ Φ₀²/Hz.

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| White floor (f >> f_knee) | 6.000 × 10⁻⁷ Φ₀²/Hz | median at f > 1 MHz | Eq. 6.13, Table 4.1 |
| S_Φ(f_knee) / white | 2.000 ± 5% | evaluation at f = f_knee | model definition |
| Log-log slope (f < f_knee/20) | −1.000 ± 5% | polyfit | Eq. 6.14 |

> **Why f < f_knee/20 for the slope check?**
> The model S = floor × (1 + f_knee/f) has a log-log slope of
> −f_knee/(f + f_knee), which only reaches −1 when f << f_knee.
> At f = f_knee/2 the slope is only −0.67.  Using f < f_knee/20
> ensures the fit is in the true asymptotic regime (slope ≈ −0.95).

---

## Connection to Noise-Equivalent Strain (→ B5)

The SQUID noise PSD feeds directly into the NES calculation:

```
S_h(f) = S_Φ(f) / |Φ_pickup(f) / h(f)|²
```

A higher noise floor S_Φ means a worse (larger) NES.  The white noise floor
in the science band (6 × 10⁻⁷ Φ₀²/Hz) is what ultimately limits ABRA's
gravitational-wave sensitivity, since f_knee = 1 kHz is well below the
science band.

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Curve flat everywhere | 1/f term missing: `S = floor` instead of `floor*(1 + f_knee/f)` |
| PSD < white floor | Floor value used in denominator instead of numerator |
| S_Φ(f_knee) ≠ 2 × floor | Wrong definition of f_knee (e.g., using 2πf_knee) |
| Slope ≠ −1 in fit region | Fitting too close to f_knee; use f < f_knee/20 |
| Floor value wrong | SQUIDParams attribute name mismatch |

---

## Relevant Formulas

```
Total SQUID noise model:
  S_Φ(f) = S_Φ_white × (1 + f_knee / f)              [Eq. 6.12]

Asymptotic white noise limit (f >> f_knee):
  S_Φ(f) → S_Φ_white                                  [Eq. 6.13]

Asymptotic 1/f limit (f << f_knee):
  S_Φ(f) → S_Φ_white × f_knee / f                    [Eq. 6.14]

At the knee:
  S_Φ(f_knee) = 2 × S_Φ_white                         [by definition]

Log-log slope at frequency f:
  d ln S_Φ / d ln f = −f_knee / (f + f_knee)

  → 0    when f >> f_knee  (white regime)
  → −1   when f << f_knee  (1/f regime)

Unit conversion:
  S_Φ [Wb²/Hz] = S_Φ [Φ₀²/Hz] × Φ₀²
  Φ₀ = h/(2e) = 2.068 × 10⁻¹⁵ Wb
```

---

## Expected Numerical Values (Run 6 defaults)

| Quantity | Value |
|---|---|
| White floor | 6.000 × 10⁻⁷ Φ₀²/Hz |
| f_knee | 1 kHz |
| S_Φ at f_knee | 1.200 × 10⁻⁶ Φ₀²/Hz (= 2 × floor) |
| S_Φ at 10 kHz | ≈ 6.60 × 10⁻⁷ Φ₀²/Hz (floor × 1.1) |
| S_Φ at 100 kHz | ≈ 6.06 × 10⁻⁷ Φ₀²/Hz (floor × 1.01) |
| S_Φ at 1 MHz | ≈ 6.006 × 10⁻⁷ Φ₀²/Hz (floor × 1.001) |
| √S_Φ white floor | ≈ 7.75 × 10⁻⁴ Φ₀/√Hz ≈ 1.60 × 10⁻¹⁸ Wb/√Hz |
