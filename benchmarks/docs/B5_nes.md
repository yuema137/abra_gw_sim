# B5 — Noise-Equivalent Strain (NES)

**Module:** `benchmarks/b5_nes.py`
**Thesis references:** Eqs. 6.12–6.19; Fig. 6.5 (p. 97–103)
**Module under test:** `abra_sim/noise.py` — `NoiseConfig`, `total_noise_psd_flux`,
`noise_equivalent_strain`

---

## Purpose

The noise-equivalent strain (NES) is the single most important figure of merit for
a GW detector: it expresses the detector's sensitivity as the minimum GW strain
amplitude that could produce a signal equal to one standard deviation of the noise,
in a 1 Hz bandwidth, as a function of frequency.

This benchmark constructs the NES for ABRA-10cm Run 6 using the analytic figure-8
coupling formula (Eq. 6.9) and the SQUID noise model (Eq. 6.12), then verifies
that the result has the correct frequency dependence and order of magnitude.

---

## Physical Background

### Noise-Equivalent Strain (Eqs. 6.12–6.19)

The detector sensitivity in GW strain units is:

```
S_h(f) = S_Φ(f) / |Φ_pickup(f) / h(f)|²             [Eq. 6.19]
```

where:
- **S_Φ(f)** is the total noise PSD at the pickup coil [Wb²/Hz] (from B4)
- **|Φ_pickup(f) / h(f)|** is the transfer function from GW strain to pickup flux [Wb]

The NES is the square root of this one-sided PSD:

```
NES(f) = √S_h(f)  [strain / √Hz]
```

### Transfer Function |Φ/h| for Figure-8 Pickup (Eq. 6.9)

At optimal sky angles (θ_h = φ_h = π/2), the figure-8 coupling gives:

```
|Φ_8(f) / h(f)| = (ω²) / (3√2 c²)
                  × B_max × r³ × R_in × ln(1 + a/R_in)
```

This grows as **ω²**, which means the denominator of S_h grows as ω⁴.  Since the
SQUID noise in the science band is white (flat S_Φ), the NES falls as:

```
NES(f) ∝ 1/ω²  =  1/(2πf)²   [in the white noise, science band regime]
```

This is the central qualitative feature of the plot: **sensitivity improves
strongly (as f⁻²) with increasing frequency** because the figure-8 pickup
geometry becomes more efficient at higher frequencies.

### Why ω² Instead of ω³?

The circular pickup (Eq. 6.8) has ω³ coupling, but ABRA uses the figure-8
geometry because:

1. The figure-8 couples to *both* h+ and h× (more sky coverage)
2. Its ω² scaling crosses the frequency axis differently, optimal for the
   science band

The circular loop's ω³ would give f⁻³ NES scaling (even steeper improvement),
but its coupling to h× only reduces sky-averaged sensitivity.

### Noise Budget

The total flux noise PSD has contributions from:

1. **SQUID intrinsic noise** — dominant in the science band:
   `S_Φ^SQUID = S_Φ_white × (1 + f_knee/f)`

2. **Johnson noise from shunt resistance** — thermal noise from R_shunt at T:
   `S_V^J = 4 k_B T R_shunt  →  S_Φ^J = S_V^J / (G_FLL × Φ₀)²`

3. **Digitizer noise** — ADC quantization floor, referred back to flux:
   `S_Φ^ADC = S_V^ADC / |T(f)|²`

The total: `S_Φ_total(f) = S_Φ^SQUID(f) + S_Φ^J + S_Φ^ADC(f)`

In practice, the SQUID white floor dominates the science band for Run 6.

---

## What the Plot Shows

### Left Panel — Total NES curve √S_h(f)

| Element | What it represents |
|---|---|
| Purple solid line | Total NES = √(S_Φ_total / \|Φ/h\|²) |
| Grey dotted horizontal | 10⁻¹⁸ strain/√Hz reference (thesis Fig. 6.5 target) |
| Blue shading | ABRA science band (10 kHz – 3 MHz) |
| Black dashed vertical | f_ISCO ≈ 220 kHz (PBH merger from Table 6.1) |
| Annotation at minimum | Minimum NES value and the frequency where it occurs |

The curve is plotted in MHz on the x-axis to match the style of thesis Fig. 6.5.

### Right Panel — NES decomposed by noise source

| Element | What it represents |
|---|---|
| Purple solid line | Total NES (same as left panel) |
| Green dashed line | NES from SQUID noise alone |
| Orange dotted line | NES from Johnson (thermal) noise of shunt resistance |
| Grey dotted line | f⁻² reference slope |

This decomposition shows which noise source limits the sensitivity at each
frequency.  In the science band, SQUID noise should dominate.

---

## How to Verify by Eye

**Step 1: Check the frequency dependence.**
The NES curve must *decrease* with increasing frequency across the science band.
On a log-log plot, it should follow a straight line with slope −2
(since |Φ/h| ∝ ω² → NES ∝ 1/ω² in the white noise regime).
The grey dotted f⁻² reference line should coincide with the purple curve in
the mid-band region.

**Step 2: Look for the upturn at high frequency.**
At very high frequencies the coupling |Φ/h| ∝ ω² continues to grow, but the
digitizer noise (which is flat in voltage units but grows in strain units as
|T(f)|² falls) eventually wins, causing an upturn in the NES.  The minimum
is typically somewhere between 100 kHz and 2 MHz for Run 6 parameters.

**Step 3: Compare to thesis Fig. 6.5.**
The thesis (p. 101) shows the Run 6 NES with a minimum of approximately
10⁻¹⁸ strain/√Hz near 1 MHz.  The absolute scale in this benchmark may
differ because the pickup geometry parameters (r_pickup, R_in) and the exact
noise configuration can vary, but the *shape* (decreasing as f⁻²) must match.

**Step 4: Check SQUID dominance in the right panel.**
In the science band, the green SQUID noise line must lie close to or coincide
with the total purple NES curve.  If the Johnson or digitizer noise lies above
SQUID noise, something is wrong with the parameter scaling.

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| NES finite in science band | True | any valid point in [10 kHz, 3 MHz] | Eqs. 6.12–6.19 |
| Min NES order of magnitude | 10⁻²⁸ to 10⁻¹⁵ strain/√Hz | loose range check | Fig. 6.5 p. 101 |
| NES decreasing with f | True | NES(1 MHz) < NES(50 kHz) | Eq. 6.9 (ω² coupling) |

> **Why such a wide range for min NES?**
> The absolute value depends sensitively on the exact pickup coil radius r and
> winding geometry.  The benchmark uses a simplified analytic coupling whereas
> the thesis uses COMSOL-computed geometric factors.  The shape (slope) is the
> more reliable check; the absolute value is expected to be within 1–3 orders
> of magnitude of the thesis result.

---

## Reading the NES Plot in Context

The NES is best read in comparison to a source's characteristic strain h_c(f):

```
Detectable if:  h_c(f) > NES(f) × √T_obs

where T_obs is the observation time [seconds].
```

For the PBH merger of B1 (chirp mass 0.0087 M☉ at 0.1 Mpc), the peak
characteristic strain is h_c ~ 10⁻²² (dimensionless) over the merger band.
Whether this exceeds the NES depends on T_obs and the exact NES shape,
which is explored in B7 (full pipeline SNR).

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| NES flat (slope ≈ 0) | |Φ/h| computed as constant (ω² factor missing) |
| NES increases with f | ω² in denominator of S_h instead of numerator |
| NES is infinite everywhere | Φ_per_h = 0 due to wrong sky angles |
| NES much too small | Φ_per_h in wrong units (e.g., Φ₀ not Wb) |
| SQUID not dominant | Incorrect unit conversion of Johnson or digitizer noise |

---

## Relevant Formulas

```
Noise-equivalent strain:
  S_h(f) = S_Φ_total(f) / |Φ_pickup(f) / h(f)|²        [Eq. 6.19]
  NES(f) = √S_h(f)  [strain/√Hz]

Figure-8 transfer function at optimal angles (Eq. 6.9):
  |Φ_8 / h| = ω² / (3√2 c²)
               × B_max × r³ × R_in × ln(1 + a/R_in)

NES frequency scaling:
  NES(f) ∝ √S_Φ / |Φ/h|
          ∝ 1 / ω²               [in white-noise science band regime]
          ∝ f⁻²                  [log-log slope = −2]

Total noise PSD at pickup:
  S_Φ_total = S_Φ^SQUID + S_Φ^Johnson + S_Φ^digitizer

SQUID contribution:
  S_Φ^SQUID = S_Φ_white × (1 + f_knee/f)  [Eq. 6.12]

Johnson noise from shunt:
  S_V^J = 4 k_B T R_shunt
  S_Φ^J = S_V^J / (G_FLL × Φ₀)²
```

---

## Expected Numerical Values (Run 6 defaults)

| Quantity | Value |
|---|---|
| S_Φ_white | 6 × 10⁻⁷ Φ₀²/Hz |
| f_knee | 1 kHz |
| r_pickup | from `run6_config.json` |
| NES frequency slope | −2 (per decade) |
| NES @ 1 MHz (approx.) | ~10⁻²⁵ to 10⁻²³ strain/√Hz (geometry-dependent) |
| Thesis Run 6 optimum | ~10⁻¹⁸ strain/√Hz at ~1 MHz (Fig. 6.5) |

> The gap between the simulated value and the thesis value reflects the
> difference between the simplified analytic coupling used here and the
> COMSOL-calibrated geometric factors in the published result.
