# B8 — Frequency Scaling Verification (ω³ vs ω²)

**Module:** `benchmarks/b8_frequency_scaling.py`
**Thesis references:** Eqs. 6.8–6.9 (p. 96–97)
**Module under test:** `abra_sim/detector_geometry.py` — `gw_flux_circular_pickup`,
`gw_flux_figure8_pickup`

---

## Purpose

This is the most fundamental correctness check in the entire library.  It tests
the bare geometric frequency dependence of each pickup formula in complete
isolation — using a constant unit strain h = 10⁻²² (no chirp envelope) so that
the only frequency variation comes from the ω exponents in Eqs. 6.8 and 6.9.

If this benchmark fails, every other benchmark that uses these formulas (B3, B5,
B7) is also unreliable, because the incorrect ω exponent would propagate through
the entire simulation.

---

## Physical Background

### Why the ω Exponents Matter

The pickup flux formulas arise from the geodesic deviation equation applied to
free charges in the toroidal magnet under the influence of a GW.  Each power of ω
has a specific physical origin:

**For the circular loop (Eq. 6.8) — ω³ coupling:**

1. The GW creates a tidal distortion of spacetime.  The relative displacement
   of charges in the loop scales as h × (loop size).

2. The change in enclosed magnetic flux scales as B × (area change) ∝ B × h × r².

3. This is a static coupling ∝ h (zero powers of ω).  However, a static flux
   change does not drive a SQUID — only *oscillating* flux matters.  For an
   oscillating GW (h ∝ e^{−iωt}), differentiating once gives one power of ω.

4. The geometric factor from integrating B₀(ρ) ∝ 1/ρ over the pickup area
   gives another ω from the inductive impedance matching.

5. The final factor of ω comes from the effective coupling of the EMF into the
   SQUID input circuit in the lumped-element approximation.

The net result is **three powers of ω** → Φ_circ ∝ ω³ h̃(f).

**For the figure-8 loop (Eq. 6.9) — ω² coupling:**

The figure-8 cancels the common-mode background by antisymmetric winding.
This cancellation removes one factor of ω from the coupling, leaving
**two powers of ω** → Φ_8 ∝ ω² h̃(f).

### Why Use a Flat Strain Input?

In B3, the input is the actual TaylorF2 chirp, which has |h̃(f)| ∝ f^{−7/6}.
The observable slopes in B3 are therefore 3 − 7/6 = 11/6 and 2 − 7/6 = 5/6.

In B8, a constant unit strain h = 10⁻²² is used at all frequencies.  This
strips away the chirp envelope and isolates the pure geometric exponents:

```
B8 slope (circular)  = 3.000   (pure ω³)
B8 slope (figure-8)  = 2.000   (pure ω²)
```

The difference is the same (1.000), but the individual slopes are easier to
interpret and verify against the equations.

### Residual Plot

The right panel shows the ratio of the computed flux to the exact power-law
reference:

```
Residual_circ(f) = |Φ_circ(f)| / (norm_c × f³)
Residual_8(f)    = |Φ_8(f)|    / (norm_8 × f²)
```

Both should be flat at 1.000 across the entire frequency range.  Any systematic
trend (rising or falling) in the residual indicates a frequency-dependent error
in the implementation — for example, if an extra frequency factor has been
accidentally applied or omitted.

---

## What the Plot Shows

### Left Panel — Flux magnitude vs. frequency (log-log)

| Element | What it represents |
|---|---|
| Blue solid line | \|Φ_circ(f)\| — circular pickup (Eq. 6.8) |
| Orange solid line | \|Φ_8(f)\| — figure-8 pickup (Eq. 6.9) |
| Blue dotted line | Exact f³ reference normalised at f = 50 kHz |
| Orange dotted line | Exact f² reference normalised at f = 50 kHz |
| Annotations | Measured slopes for each curve |

The reference lines must lie exactly on top of the data lines.  If they
diverge, even subtly, at any part of the frequency range, the ω exponent
is wrong.

### Right Panel — Residual (data / reference)

| Element | What it represents |
|---|---|
| Blue solid line | \|Φ_circ\| / (norm × f³) |
| Orange dashed line | \|Φ_8\| / (norm × f²) |
| Black dotted horizontal | Perfect = 1.000 |
| Green shading | ±5% tolerance band |
| Text box | Maximum deviation from 1.000 for each curve |

This is the most sensitive diagnostic.  If there is any deviation from
flatness at 1.000, the corresponding frequency factor is wrong.

---

## How to Verify by Eye

**Step 1: Check that the solid and dotted lines coincide.**
On the left log-log panel, the blue solid (computed circular flux) and the
blue dotted (exact f³ reference) must be visually indistinguishable.
Same for the orange pair with f².  Any visible gap — especially one that
grows with frequency — indicates a coefficient error or wrong exponent.

**Step 2: Check the residuals are flat at 1.0 within ±5%.**
On the right panel, both residuals must lie within the green ±5% band
across the entire frequency range (10 kHz – 3 MHz).  A systematic slope
in the residual means the exponent is slightly wrong.

**Step 3: Check the slope difference.**
Circular slope (3.000) minus figure-8 slope (2.000) must equal exactly 1.000.
This is the cleanest single number to verify: if the difference is 1.0, at
least one of {ω², ω³} is correct, and the other is off by at most a constant.

**Step 4: Check the annotated slopes.**
The slope labels on the left panel should read `slope = 3.000` and
`slope = 2.000` (both to 3 decimal places).  The benchmark assertion
fails if |slope − expected| > 0.05.

---

## Numeric Pass/Fail Checks

| Check | Expected | Tolerance | Method | Thesis ref |
|---|---|---|---|---|
| Circular log-log slope | 3.000 | ± 0.05 | polyfit over full band | Eq. 6.8 |
| Figure-8 log-log slope | 2.000 | ± 0.05 | polyfit over full band | Eq. 6.9 |
| Slope difference | 1.000 | ± 0.02 | slope_circ − slope_8 | Eqs. 6.8–6.9 |

These are the tightest tolerances in the benchmark suite, because any ω exponent
error directly compromises physics (the NES scaling, the GW detectability).

---

## Connection to Other Benchmarks

| Benchmark | How B8 feeds into it |
|---|---|
| B3 | B3 uses the same functions with a chirp input; slopes differ by 7/6 |
| B5 | |Φ/h| in the NES formula uses Eq. 6.9 (ω²); slope −2 in NES |
| B7 | Pipeline uses gw_flux_spectrum which calls the same functions |

If B8 fails, re-examine B3, B5, and B7 before trusting their results.

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Circular slope = 2.0 | ω² used where ω³ is required (Eqs. swapped) |
| Both slopes = 2.0 | gw_flux_circular_pickup internally calls figure-8 formula |
| Residual has negative slope | Extra 1/f factor accidentally included |
| Residual has positive slope | Missing 1/f factor (e.g., c missing from denominator) |
| Slope = 3 but coefficient wrong | Residual flat but not at 1.0 — prefactor error |
| Slopes correct, difference ≠ 1 | Floating-point rounding in polyfit; increase n_freqs |

---

## Relevant Formulas

```
Circular loop flux at unit strain (Eq. 6.8):
  Φ_circ(f) = (i ω³)/(3√2 c³)
               × B_max × π r² × R_in × a(a + 2R_in) × sin²(θ_h) × h

Figure-8 loop flux at unit strain, optimal angles (Eq. 6.9):
  Φ_8(f) = ω²/(3√2 c²)
             × B_max × r³ × R_in × ln(1 + a/R_in) × h

Angular frequency:
  ω = 2πf

Slopes on log-log plot:
  d log|Φ_circ| / d log f = 3.000
  d log|Φ_8|    / d log f = 2.000

Ratio:
  |Φ_circ| / |Φ_8| ∝ ω = 2πf → slope of ratio = +1.000

Residual definition:
  R_circ(f) = |Φ_circ(f)| / (norm_c × f³)  →  1.000 if correct
  R_8(f)    = |Φ_8(f)|    / (norm_8 × f²)  →  1.000 if correct

  where norm_c, norm_8 are set by the value at f = 50 kHz
```

---

## Expected Numerical Values (unit strain h = 10⁻²², optimal sky angles)

| Quantity | Value |
|---|---|
| |Φ_circ| at 100 kHz | ~5 × 10⁻³⁷ Wb |
| |Φ_8| at 100 kHz | ~10⁻⁴² Wb |
| Ratio |Φ_c|/|Φ_8| at 1 MHz | ~3 × 10⁵ |
| Circular slope (fitted) | 3.0000 |
| Figure-8 slope (fitted) | 2.0000 |
| Max residual deviation | < 10⁻¹⁰ (floating-point precision) |
