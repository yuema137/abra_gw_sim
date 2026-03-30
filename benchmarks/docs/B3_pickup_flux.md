# B3 — GW Pickup Flux Spectra: Circular vs Figure-8

**Module:** `benchmarks/b3_pickup_flux.py`
**Thesis references:** Eqs. 6.8–6.9 (p. 96–97)
**Module under test:** `abra_sim/detector_geometry.py` — `gw_flux_circular_pickup`,
`gw_flux_figure8_pickup`, `gw_flux_spectrum`
**Depends on:** B1 (uses the computed chirp waveform as input)

---

## Purpose

This benchmark tests the two pickup coil geometries that ABRA uses to detect
gravitational waves.  A passing GW induces an oscillating magnetic flux through the
pickup loop by modulating the effective area sampled by the DC toroidal field.
The two loop geometries couple to the GW differently: the circular loop picks up
only the cross polarisation h×, while the figure-8 loop picks up a combination of
both h+ and h× — and critically, they couple with *different powers of frequency*
(ω³ vs ω²).  This benchmark checks those frequency laws quantitatively.

---

## Physical Background

### Circular Pickup Loop (Eq. 6.8)

A circular loop of radius r centred on the toroid axis picks up a flux proportional
to h× only.  For a GW propagating at polar angle θ_h and azimuthal angle φ_h:

```
Φ_circ(f) = (i/3√2) × ω³ × B_max × π r² × R_in × a(a + 2R_in) / c³
            × sin²(θ_h) × h̃×(f)
```

where a = R_out − R_in is the winding annular width.

**Key scaling: Φ_circ ∝ ω³.**  This arises because:
- The GW tidal distortion of the loop area is proportional to h × (loop size)
- The time derivative of flux (EMF) brings one power of ω
- The loop couples to B₀ weighted by the fractional area change, giving ω²
- The effective flux coupling to the SQUID has one more ω from the SQUID impedance matching

### Figure-8 Pickup Loop (Eq. 6.9)

A figure-8 loop with half-radius r centred on the toroid at radius R_in couples
to both h× and h+ via:

```
Φ_8(f) = (1/3√2) × ω² × B_max × r³ × R_in × ln(1 + a/R_in) / c²
         × sin²(θ_h) × [h̃×(f) sin(φ_h) − h̃+(f) cos(θ_h) cos(φ_h)]
```

**Key scaling: Φ_8 ∝ ω².**  The figure-8 geometry cancels the common-mode
background field, leaving a differential coupling that goes as ω² rather than ω³.

### Optimal Sky Angles

For the benchmark, the sky angles are set to:
- θ_h = π/2 (source in the equatorial plane of the toroid)
- φ_h = π/2 (maximises the h× coupling, zeros out the h+ term in Eq. 6.9)

At these angles, `sin²(θ_h) = 1` and `sin(φ_h) = 1`, so both pickups are at
maximum coupling.

### Combined Spectral Shape

Because the GW input chirp has amplitude `|h̃(f)| ∝ f^{-7/6}` (from B1), the
*observed* pickup flux spectra have slopes:

```
|Φ_circ(f)| ∝ f³ × f^{-7/6} = f^{3 - 7/6} = f^{11/6} ≈ f^{1.833}
|Φ_8(f)|    ∝ f² × f^{-7/6} = f^{2 - 7/6} = f^{5/6}  ≈ f^{0.833}
```

The difference of 1.000 in the log-log slopes is the cleanest cross-check of the
two equations.

---

## What the Plot Shows

### Left Panel — Flux magnitude |Φ(f)|

| Element | What it represents |
|---|---|
| Blue solid line | \|Φ_circ(f)\| — circular pickup (Eq. 6.8) |
| Orange dashed line | \|Φ_8(f)\| — figure-8 pickup (Eq. 6.9) |
| Blue dotted line | f^{11/6} reference slope for circular |
| Orange dotted line | f^{5/6} reference slope for figure-8 |
| Blue shading | ABRA science band |
| Black dashed vertical | f_ISCO cut-off |

### Right Panel — Ratio |Φ_8| / |Φ_circ|

| Element | What it represents |
|---|---|
| Purple solid line | Ratio of figure-8 to circular flux |
| Grey dotted line | f^{-1} reference (confirms ω difference of 1) |
| Annotation | Ratio value at 1 MHz |

---

## How to Verify by Eye

**Step 1: Check both lines are straight on log-log.**
Any curvature means the frequency scaling is wrong or the GW input has been
inadvertently modified.

**Step 2: Check the dotted reference lines coincide with the data.**
The reference slopes (f^{11/6} and f^{5/6}) should overlay the data exactly.
They differ from f³ and f² because the chirp envelope adds f^{−7/6}.

**Step 3: Check circular lies above figure-8 at high frequency.**
Because circular scales as f^{11/6} and figure-8 as f^{5/6}, and 11/6 > 5/6,
the circular flux must be larger at high frequencies.

**Step 4: On the ratio panel, verify the 1/f slope.**
The ratio |Φ_8|/|Φ_circ| must fall with a slope of exactly −1 on the log-log
plot.  This is the model-independent cross-check between the two equations: if
the slopes differ by exactly 1 power of ω, their ratio must be ∝ 1/ω.

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| Circular log-log slope | 11/6 ≈ 1.833 ± 6% | polyfit vs freq | Eq. 6.8 |
| Figure-8 log-log slope | 5/6 ≈ 0.833 ± 6% | polyfit vs freq | Eq. 6.9 |
| Slope difference | 1.000 ± 5% | slope_circ − slope_fig8 | Eqs. 6.8–6.9 |

> **Note on the "expected" slopes:** The slopes 11/6 and 5/6 are the *observable*
> slopes when the TaylorF2 chirp (∝ f^{-7/6}) is used as input.  The pure geometric
> slopes ω³ and ω² are verified independently in B8, which uses a flat unit-strain
> input.

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Slope difference ≠ 1.0 | One equation uses ω² where it should use ω³ |
| Both slopes equal | Circular using ω² instead of ω³ |
| Ratio doesn't fall as 1/f | Frequency argument not passed correctly |
| Figure-8 > Circular at all frequencies | ω exponents swapped |
| Zero flux everywhere | `sin²(θ_h)` factor at 0 — wrong sky angle |

---

## Relevant Formulas

```
Circular pickup (Eq. 6.8):
  Φ_circ(f) = (i ω³)/(3√2 c³) × B_max × π r² × R_in × a(a + 2R_in)
              × sin²(θ_h) × h̃×(f)

Figure-8 pickup (Eq. 6.9):
  Φ_8(f) = ω²/(3√2 c²) × B_max × r³ × R_in × ln(1 + a/R_in)
            × sin²(θ_h) × [h̃× sinφ_h − h̃+ cosθ_h cosφ_h]

At optimal angles (θ_h = φ_h = π/2):
  Φ_circ(f) ∝ ω³ × h̃×(f)
  Φ_8(f)    ∝ ω² × h̃×(f)

Net slopes with TaylorF2 input (|h̃| ∝ f^{-7/6}):
  |Φ_circ| ∝ f^{3 − 7/6} = f^{11/6} ≈ f^{1.833}
  |Φ_8|    ∝ f^{2 − 7/6} = f^{5/6}  ≈ f^{0.833}

Ratio:
  |Φ_8| / |Φ_circ| ∝ f^{−1}
```

---

## Expected Numerical Values

| Quantity | Value |
|---|---|
| r_pickup | 4.5 cm (both loops) |
| θ_h, φ_h | π/2, π/2 (optimal) |
| \|Φ_circ\| at 1 MHz | ~5.3 × 10⁻¹⁶ Wb/Hz |
| \|Φ_8\| at 1 MHz | ~7.5 × 10⁻²¹ Wb/Hz |
| Ratio at 1 MHz | ~7.1 × 10⁻⁶ |
| Circular slope | 1.833 |
| Figure-8 slope | 0.833 |
