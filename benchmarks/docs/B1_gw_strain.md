# B1 — GW Strain Spectrum: TaylorF2 SPA Chirp

**Module:** `benchmarks/b1_gw_strain.py`
**Thesis references:** Eqs. 6.1–6.3, 6.10; Table 6.1 (p. 92–95)
**Module under test:** `abra_sim/gw_signal.py` — `BinaryMergerParams`, `generate_binary_chirp`

---

## Purpose

This benchmark validates the frequency-domain gravitational wave strain template used throughout
the simulation.  For a compact binary merger with component masses
M₁ = M₂ = 0.01 M☉ (primordial black holes, thesis Table 6.1) at a luminosity distance
d_L = 0.1 Mpc, it computes the full TaylorF2 stationary-phase approximation (SPA)
waveform h̃(f) and checks that the output has the analytically required properties.

---

## Physical Background

### TaylorF2 SPA Waveform

In the frequency domain, the inspiral waveform under the stationary-phase approximation is:

```
h̃+(f) = A(f) × e^{iΨ(f)}
```

The amplitude (Eq. 6.10) is:

```
A(f) = sqrt(5π/96) × (G M_c)^{5/6} / (c^{3/2} π^{1/6} d_L) × f^{-7/6}
```

where **M_c** is the chirp mass:

```
M_c = (M₁ M₂)^{3/5} / (M₁ + M₂)^{1/5}
```

For M₁ = M₂ = 0.01 M☉:

```
M_c = 0.01 × 2^{-1/5} M☉ ≈ 0.00871 M☉
```

The **f^{−7/6}** power law is the most diagnostic feature of the inspiral phase —
it is a straight line with slope −7/6 ≈ −1.167 on a log-log plot.

### GW Polarisation Tensors (Eqs. 6.1–6.2)

For a source propagating along the z-axis with inclination angle ι (angle between
the orbital angular momentum and the line of sight):

```
h̃+(f)  = (1 + cos²ι)/2 × A(f) e^{iΨ(f)}
h̃×(f)  = cos(ι)       × A(f) e^{iΨ(f)}
```

For **face-on** (ι = 0): both polarisations are equal, `|h̃+| = |h̃×|`.
For **edge-on** (ι = π/2): `h̃× = 0`, only `h̃+` survives.

### ISCO Frequency (Eq. 6.3)

The waveform terminates at the innermost stable circular orbit (ISCO).
For a Schwarzschild black hole of total mass M = M₁ + M₂:

```
f_ISCO = c³ / (6^{3/2} π G M)
```

For M = 0.02 M☉:

```
f_ISCO = (3 × 10^8)³ / (6^{3/2} × π × 6.674×10^{-11} × 0.02 × 1.989×10^{30})
       ≈ 219.8 kHz
```

This falls well inside the ABRA science band (10 kHz – 3 MHz), making this source
detectable in principle.

### Characteristic Strain

The characteristic strain is defined as:

```
h_c(f) = f × |h̃(f)|
```

It is the quantity most commonly compared to instrument sensitivity curves.
During inspiral, `h_c ∝ f^{1/3}` (since `|h̃| ∝ f^{-7/6}` and the extra factor
of f contributes +1 to the exponent).

---

## What the Plot Shows

### Left Panel — Frequency-domain strain |h̃(f)|

| Element | What it represents |
|---|---|
| Red solid line | \|h̃₊(f)\| — plus polarisation amplitude |
| Orange dashed line | \|h̃×(f)\| — cross polarisation amplitude |
| Grey dotted line | Exact f^{−7/6} reference slope |
| Blue shading | ABRA science band (10 kHz – 3 MHz) |
| Black dashed vertical | f_ISCO cut-off |

**Key features to read off:**
- The two polarisation lines should lie on top of each other (face-on, ι = 0)
- Both lines must follow the grey reference line with no systematic deviation
- The signal cuts off abruptly at the black dashed line (f_ISCO)

### Right Panel — Characteristic strain h_c(f) = f |h̃(f)|

| Element | What it represents |
|---|---|
| Red solid line | h_c^+(f) |
| Orange dashed line | h_c^×(f) |
| Grey dotted line | f^{+1/3} reference slope |
| Blue shading | ABRA science band |

**Key features to read off:**
- h_c rises as f^{+1/3} during inspiral (straight line on log-log)
- Peaks near f_ISCO, then drops sharply
- This is the quantity directly compared to `√(f S_h(f))` in sensitivity plots

---

## How to Verify by Eye

**Step 1: Check the inspiral slope.**
On the left panel, the red/orange lines and the grey dotted reference line should
be perfectly parallel and nearly coincident on the log-log scale.
Any deviation means the f^{-7/6} law is not implemented correctly.

**Step 2: Check f_ISCO location.**
The black dashed vertical line should fall at ~220 kHz (read the label on the line).
Confirm it sits inside the blue shaded science band, not outside it.

**Step 3: Check face-on degeneracy.**
The red and orange lines should be indistinguishable on the left panel —
for ι = 0, the plus and cross polarisations carry equal power.

**Step 4: Check the characteristic strain rise.**
On the right panel, the curve must rise (not fall) through the science band,
consistent with f^{+1/3}, and peak just before the ISCO line.

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| f_ISCO | 220 kHz ± 10% | formula | Eq. 6.3, Table 6.1 |
| Amplitude slope | −1.167 ± 4% | log-log polyfit in 30–176 kHz | Eq. 6.10 (TaylorF2) |
| \|h×/h+\| face-on | 1.000 ± 1% | median ratio | Eqs. 6.1–6.2 |

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Slope ≠ −7/6 | Wrong chirp mass or wrong SPA amplitude formula |
| f_ISCO >> 220 kHz | Using M_c instead of M_tot in the ISCO formula |
| h+ ≠ h× at ι = 0 | Polarisation amplitude factors (1 + cos²ι)/2 vs cosι mixed up |
| No signal in ABRA band | f_low set too high, or masses are much larger than Table 6.1 |
| Sharp kinks in the spectrum | Phase Ψ(f) has discontinuities |

---

## Relevant Formulas

```
Chirp mass:   M_c = (M₁ M₂)^{3/5} / (M₁+M₂)^{1/5}

Amplitude:    A(f) ∝ M_c^{5/6} f^{-7/6} / d_L           [Eq. 6.10]

Phase:        Ψ(f) = 2πft_c - φ_c - π/4
              + (3/128)(πGM_c f/c³)^{-5/3} × [1 + PN corrections]

ISCO:         f_ISCO = c³ / (6^{3/2} π G M_tot)          [Eq. 6.3]

h̃+(f):       (1+cos²ι)/2 × A(f) e^{iΨ(f)}              [Eq. 6.1]
h̃×(f):       cos(ι) × A(f) e^{iΨ(f)}                   [Eq. 6.2]

h_c(f):       f × |h̃(f)|                                [standard]
```

---

## Expected Numerical Values (Run 6 defaults)

| Quantity | Value |
|---|---|
| M₁, M₂ | 0.01 M☉ each (Table 6.1) |
| M_c | 0.00871 M☉ |
| d_L | 0.1 Mpc = 3.086 × 10²¹ m |
| ι (inclination) | 0 (face-on) |
| f_ISCO | 219.8 kHz |
| Peak \|h̃+\| | ~3.2 × 10⁻²⁵ Hz⁻¹ |
| Amplitude slope | −1.1667 = −7/6 |
