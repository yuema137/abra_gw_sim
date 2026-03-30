# B2 — Toroidal DC Magnetic Field Profile

**Module:** `benchmarks/b2_toroidal_field.py`
**Thesis references:** Eq. 6.5; Table 4.1 (p. 53)
**Module under test:** `abra_sim/detector_geometry.py` — `ToroidGeometry`, `toroidal_field`

---

## Purpose

This benchmark validates the spatial profile of the ABRA-10cm toroidal DC magnetic
background field B₀(ρ).  This field is the source of the detector's sensitivity to
both gravitational waves and axion dark matter — it converts an oscillating magnetic
flux into a measurable signal via the pickup loop.  Getting B₀(ρ) right is a
prerequisite for every other simulation module.

---

## Physical Background

### Toroidal DC Field (Eq. 6.5)

The ABRA detector uses a toroidal solenoid wound on a torus with inner radius R_in
and outer radius R_out.  Inside the winding, the field is toroidal (pointing in the
azimuthal φ direction) and falls as 1/ρ due to Ampère's law applied to a toroidal
coil:

```
B₀(ρ) = B_max × (R_in / ρ) × ê_φ    for  R_in ≤ ρ ≤ R_out
B₀(ρ) = 0                             for  ρ < R_in  or  ρ > R_out
```

This is exactly analogous to the field inside a toroidal solenoid: a 1/ρ radial
dependence arises because the total enclosed current grows linearly with azimuthal
path length while the Amperian loop circumference grows as 2πρ.

### Why the 1/ρ Shape Matters for Detection

The GW pickup flux (Eqs. 6.8–6.9) and axion pickup flux (Eq. 5.2) both involve
integrals of B₀(ρ) over the winding cross-section.  The key geometric factor is:

```
∫_{R_in}^{R_out} B₀(ρ) dρ = B_max × R_in × ln(R_out / R_in)
```

An incorrect radial profile changes this integral and mis-scales every output of the
simulation.

### ABRA Run 6 Geometry (Table 4.1, p. 53)

| Parameter | Symbol | Value |
|---|---|---|
| Inner winding radius | R_in | 3.0 cm |
| Outer winding radius | R_out | 6.0 cm |
| Torus height | h | 12.0 cm |
| Peak field at R_in | B_max | 1.0 T |

---

## What the Plot Shows

The benchmark produces a single-panel plot of B₀(ρ) vs. radial position ρ.

| Element | What it represents |
|---|---|
| Blue solid line | Computed B₀(ρ) from `toroidal_field()` |
| Red dashed line | Analytic 1/ρ reference: B_max × R_in / ρ |
| Grey shading | Winding region [R_in, R_out] |
| Dashed vertical lines | R_in and R_out boundaries |
| Horizontal dotted line | B_max = 1.0 T reference |
| Annotated point | B(R_mid) with value and formula |

---

## How to Verify by Eye

**Step 1: Check zero outside the winding.**
The curve must be exactly zero for ρ < R_in (left of the shaded region) and
for ρ > R_out (right of the shaded region).  Any non-zero value there indicates
the winding boundary condition is not enforced.

**Step 2: Check the value at R_in.**
At the left edge of the shaded region, the curve must touch the horizontal
B_max = 1.0 T dotted line.  B(R_in) = B_max is enforced by definition of B_max.

**Step 3: Check that solid and dashed lines coincide.**
Inside the winding, the blue solid curve and the red dashed analytic reference
`B_max × R_in / ρ` must lie exactly on top of each other.  Any gap means the
1/ρ law is not correctly implemented.

**Step 4: Check the annotated mid-winding value.**
The annotation shows B(R_mid) = B_max × R_in / R_mid.
For the default geometry:
```
R_mid = (3 + 6)/2 = 4.5 cm
B(R_mid) = 1.0 × 3.0/4.5 = 0.667 T
```

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| B(R_in) / B_max | 1.000000 | direct evaluation | Eq. 6.5 |
| B(R_mid) | 0.6667 T | direct evaluation | Eq. 6.5 |
| B = 0 outside | 0 exactly | at ρ = R_out + 1 cm | Eq. 6.5 |
| Log-log slope inside | −1.000 ± 1% | polyfit in (R_in, R_out) | Eq. 6.5 |

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Non-zero field outside windings | Missing boundary check in `toroidal_field()` |
| B(R_in) < B_max | Normalization applied at wrong reference point |
| Solid and dashed lines diverge | Using ρ² instead of ρ in denominator |
| Slope ≠ −1 on log-log | Field computed as constant rather than 1/ρ |
| Field is flat across winding | Averaging error — B stored per cell rather than at centroid |

---

## Relevant Formulas

```
Toroidal field:
  B₀(ρ) = B_max × (R_in / ρ)      for  R_in ≤ ρ ≤ R_out   [Eq. 6.5]
  B₀(ρ) = 0                         elsewhere

Peak field at inner radius:
  B(R_in) = B_max                                           [by definition]

Field at any interior point:
  B(ρ) = B(R_in) × R_in / ρ

Radial integral (appears in GW and axion flux formulas):
  ∫_{R_in}^{R_out} B(ρ) dρ = B_max × R_in × ln(R_out / R_in)

For ABRA Run 6:
  ∫ B dρ = 1.0 × 0.030 × ln(6/3) = 0.030 × 0.693 = 0.02079 T·m
```

---

## Expected Numerical Values (Run 6 defaults)

| Quantity | Value |
|---|---|
| R_in | 3.0 cm |
| R_out | 6.0 cm |
| B_max | 1.0 T |
| B(R_mid = 4.5 cm) | 0.6667 T |
| B(R_out = 6 cm) | 0.5000 T (just inside) |
| B = 0 for ρ > R_out | exactly 0 |
| ∫ B dρ | 0.02079 T·m |
