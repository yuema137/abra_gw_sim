# B6 — Axion Dark Matter Signal

**Module:** `benchmarks/b6_axion_signal.py`
**Thesis references:** Eqs. 5.1–5.5; Section 5.2 (p. 67–73)
**Module under test:** `abra_sim/axion_signal.py` — `AxionParams`, `generate_axion_field`,
`axion_flux_on_pickup`, `axion_signal_power`, `axion_velocity_distribution`

---

## Purpose

ABRA-10cm was originally designed and optimised to search for axion dark matter (DM),
and gravitational wave detection is a secondary science goal enabled by the same
hardware.  This benchmark validates the axion signal model: the time-domain field
oscillation, its coupling to the pickup flux, the spectral line shape from the
Standard Halo Model (SHM), and the velocity distribution that sets the signal
coherence time.  These results feed into the signal-to-noise and scan strategy for
axion searches.

---

## Physical Background

### What is an Axion?

The axion is a hypothetical pseudoscalar particle originally proposed to solve the
strong CP problem of QCD (Peccei-Quinn mechanism).  It has since become one of the
leading dark matter candidates.  If the local dark matter density ρ_DM ≈ 0.4 GeV/cm³
is made entirely of axions with mass m_a, they form a coherent oscillating classical
field in the galaxy.

### Axion Field Oscillation (Eq. 5.1)

The local axion field is modelled as a superposition of N particles from the SHM,
each with a slightly different frequency (due to its velocity):

```
a(t) = Σ_{i=1}^{N} √(2ρ_DM / N m_a) × cos(m_a c² t/ℏ + m_a v_i² t / (2ℏ) + φ_i)
```

Here:
- The prefactor sets the correct energy density:
  `⟨a(t)²⟩ × m_a² ≈ ρ_DM`
- The term `m_a v_i² / (2ℏ)` is the Doppler shift from axion velocity v_i
- φ_i are random initial phases (uniform distribution)

The **central oscillation frequency** is:

```
f_a = m_a c² / h
```

For m_a = 1 μeV: `f_a = (10⁻⁶ eV × 1.602×10⁻¹⁹ J/eV) / (6.626×10⁻³⁴ J·s) ≈ 242 MHz`

### Coherence Time (Eq. 5.4)

Because different axion particles have slightly different velocities (drawn from the
SHM Maxwell-Boltzmann distribution), their phases drift apart over time, destroying
the coherence.  The coherence time is set by the fractional bandwidth:

```
Δf/f_a ≈ (v₀/c)² / 2  ≈  (220 km/s / 3×10⁵ km/s)² / 2  ≈  2.7 × 10⁻⁷
```

Therefore:

```
τ_coh ≈ 1/Δf = 1/(f_a × (v₀/c)²/2)
```

For f_a = 242 MHz: `τ_coh ≈ 1/(242×10⁶ × 2.7×10⁻⁷) ≈ 15 ms`

This coherence time determines the optimal integration time for an axion search:
integrating longer than τ_coh gains no further signal-to-noise.

### Pickup Flux Coupling (Eq. 5.2)

The axion field induces an oscillating EMF in the pickup loop through its coupling
to the toroidal magnetic field:

```
Φ_pickup(t) = g_{aγγ} × B_max × G_V × V × m_a × a(t)
```

where:
- **g_{aγγ}** is the axion-photon coupling constant [GeV⁻¹]
- **G_V** is a dimensionless geometric form factor (integral of B field over volume, Eq. 5.3)
- **V** is the active volume of the winding

The key point: **Φ(t) is strictly proportional to a(t)** — the coupling is linear,
with no frequency dependence.  This is fundamentally different from the GW case
(Eqs. 6.8–6.9), where the coupling grows as ω² or ω³.

### Signal Power (Eq. 5.3)

The average signal power (variance of the flux):

```
A = ⟨Φ_pickup²⟩ = g_{aγγ}² × B_max² × G_V² × V² × ρ_DM / m_a
```

This is the quantity that enters the signal-to-noise ratio for an axion search.

### Standard Halo Model Velocity Distribution (Eq. 5.5)

The SHM assumes a Maxwell-Boltzmann speed distribution:

```
f(v) = (4π v²) / (√π v₀³) × exp(−v²/v₀²)   for  v < v_esc
     = 0                                        for  v ≥ v_esc
```

where:
- **v₀ = 220 km/s** is the characteristic speed (≈ galactic rotation speed)
- **v_esc ≈ 544 km/s** is the Galactic escape velocity

The most probable speed is `v_mp = v₀ × √(2/3) ≈ 180 km/s`.
The mean speed is `⟨v⟩ = 2v₀/√π ≈ 249 km/s`.

### Erlang / Lorentzian PSD (Eq. 5.5)

Because the axion field is a sum of many cosines with a spread of frequencies
(set by the velocity distribution), its PSD is not a perfect delta-function but
a spectral line of finite width.  For large N_particles, the PSD of the flux
converges to an **Erlang distribution** (a special case of the Gamma distribution),
which approaches a Lorentzian for large coherence numbers.

---

## What the Plot Shows

The benchmark produces a 2×2 figure with four panels.

### Top-Left — Axion field time series a(t)

| Element | What it represents |
|---|---|
| Blue solid line | a(t) from `generate_axion_field()` (first 5 oscillation cycles) |
| Annotation | Oscillation period T_osc = 1/f_a |

Shows the oscillating axion field evaluated as a sum of N = 500 plane waves.
The amplitude modulates slowly over the coherence time τ_coh >> T_osc.

### Top-Right — Pickup flux Φ(t)

| Element | What it represents |
|---|---|
| Red solid line | Φ_pickup(t) from `axion_flux_on_pickup()` |
| Text box | |corr(a, Φ)| should equal 1.0000 |

Should be visually identical in shape to the top-left panel — just scaled
by the coupling constant g_{aγγ} × B_max × G_V × V × m_a.

### Bottom-Left — Flux PSD near f_a

| Element | What it represents |
|---|---|
| Blue line | One-sided PSD of Φ(t) vs f/f_a |
| Black dashed vertical | f = f_a |
| Annotation | FWHM = Δf ≈ f_a × (v₀/c)² / 2 |

Shows the narrow spectral line centred at f_a.  The width is set by the
velocity dispersion of the SHM.  This panel reveals whether the phase
evolution from individual particle velocities is correctly implemented.

### Bottom-Right — SHM speed distribution f(v)

| Element | What it represents |
|---|---|
| Green curve | Maxwell-Boltzmann f(v) |
| Grey dashed | v₀ = 220 km/s characteristic speed |
| Orange dotted | Most probable speed v_mp |
| Blue shading | v < v₀ region |
| Red dash-dot | v_esc ≈ 544 km/s escape velocity cut-off |

Shows the velocity distribution used to draw axion particle velocities
when generating the field.

---

## How to Verify by Eye

**Step 1: Check that a(t) oscillates at f_a.**
Count the number of oscillations in the shown time window.  The period should
match the annotated T_osc = 1/f_a.  For m_a = 1 μeV and f_a = 242 MHz,
T_osc ≈ 4.1 ns.

**Step 2: Check that Φ(t) has the same waveform shape as a(t).**
The two top panels should show the same oscillation pattern — the flux is
simply a rescaled version of the field.  The text box confirms |corr(a, Φ)| = 1.0.
Any difference in shape indicates a frequency-dependent coupling has been
accidentally introduced.

**Step 3: Check that the PSD peak is exactly at f/f_a = 1.**
The spectral line must sit precisely at f/f_a = 1 on the x-axis.  A shift
indicates the oscillation frequency is not exactly m_a c²/h.

**Step 4: Check the spectral linewidth.**
The FWHM of the spectral peak should be approximately:
```
Δf/f_a ≈ (v₀/c)² / 2 ≈ (220/3×10⁵)² / 2 ≈ 2.7 × 10⁻⁷
```
A much narrower line means too few particles in the sum (not enough velocity
spread); a much wider line means the velocity distribution was misconfigured.

**Step 5: Check the Maxwell-Boltzmann distribution shape.**
The speed distribution should:
- Peak near v₀ × √(2/3) ≈ 180 km/s (most probable speed)
- Be zero beyond v_esc ≈ 544 km/s (red dash-dot line)
- Have a characteristic long tail toward high speeds

---

## Numeric Pass/Fail Checks

| Check | Expected | Method | Thesis ref |
|---|---|---|---|
| PSD peak at f_a | f_peak / f_a = 1.000 ± 1% | argmax of FFT | Eq. 5.1 |
| Linear coupling | \|corr(a, Φ)\| = 1.0000 ± 1% | Pearson r | Eq. 5.2 |
| v_peak / v₀ | 1.000 ± 15% | argmax of f(v) | Eq. 5.5 (SHM) |

---

## Common Failure Modes

| Symptom | Likely cause |
|---|---|
| Φ(t) ≠ a(t) in shape | Frequency-dependent term accidentally included in flux |
| PSD peak shifted from f_a | Units error in m_a (eV vs kg) |
| Corr(a, Φ) < 1 | Nonlinear or frequency-dependent coupling |
| PSD too narrow | N_particles too small; velocity spread not sampled |
| f(v) doesn't cut off at v_esc | Escape velocity condition missing |
| f(v) peak at v = 0 | Using probability density instead of speed distribution |

---

## Relevant Formulas

```
Axion field (Eq. 5.1):
  a(t) = Σᵢ √(2ρ_DM / N mₐ) × cos(mₐc²t/ℏ + mₐvᵢ²t/(2ℏ) + φᵢ)

Central frequency:
  fₐ = mₐc² / h

Pickup flux (Eq. 5.2):
  Φ(t) = g_{aγγ} × B_max × G_V × V × mₐ × a(t)

Signal power (Eq. 5.3):
  A = ⟨Φ²⟩ = g²_{aγγ} × B²_max × G²_V × V² × ρ_DM / mₐ

Coherence bandwidth (Eq. 5.4):
  Δf/fₐ ≈ (v₀/c)² / 2

Coherence time:
  τ_coh ≈ 1/Δf = 2c² / (fₐ v₀²)

SHM speed distribution (Eq. 5.5):
  f(v) = (4πv²)/(√π v₀³) × exp(−v²/v₀²)    v < v_esc
       = 0                                      v ≥ v_esc

Most probable speed:
  v_mp = v₀ × √(2/3) ≈ 0.816 × v₀

Galactic parameters:
  v₀    = 220 km/s
  v_esc = 544 km/s
  ρ_DM  = 0.4 GeV/cm³
```

---

## Expected Numerical Values (m_a = 1 μeV)

| Quantity | Value |
|---|---|
| fₐ | 241.8 MHz |
| T_osc | 4.13 ns |
| τ_coh | ~7.7 ms |
| Δf/fₐ | 2.7 × 10⁻⁷ |
| v₀ | 220 km/s |
| v_esc | 544 km/s |
| v_mp | ≈ 180 km/s |
| Signal power A (Run 6 volume) | ~10⁻⁶⁵ Wb² |
