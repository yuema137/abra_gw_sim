"""
detector_geometry.py — ABRA toroidal magnet geometry and pickup flux formulae.

Implements the mapping from GW strain to magnetic flux on the ABRA pickup loops,
following Pappas Kaliroe PhD Thesis 2024, Sections 6.1 (pp. 88-91).

Key formulas implemented:
  Eq 6.5  — Toroidal DC magnetic field B_0 = B_max(R/ρ) ê_φ
  Eq 6.6  — Biot-Savart integral for GW-induced B_h field
  Eq 6.7  — Flux integral over pickup area
  Eq 6.8  — Analytic flux on circular pickup (h× only, ω³ dependence)
  Eq 6.9  — Analytic flux on figure-8 pickup (h⁺ and h×, ω² dependence)
  Eq 5.11 — Geometric constant G_V (analytic form)
  Eq 5.22 — G_V from flux method

Units: SI throughout.
"""

from __future__ import annotations

import json
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional

# ── Physical constants ─────────────────────────────────────────────────────────
_CONST_PATH = Path(__file__).parent.parent / "constants.json"
with open(_CONST_PATH) as _f:
    _CONSTS = json.load(_f)

mu_0 = _CONSTS["mu_0"]["value"]   # T·m/A


@dataclass
class ToroidGeometry:
    """Geometry parameters for the ABRA toroidal magnet.

    Attributes
    ----------
    R_in : float
        Inner radius of toroid [m]. Thesis p.53: R_in = 30 mm.
    R_out : float
        Outer radius of toroid [m]. Thesis p.53: R_out = 60 mm.
    height : float
        Height of toroid [m]. Thesis p.53: h = 120 mm.
    B_max : float
        Peak magnetic field at inner radius R_in [T]. Thesis p.53: B_max = 1.0 T.
    """
    R_in:   float = 0.030   # m
    R_out:  float = 0.060   # m
    height: float = 0.120   # m
    B_max:  float = 1.0     # T

    @property
    def a(self) -> float:
        """Width of toroid winding: a = R_out - R_in [m]."""
        return self.R_out - self.R_in

    @property
    def volume_cylinder(self) -> float:
        """Approximate toroidal magnetic volume [m³]:
        V ≈ π (R_out² - R_in²) × h (annular cylinder)."""
        return np.pi * (self.R_out**2 - self.R_in**2) * self.height

    @property
    def volume_toroid(self) -> float:
        """Toroidal volume V = π a² × (R_in + a/2) × 2π [m³] for circular cross-section."""
        R_mid = (self.R_in + self.R_out) / 2.0
        return 2.0 * np.pi**2 * (self.a / 2.0)**2 * R_mid


def toroidal_field(
    rho: np.ndarray,
    geom: ToroidGeometry
) -> np.ndarray:
    """Compute the DC toroidal magnetic field magnitude B₀(ρ) inside the toroid.

    The ABRA magnet produces a purely azimuthal (ê_φ) field:

        B₀(ρ) = B_max × (R_in / ρ)    for R_in ≤ ρ ≤ R_out      (Eq 6.5)
        B₀(ρ) = 0                       otherwise

    where ρ is the cylindrical radial coordinate.

    Parameters
    ----------
    rho : np.ndarray
        Radial coordinate(s) [m].
    geom : ToroidGeometry
        Toroid geometry.

    Returns
    -------
    B : np.ndarray
        Field magnitude [T]. Zero outside winding region.

    References
    ----------
    Thesis Eq 6.5, p.90.
    """
    rho = np.asarray(rho, dtype=float)
    B = np.where(
        (rho >= geom.R_in) & (rho <= geom.R_out),
        geom.B_max * geom.R_in / rho,
        0.0
    )
    return B


def gw_flux_circular_pickup(
    omega: float,
    h_cross: complex,
    theta_h: float,
    r_pickup: float,
    geom: ToroidGeometry
) -> complex:
    """GW-induced flux on a circular pickup loop (h× polarization only).

    For a circular pickup inside the toroidal magnet, symmetry eliminates
    the radial (ρ̂) component of the effective current; only the azimuthal (ê_φ)
    component survives, coupling exclusively to the h× polarization:

        Φ_c = (i e^{-iωt} / 16√2) h× ω³ B_max π r² R_in a(a + 2R) sin²(θ_h)  (Eq 6.8)

    where:
      - ω = 2π f (GW angular frequency)
      - r  = pickup loop radius
      - R = R_in (inner radius of toroid, also denoted R in Eq 6.8)
      - a = R_out - R_in (width of toroid winding)
      - θ_h = inclination angle of GW propagation direction

    NOTE: This formula is valid in the rectangular toroid, infinite-height
    approximation. The actual flux requires COMSOL simulation (thesis p.91).

    Parameters
    ----------
    omega : float
        GW angular frequency [rad/s].
    h_cross : complex
        h× strain amplitude [dimensionless].
    theta_h : float
        Polar angle of GW propagation direction [rad]. Thesis Eq 6.8.
    r_pickup : float
        Radius of circular pickup loop [m].
    geom : ToroidGeometry
        Toroid geometry parameters.

    Returns
    -------
    Phi_c : complex
        Flux on circular pickup [Wb]. The factor e^{-iωt} is not included
        (caller must multiply by exp(-i omega t) for time domain).

    References
    ----------
    Thesis Eq 6.8, p.91.
    """
    R = geom.R_in         # inner radius
    a = geom.a            # winding width

    # Eq 6.8: Φ_c = (i / 16√2) h× ω³ B_max π r² R a(a+2R) sin²(θ_h)
    Phi_c = (1j / (16.0 * np.sqrt(2.0))) * \
            h_cross * omega**3 * geom.B_max * \
            np.pi * r_pickup**2 * R * a * (a + 2.0 * R) * \
            np.sin(theta_h)**2

    return Phi_c


def gw_flux_figure8_pickup(
    omega: float,
    h_plus: complex,
    h_cross: complex,
    theta_h: float,
    phi_h: float,
    r_fig8: float,
    geom: ToroidGeometry
) -> complex:
    """GW-induced flux on a semi-circular figure-8 pickup loop.

    The figure-8 pickup breaks the cylindrical symmetry, allowing coupling to
    both h⁺ and h× polarizations via the radial component of the effective current.
    The flux is (Eq 6.9, thesis p.91):

        Φ_8 = (i / 3√2) ω² B_max r³ R_in ln(1 + a/R_in) sin²(θ_h)
               × (h× sin(φ_h) - h⁺ cos(θ_h) cos(φ_h))

    This couples to ω² (vs ω³ for circular), making it more sensitive at lower
    frequencies within the ABRA science band.

    NOTE: Valid in rectangular toroid / infinite-height approximation.
    Full simulation result: Φ_pickup = (1/μ₀) × h^{+/×}(ω) × ω² × COMSOL  (Eq 6.10).

    Parameters
    ----------
    omega : float
        GW angular frequency [rad/s].
    h_plus : complex
        h⁺ strain amplitude [dimensionless].
    h_cross : complex
        h× strain amplitude [dimensionless].
    theta_h : float
        GW propagation polar angle [rad]. Thesis Eq 6.9.
    phi_h : float
        GW propagation azimuthal angle [rad]. Thesis Eq 6.9.
    r_fig8 : float
        Radius of semicircular figure-8 loop [m]. Denoted r in Eq 6.9.
    geom : ToroidGeometry
        Toroid geometry parameters.

    Returns
    -------
    Phi_8 : complex
        Flux on figure-8 pickup [Wb] (without e^{-iωt} factor).

    References
    ----------
    Thesis Eq 6.9, p.91.
    """
    R = geom.R_in    # inner radius (denoted R in Eq 6.9)
    a = geom.a       # width (R_out - R_in)

    # Angular factor
    angular = (h_cross * np.sin(phi_h)
               - h_plus  * np.cos(theta_h) * np.cos(phi_h))

    # Eq 6.9: Φ_8 = (i / 3√2) ω² B_max r³ R ln(1+a/R) sin²(θ_h) × angular
    Phi_8 = (1j / (3.0 * np.sqrt(2.0))) * \
            omega**2 * geom.B_max * \
            r_fig8**3 * R * np.log(1.0 + a / R) * \
            np.sin(theta_h)**2 * angular

    return Phi_8


def gw_flux_figure8_from_simulation(
    omega: np.ndarray,
    h_plus: np.ndarray,
    h_cross: np.ndarray,
    comsol_factor_plus: float,
    comsol_factor_cross: float
) -> np.ndarray:
    """GW-induced flux using COMSOL simulation factors (Eq 6.10).

    When COMSOL simulation results are available, the pickup flux is:

        Φ_pickup = (1/μ₀) × h^{+/×}(ω) × ω² × COMSOL        (Eq 6.10)

    where COMSOL is the output of the simulation in units of flux [Wb].
    The maximum magnetic field and magnet dimensions are folded into COMSOL.

    For ABRA-GW at optimal angle (θ_h = φ_h = π/2), the h× term dominates
    by ~1 order of magnitude (thesis p.99).

    Parameters
    ----------
    omega : np.ndarray
        GW angular frequency array [rad/s].
    h_plus : np.ndarray
        h⁺ strain frequency-domain array [dimensionless].
    h_cross : np.ndarray
        h× strain frequency-domain array [dimensionless].
    comsol_factor_plus : float
        COMSOL simulation output for h⁺ [Wb × μ₀/ω²] (simulation units).
    comsol_factor_cross : float
        COMSOL simulation output for h× [Wb × μ₀/ω²].

    Returns
    -------
    Phi_pickup : np.ndarray
        Pickup flux frequency array [Wb].

    References
    ----------
    Thesis Eq 6.10, p.98.
    """
    Phi_plus  = (1.0 / mu_0) * h_plus  * omega**2 * comsol_factor_plus
    Phi_cross = (1.0 / mu_0) * h_cross * omega**2 * comsol_factor_cross
    return Phi_plus + Phi_cross


def geometric_constant_gv_analytic(
    geom: ToroidGeometry,
    pickup_area: float,
    n_rho: int = 200,
    n_z: int = 100,
    n_phi: int = 100
) -> float:
    """Estimate the geometric constant G_V by numerical integration of Eq 5.11.

    The analytic form is (Eq 5.11, thesis p.72):

        G_V = (1 / B_max V) |∫_Loop dA ∫_Toroid dV' B(r') × (r'-r) / |r'-r|³ · n̂|

    where the surface integral is over the pickup loop area and the volume
    integral is over the toroidal field region.

    This is the Biot-Savart-like coupling integral between the axion effective
    current (proportional to B) and the pickup loop.

    NOTE: This function computes only an approximate value; the full result
    requires COMSOL FEM simulation. The thesis found G_V ≈ 0.017–0.027 for
    Run 1 geometry (Tables 5.1-5.5, pp. 75-77).

    Parameters
    ----------
    geom : ToroidGeometry
        Toroid geometry.
    pickup_area : float
        Area of pickup loop [m²] (π r² for circular loop).
    n_rho, n_z, n_phi : int
        Number of grid points for numerical integration.

    Returns
    -------
    G_V : float
        Estimated geometric coupling constant [dimensionless].

    References
    ----------
    Thesis Eq 5.11, p.72; discussion in Section 5.2.
    """
    # Volume of the toroid (used in denominator)
    # Use the mid-winding volume as the most physical choice (thesis p.77)
    R_mid = (geom.R_in + geom.R_out) / 2.0
    V = np.pi * (geom.R_out**2 - geom.R_in**2) * geom.height

    # Simplified estimate using the flux-based Method 2 (Section 5.2.2):
    # G_V ≈ (1 / μ₀ V) × ∫ B_z dA_pickup
    # For a cylindrical pickup of radius r_p centered on the toroid:
    # The B_z at the center of the toroid from the effective current is found
    # by integrating the axion effective current J_eff = R_in/ρ (Eq 5.18)

    # Numerical Biot-Savart: integrate J_eff over toroid volume to find B_z at origin
    # Grid over toroid volume in cylindrical coordinates
    rho_vals = np.linspace(geom.R_in, geom.R_out, n_rho)
    z_vals   = np.linspace(-geom.height/2, geom.height/2, n_z)
    phi_vals = np.linspace(0, 2*np.pi, n_phi, endpoint=False)

    d_rho = rho_vals[1] - rho_vals[0]
    d_z   = z_vals[1] - z_vals[1] if len(z_vals) < 2 else z_vals[1] - z_vals[0]
    d_phi = phi_vals[1] - phi_vals[0]

    # Effective current density: J_eff = J_max × R_in/ρ in the φ̂ direction
    # Where J_max = 1 (normalized, G_V is ratio)
    # Biot-Savart for B_z at origin from a current loop at (ρ, z) with angle φ:
    # dB_z = (μ₀/4π) J_eff(ρ) dV × [ρ cos(φ)/|r|³ ... ]
    # For the z-component at origin from a φ̂ current element at (ρ, 0, z):
    # J_φ × dV at position r' = (ρ cos φ', ρ sin φ', z)
    # Biot-Savart: B_z at origin = (μ₀/4π) ∫ (J × r' / |r'|³)_z dV'
    # For J = J_φ(-sin φ', cos φ', 0) at r' = (ρ cos φ', ρ sin φ', z):
    # (J × r')_z = J_φ(-sin φ')(z) - J_φ(cos φ')(z) ... let me be careful:
    # J × r' where J = J_φ ê_φ = J_φ(-sin φ', cos φ', 0) and r' = (ρ cos φ', ρ sin φ', z)
    # (J × r')_z = J_φ(-sin φ') × (ρ sin φ') - J_φ(cos φ') × (-ρ cos φ') [typo guard... wait]
    # Actually: (A × B)_z = A_x B_y - A_y B_x
    # J × (-r') to get B in proper direction... let me use:
    # dB = (μ₀/4π) J dV × (origin - r') / |origin - r'|³
    # = (μ₀/4π) J dV × (-r') / |r'|³
    # B_z at origin = (μ₀/4π) ∫ (J × (-r'))_z / |r'|³ dV'
    # = (μ₀/4π) ∫ [J_y (-z) - J_z (-ρ sin φ') + ... ] / |r'|³ dV'
    # For J = J_φ(-sin φ', cos φ', 0):
    # (J × (-r'))_z = J_x(-r'_y) - J_y(-r'_x) = (-sin φ')(-ρ sin φ') - (cos φ')(-ρ cos φ')
    # Wait: (A×B)_z = A_x B_y - A_y B_x
    # A = J, B = -r' = (-ρ cos φ', -ρ sin φ', -z)
    # (J × (-r'))_z = J_x(-ρ sin φ') - J_y(-ρ cos φ')
    #               = (-sin φ')(-ρ sin φ') - (cos φ')(-ρ cos φ')
    #               = ρ sin²φ' + ρ cos²φ' = ρ

    # Therefore: B_z(0) = (μ₀/4π) ∫ J_eff(ρ) × ρ / |r'|³ dV'
    # where |r'|³ = (ρ² + z²)^{3/2}

    # G_V from flux method (Eq 5.22): G_V = Φ_p / (μ₀ V)
    # where Φ_p = ∫_pickup B_z dA

    # For a pickup loop at z=0 with radius R_pickup, covering area 0 to R_pickup in ρ:
    # Φ_p = ∫_0^{R_pickup} B_z(ρ_obs) 2π ρ_obs dρ_obs
    # But B_z is not uniform; we evaluate B_z at ρ_obs = 0 (center) as approximation

    # Use the flux method directly: compute B_z at origin
    # B_z(0) = (μ₀/4π) ∫ J_eff(ρ') ρ' / (ρ'² + z'²)^{3/2} dV'
    # J_eff = R_in/ρ' (normalized), dV' = ρ' dρ' dφ' dz'

    B_z_0 = 0.0
    for rho_v in rho_vals:
        J_eff = geom.R_in / rho_v  # Effective axion current density (normalized)
        for z_v in z_vals:
            r_mag3 = (rho_v**2 + z_v**2)**1.5
            # Integrand: J_eff × ρ' / r'^3, integrated over 2π azimuth
            B_z_0 += (mu_0 / (4.0 * np.pi)) * J_eff * rho_v / r_mag3 * rho_v * d_rho * d_z * 2.0 * np.pi

    # Flux on pickup (approximate as B_z_center × pickup_area)
    Phi_p = B_z_0 * pickup_area

    # G_V from flux method (Eq 5.22): G_V = Φ / (μ₀ V)
    G_V = Phi_p / (mu_0 * V)

    return G_V


def geometric_constant_gv_flux_method(
    geom: ToroidGeometry,
    Phi_p: float
) -> float:
    """Compute G_V using the flux-based method (Method 2, Eq 5.22).

    Given the simulated flux on the pickup loop Φ_p for a normalized effective
    axion current J_eff = R_in/ρ:

        G_V = Φ_p / (μ₀ V)                                     (Eq 5.22)

    This is the most physically reliable method (thesis Section 5.2.2, p.76).

    Parameters
    ----------
    geom : ToroidGeometry
        Toroid geometry (volume V is computed from R_in, R_out, height).
    Phi_p : float
        Simulated flux on pickup loop [Wb] for J_eff = R_in/ρ input current.

    Returns
    -------
    G_V : float
        Geometric coupling constant [dimensionless].

    References
    ----------
    Thesis Eq 5.22, p.76; Table 5.5, p.77.

    Examples
    --------
    From Table 5.5 (mid-winding volume, COMSOL):
    >>> geom = ToroidGeometry(R_in=0.03, R_out=0.06, height=0.12, B_max=1.0)
    >>> G_V = geometric_constant_gv_flux_method(geom, Phi_p=2.736e-11)
    >>> print(f"G_V = {G_V:.4f}")  # Expected ~0.017 (mid-winding, COMSOL volume)
    """
    V = np.pi * (geom.R_out**2 - geom.R_in**2) * geom.height
    return Phi_p / (mu_0 * V)


def pickup_inductance_estimate(
    R_pickup: float,
    wire_radius: float = 1e-3
) -> float:
    """Estimate the self-inductance of a circular pickup loop.

    Approximate formula for a single circular loop of wire:

        L ≈ μ₀ R_pickup (ln(8 R_pickup / r_wire) - 2)

    Reference: Neumann formula approximation for circular loop, e.g.,
    Lorenz & Wieman (1989); valid for R_pickup >> r_wire.

    Parameters
    ----------
    R_pickup : float
        Radius of pickup loop [m].
    wire_radius : float
        Radius of wire [m]. Default 1 mm.

    Returns
    -------
    L : float
        Self-inductance [H].
    """
    return mu_0 * R_pickup * (np.log(8.0 * R_pickup / wire_radius) - 2.0)


def frequency_to_omega(freq_hz: float) -> float:
    """Convert frequency [Hz] to angular frequency [rad/s]."""
    return 2.0 * np.pi * freq_hz


def gw_flux_spectrum(
    freqs: np.ndarray,
    h_plus: np.ndarray,
    h_cross: np.ndarray,
    theta_h: float,
    phi_h: float,
    pickup_type: str,
    r_pickup: float,
    geom: ToroidGeometry
) -> np.ndarray:
    """Compute GW-induced flux spectrum on a pickup loop for an array of frequencies.

    Vectorized version of the analytic flux formulas (Eqs 6.8, 6.9) for a
    frequency array, suitable for generating signal templates.

    Parameters
    ----------
    freqs : np.ndarray
        Frequency array [Hz].
    h_plus : np.ndarray
        h⁺ strain amplitude array (same length as freqs) [dimensionless].
    h_cross : np.ndarray
        h× strain amplitude array [dimensionless].
    theta_h : float
        GW polar angle [rad].
    phi_h : float
        GW azimuthal angle [rad].
    pickup_type : str
        'circular' (Eq 6.8) or 'figure8' (Eq 6.9).
    r_pickup : float
        Pickup loop radius [m].
    geom : ToroidGeometry
        Toroid geometry.

    Returns
    -------
    Phi : np.ndarray
        Complex flux spectrum [Wb]. Multiply by exp(-iωt) for time-domain.

    References
    ----------
    Thesis Eq 6.8 (circular, p.91), Eq 6.9 (figure-8, p.91).
    """
    omega = 2.0 * np.pi * freqs

    if pickup_type == 'circular':
        # Eq 6.8: only h× couples
        Phi = (1j / (16.0 * np.sqrt(2.0))) * \
              h_cross * omega**3 * geom.B_max * \
              np.pi * r_pickup**2 * geom.R_in * geom.a * (geom.a + 2.0 * geom.R_in) * \
              np.sin(theta_h)**2

    elif pickup_type == 'figure8':
        # Eq 6.9: couples to both h× and h⁺
        angular = h_cross * np.sin(phi_h) - h_plus * np.cos(theta_h) * np.cos(phi_h)
        Phi = (1j / (3.0 * np.sqrt(2.0))) * \
              omega**2 * geom.B_max * \
              r_pickup**3 * geom.R_in * np.log(1.0 + geom.a / geom.R_in) * \
              np.sin(theta_h)**2 * angular
    else:
        raise ValueError(f"Unknown pickup_type '{pickup_type}'. Use 'circular' or 'figure8'.")

    return Phi
