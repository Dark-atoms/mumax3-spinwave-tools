"""Analytical formulas for checking simulations against theory."""

from __future__ import annotations

import numpy as np

__all__ = ["MU0", "GAMMA", "kittel_inplane", "kittel_outofplane", "exchange_dispersion",
           "film_dispersion", "fit_kittel_ms"]

MU0 = 4e-7 * np.pi  # vacuum permeability (T m / A)
GAMMA = 1.7595e11   # electron gyromagnetic ratio (rad / s / T), MuMax3 default


def kittel_inplane(B, Ms: float, gamma: float = GAMMA):
    """Kittel FMR frequency (Hz) of a thin film magnetised in-plane.

    f = gamma / (2 pi) * sqrt(B (B + mu0 Ms)),  B in tesla, Ms in A/m.
    """
    B = np.asarray(B, dtype=float)
    return gamma / (2 * np.pi) * np.sqrt(B * (B + MU0 * Ms))


def kittel_outofplane(B, Ms: float, Ku: float = 0.0, gamma: float = GAMMA):
    """Out-of-plane Kittel FMR frequency (Hz) of a thin film.

    f = gamma / (2 pi) * (B - mu0 Ms + 2 Ku / Ms), where B is in tesla,
    Ms is in A/m, and Ku is the uniaxial anisotropy density (J/m^3) for a
    perpendicular easy axis. Returns ``nan`` below the out-of-plane stability
    threshold and zero at the threshold.
    """
    B = np.asarray(B, dtype=float)
    effective_field = B - (MU0 * Ms - 2 * Ku / Ms)
    return gamma / (2 * np.pi) * np.where(effective_field >= 0, effective_field, np.nan)


def exchange_dispersion(k, B: float, Aex: float, Ms: float, gamma: float = GAMMA):
    """Exchange spin-wave dispersion (Hz), dipolar terms neglected.

    f(k) = gamma / (2 pi) * (B + 2 Aex k^2 / Ms),  k in rad/m.
    """
    k = np.asarray(k, dtype=float)
    return gamma / (2 * np.pi) * (B + 2 * Aex * k**2 / Ms)


def film_dispersion(k, B: float, Ms: float, Aex: float, thickness: float, geometry: str,
                    Ku: float = 0.0, gamma: float = GAMMA):
    """Lowest spin-wave mode (Hz) of a thin film, with dipolar and exchange terms.

    Kalinikos-Slavin formula for a uniform mode across the thickness and
    unpinned surfaces (J. Phys. C 19, 7013 (1986)).

    Parameters
    ----------
    k : array-like
        In-plane wave number in rad/m. The sign does not matter.
    B : float
        Applied field in tesla, along the magnetisation.
    Ms, Aex : float
        Saturation magnetisation (A/m) and exchange stiffness (J/m).
    thickness : float
        Film thickness in m.
    geometry : {"BV", "DE", "FV"}
        Direction of the magnetisation M:
        "BV" (backward volume): in the plane, along k.
        "DE" (Damon-Eshbach, surface wave): in the plane, across k.
        "FV" (forward volume): out of the plane.
    Ku : float
        Uniaxial anisotropy (J/m^3) with an out-of-plane easy axis.

    Returns
    -------
    ndarray
        Frequency for each k; ``nan`` where M is not stable in that direction.

    Notes
    -----
    The film is infinite, so a narrow waveguide or strip will differ from it.
    """
    k = np.abs(np.asarray(k, dtype=float))
    if not thickness > 0:
        raise ValueError("thickness must be positive")
    x = k * thickness
    safe = np.where(x > 0, x, 1.0)
    P = np.where(x > 0, 1 + np.expm1(-safe) / safe, 0.0)   # 0 at k = 0, 1 for short waves
    Bm, Ba = MU0 * Ms, 2 * Ku / Ms
    B_ex = B + 2 * Aex * k**2 / Ms

    # effective fields that act on the two precession directions
    geometry = geometry.upper()
    if geometry == "BV":
        b1, b2 = B_ex, B_ex + Bm * (1 - P) - Ba
    elif geometry == "DE":
        b1, b2 = B_ex + Bm * P, B_ex + Bm * (1 - P) - Ba
    elif geometry == "FV":
        b1 = B_ex - Bm + Ba
        b2 = b1 + Bm * P
    else:
        raise ValueError("geometry must be 'BV', 'DE' or 'FV'")
    stable = (b1 >= 0) & (b2 >= 0)
    return gamma / (2 * np.pi) * np.sqrt(np.where(stable, b1 * b2, np.nan))


def fit_kittel_ms(B, f, gamma: float = GAMMA, Ms_guess: float = 8e5):
    """Fit Ms (A/m) to simulated FMR frequencies with the in-plane Kittel formula.

    Returns ``(Ms, Ms_std)``.
    """
    from scipy.optimize import curve_fit

    B = np.asarray(B, dtype=float)
    f = np.asarray(f, dtype=float)
    popt, pcov = curve_fit(lambda b, ms: kittel_inplane(b, ms, gamma), B, f, p0=[Ms_guess])
    return float(popt[0]), float(np.sqrt(pcov[0, 0]))
