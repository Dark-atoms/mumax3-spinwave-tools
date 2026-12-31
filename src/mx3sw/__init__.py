"""mx3sw: small helpers for spin-wave analysis of MuMax3 simulations."""

from .io import read_ovf, read_ovf_cellsize, read_ovf_series, read_table
from .phase import fit_travelling_wave, phasor
from .plot import plot_dispersion
from .run import run_mumax3
from .spectrum import (dispersion_map, fft_spectrum, peak_frequency, resample_uniform,
                       wavelength_from_profile)
from .theory import (GAMMA, MU0, exchange_dispersion, film_dispersion, fit_kittel_ms,
                     kittel_inplane, kittel_outofplane)

__version__ = "0.6.0"

__all__ = [
    "read_ovf", "read_ovf_cellsize", "read_ovf_series", "read_table", "run_mumax3",
    "resample_uniform", "fft_spectrum", "peak_frequency", "dispersion_map", "plot_dispersion", "wavelength_from_profile",
    "phasor", "fit_travelling_wave",
    "kittel_inplane", "kittel_outofplane", "exchange_dispersion", "film_dispersion", "fit_kittel_ms", "GAMMA", "MU0",
]
