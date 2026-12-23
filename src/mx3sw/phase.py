"""Amplitude, phase, wave number and decay length at one drive frequency."""
import numpy as np

__all__ = ["phasor", "fit_travelling_wave"]


def phasor(signal, times, freq: float):
    """Amplitude and phase of a signal at one known frequency.

    Fits ``offset + Re[z exp(-2 pi i freq t)]`` by least squares. It uses the
    true sample times, so uneven ``table.txt`` rows and records that do not
    hold a whole number of periods are fine. Leave out the start-up transient.

    Parameters
    ----------
    signal : array (n_time, ...)
        One signal, or a whole map such as ``m[:, 0, 0]`` from
        :func:`mx3sw.read_ovf_series`. Time is the first axis.
    times : array (n_time,)
        Sample times in seconds.
    freq : float
        Drive frequency in Hz.

    Returns
    -------
    complex or ndarray of complex, shape ``signal.shape[1:]``
        ``abs(z)`` is the amplitude and ``np.angle(z)`` the phase in rad. For a
        wave travelling in +x the phase grows along x.
    """
    times = np.asarray(times, dtype=float)
    signal = np.asarray(signal, dtype=float)
    if times.ndim != 1 or signal.shape[:1] != times.shape:
        raise ValueError("times must be 1D and match the first axis of signal")
    if times.size < 3:
        raise ValueError(f"Need at least 3 time samples, got {times.size}")
    arg = 2 * np.pi * freq * times
    basis = np.column_stack([np.cos(arg), np.sin(arg), np.ones_like(arg)])
    fit, _, rank, _ = np.linalg.lstsq(basis, signal.reshape(times.size, -1), rcond=1e-6)
    if rank < 3:
        raise ValueError("The sample times cannot resolve this frequency: "
                         "save more often, or not at a multiple of half a period")
    z = (fit[0] + 1j * fit[1]).reshape(signal.shape[1:])
    return complex(z) if z.ndim == 0 else z


def fit_travelling_wave(x, z):
    """Wave number and decay length of a travelling wave from its phasor profile.

    Fits ``z = z0 exp(i k x - x / L)`` to the output of :func:`phasor` along a
    line. Choose a stretch with one wave only: reflections and interference
    make the amplitude ripple and spoil the decay length.

    Parameters
    ----------
    x : array (n,)
        Positions in m, in increasing order, with at least two points per wavelength.
    z : array (n,) of complex
        Phasor at each position.

    Returns
    -------
    k : float
        Wave number in rad/m, positive for a wave travelling in +x.
        The wavelength is ``2 * np.pi / abs(k)``.
    decay_length : float
        Distance in m over which the amplitude falls by a factor e, along the
        direction of travel. ``inf`` or negative if the wave does not decay.
    """
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=complex)
    if x.ndim != 1 or x.shape != z.shape or x.size < 3:
        raise ValueError("x and z must be 1D, of equal length, with at least 3 points")
    weight = np.abs(z)
    if not weight.all():
        raise ValueError("The phasor is zero at some positions")
    k = np.polyfit(x, np.unwrap(np.angle(z)), 1, w=weight)[0]
    rate = -np.polyfit(x, np.log(weight), 1, w=weight)[0] * np.sign(k)
    return float(k), float(1 / rate) if rate != 0 else float("inf")
