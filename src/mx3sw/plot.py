"""Plotting helpers (need matplotlib: ``pip install mx3sw[plot]``)."""

import numpy as np

_K_UNITS = {"rad/m": 1.0, "rad/um": 1e-6, "rad/nm": 1e-9}
_F_UNITS = {"Hz": 1.0, "MHz": 1e-6, "GHz": 1e-9}


def plot_dispersion(k, f, power, ax=None, *, log=True, k_unit="rad/um", f_unit="GHz",
                    kmax=None, fmax=None, floor=1e-6, theory=None, cmap="inferno",
                    colorbar=True):
    """Plot a dispersion map returned by :func:`mx3sw.dispersion_map`.

    Parameters
    ----------
    k, f, power :
        Output of ``dispersion_map``: k in rad/m, f in Hz, power with shape
        ``(len(f), len(k))``.
    ax : matplotlib Axes, optional
        Axes to draw on; a new figure is created when omitted.
    log : bool
        Show ``log10`` of the power normalised to its maximum. Weak branches are
        usually invisible on a linear scale.
    k_unit, f_unit : str
        Axis units: ``"rad/m"``, ``"rad/um"`` or ``"rad/nm"`` for k and
        ``"Hz"``, ``"MHz"`` or ``"GHz"`` for f.
    kmax, fmax : float, optional
        Axis limits in SI units (rad/m and Hz). ``kmax`` gives a symmetric
        range ``[-kmax, kmax]``; ``fmax`` gives ``[0, fmax]``.
    floor : float
        Relative power below which a log plot is clipped (default 1e-6, i.e.
        six decades).
    theory : callable, optional
        ``f = theory(k)`` with k in rad/m and f in Hz, for example
        ``lambda k: mx3sw.exchange_dispersion(k, B, Aex, Ms)``. Drawn as a
        dashed line over the map.
    cmap : str
        Matplotlib colour map.
    colorbar : bool
        Add a colour bar.

    Returns
    -------
    matplotlib.axes.Axes
    """
    import matplotlib.pyplot as plt

    if k_unit not in _K_UNITS:
        raise ValueError(f"k_unit must be one of {sorted(_K_UNITS)}, got {k_unit!r}")
    if f_unit not in _F_UNITS:
        raise ValueError(f"f_unit must be one of {sorted(_F_UNITS)}, got {f_unit!r}")

    k = np.asarray(k, dtype=float)
    f = np.asarray(f, dtype=float)
    power = np.asarray(power, dtype=float)
    if power.shape != (f.size, k.size):
        raise ValueError(f"power has shape {power.shape}, expected (len(f), len(k)) = "
                         f"({f.size}, {k.size})")

    ks, fs = _K_UNITS[k_unit], _F_UNITS[f_unit]
    data = power / power.max() if power.max() > 0 else power
    if log:
        data = np.log10(np.clip(data, floor, None))

    if ax is None:
        _, ax = plt.subplots()
    mesh = ax.pcolormesh(k * ks, f * fs, data, shading="nearest", cmap=cmap)
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label="log$_{10}$ power (norm.)" if log else "power (norm.)")

    if theory is not None:
        kk = np.linspace(k.min(), k.max(), 400)
        ax.plot(kk * ks, np.asarray(theory(kk), dtype=float) * fs, "w--", lw=1, label="theory")
        ax.legend(loc="upper right")

    if kmax is not None:
        ax.set_xlim(-kmax * ks, kmax * ks)
    if fmax is not None:
        ax.set_ylim(0, fmax * fs)
    ax.set_xlabel(f"k ({k_unit.replace('um', 'µm')})")
    ax.set_ylabel(f"f ({f_unit})")
    return ax
