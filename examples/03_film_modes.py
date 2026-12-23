"""Backward-volume, Damon-Eshbach and forward-volume waves in a YIG film.

Compares the full thin-film dispersion with the exchange-only formula, and
prints the wavelength each mode has at a chosen drive frequency.
Needs matplotlib, but no MuMax3 or GPU.
"""
import matplotlib.pyplot as plt
import numpy as np

import mx3sw

Ms, Aex, thickness, B = 140e3, 3.5e-12, 100e-9, 0.3   # YIG, 100 nm, 300 mT
k = np.linspace(0, 60e6, 1200)

modes = [("DE", "Damon-Eshbach", "#0072B2", 0),
         ("BV", "Backward volume", "#C04F00", 5),   # last number: label shift in points
         ("FV", "Forward volume", "#007A5A", 0)]

fig, ax = plt.subplots(figsize=(6.4, 4), layout="constrained")
for geometry, name, color, shift in modes:
    f = mx3sw.film_dispersion(k, B, Ms, Aex, thickness, geometry)
    ax.plot(k / 1e6, f / 1e9, color=color, lw=2)
    ax.annotate(name, (k[-1] / 1e6, f[-1] / 1e9), xytext=(6, shift),
                textcoords="offset points", color=color, va="center")
    print(f"{name}: lowest frequency {f.min() / 1e9:.2f} GHz")
f = mx3sw.exchange_dispersion(k, B, Aex, Ms)
ax.plot(k / 1e6, f / 1e9, "--", color="0.45", lw=1.5)
ax.annotate("Exchange only", (k[-1] / 1e6, f[-1] / 1e9), xytext=(6, -7),
            textcoords="offset points", color="0.35", va="center")

# wavelength to expect at one drive frequency (Damon-Eshbach rises steadily with k)
f_drive = 12e9
f = mx3sw.film_dispersion(k, B, Ms, Aex, thickness, "DE")
k_drive = np.interp(f_drive, f, k)
print(f"Damon-Eshbach wavelength at {f_drive / 1e9:g} GHz: {2 * np.pi / k_drive * 1e9:.0f} nm")

ax.set(xlabel="Wave number k (rad/µm)", ylabel="Frequency (GHz)", xlim=(0, 60), ylim=(0, None))
ax.set_title("100 nm YIG film at 300 mT", loc="left")
ax.spines[["top", "right"]].set_visible(False)
fig.savefig("film_modes.svg")
