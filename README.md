# mx3sw: spin-wave tools for MuMax3

[![tests](https://github.com/Dark-atoms/mumax3-spinwave-tools/actions/workflows/tests.yml/badge.svg)](https://github.com/Dark-atoms/mumax3-spinwave-tools/actions/workflows/tests.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24375849.svg)](https://doi.org/10.5281/zenodo.24375849)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/pyproject.toml)
[![Version](https://img.shields.io/badge/version-0.6.0-informational.svg)](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/CITATION.cff)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/Dark-atoms/mumax3-spinwave-tools.svg)](https://github.com/Dark-atoms/mumax3-spinwave-tools/commits)

Small, tested Python helpers for the analysis steps that come up in almost every
[MuMax3](https://mumax.github.io/) spin-wave simulation:

- **Read output**: `table.txt` → pandas DataFrame, and OVF files (2.0 text / binary 4 / binary 8, OVF 1.0) → NumPy, without needing `mumax3-convert`
- **Spectra**: windowed FFT of a time signal and its peak frequency (FMR, mode frequencies), with resampling for the uneven save times of `table.txt`
- **Dispersion**: 2D FFT of m(t, x) → f(k) map, and `plot_dispersion` to draw it on a log scale with an optional theory curve
- **Wavelength**: from peak spacing along a spin-wave profile
- **Theory checks**: in-plane and out-of-plane Kittel formulas, exchange dispersion, Kittel fit for Msat
- **Run**: write a script, run MuMax3, get the table back

The OVF reader gives arrays shaped `(component, z, y, x)`, the same layout as `mumax3-convert -numpy`.

<p align="center">
  <img src="https://github.com/user-attachments/assets/085c6c98-6958-4821-9a9e-569456c5c6ae" alt="Spin-wave dispersion map from a MuMax3 simulation" width="520">
  <br>
  <em>Example: Damon–Eshbach dispersion f(k) of a 1 µm Permalloy waveguide at 50 mT, from a 2D FFT of m<sub>y</sub>(t, y) in MuMax3 output, the kind of map the dispersion helpers produce.</em>
</p>

## Contents

- [Install](#install)
- [Quick start](#quick-start)
- [API overview](#api-overview)
- [Examples](#examples)
- [Tests](#tests)
- [Formulas](#formulas)
- [Related projects](#related-projects)
- [How to cite](#how-to-cite)
- [Contributing](#contributing)
- [License](#license)

## Install

**Requirements:** Python 3.9+, with NumPy, SciPy and pandas (installed automatically). Matplotlib is optional, for plotting.

```bash
pip install mx3sw                 # or, with plotting: pip install "mx3sw[plot]"
```

To run the examples, or to change the code and run its tests, install from a copy of the repository instead:

```bash
git clone https://github.com/Dark-atoms/mumax3-spinwave-tools
cd mumax3-spinwave-tools
pip install -e ".[plot,test]"
```

| Extra | Adds | Needed for |
|---|---|---|
| `plot` | matplotlib | `plot_dispersion` |
| `test` | pytest | running the test suite |

Analysis functions work on any machine. Running simulations (`run_mumax3`, the examples) needs MuMax3 and an NVIDIA GPU.

## Quick start

To print the peak frequency in Hz from a saved table:

```bash
mx3sw peak sim.out/table.txt --column my
```

The default signal column is `my`. The command uses the `t` column to
account for uneven save times, just like the Python example below.
`--fmin` and `--fmax` (in Hz) restrict the search to a frequency range:

```bash
mx3sw peak sim.out/table.txt --column my --fmin 2e9 --fmax 4e9
```

```python
import numpy as np
import mx3sw

# FMR frequency from the average magnetisation
table = mx3sw.read_table("sim.out/table.txt")
# pass the time column: rows are resampled to an even grid first,
# because MuMax3's adaptive solver saves at slightly uneven times
print(mx3sw.peak_frequency(table["mx"], times=table["t"]) / 1e9, "GHz")

# Dispersion map from saved snapshots
files, m = mx3sw.read_ovf_series("sim.out", "m*.ovf")   # (time, 3, z, y, x)
mx_line = m[:, 0, 0, m.shape[3] // 2, :]                # m_x along the centre line
k, f, power = mx3sw.dispersion_map(mx_line, dt=25e-12, dx=10e-9)

# Plot it (needs matplotlib), with an optional theory curve on top
ax = mx3sw.plot_dispersion(k, f, power, kmax=150e6, fmax=20e9)
```

For a run driven at one frequency, get the wavelength and decay length from the
phase and amplitude along the waveguide:

```python
files, m, t = mx3sw.read_ovf_series("cw.out", return_times=True)
steady = t > 10e-9                                      # skip the start-up transient
line = m[steady, 0, 0, m.shape[3] // 2, :]              # m_x along the centre line
z = mx3sw.phasor(line, t[steady], freq=9e9)             # abs(z), np.angle(z)
x = np.arange(z.size) * 10e-9
part = slice(300, 900)                                  # away from the antenna and the ends
k, decay_length = mx3sw.fit_travelling_wave(x[part], z[part])
print(2 * np.pi / abs(k) * 1e9, "nm")
```

To read the actual saved simulation times, use
`files, m, times = mx3sw.read_ovf_series("sim.out", return_times=True)`.
`times` is a one-dimensional array in seconds, in the same filename order as
`files` and aligned with the retained frames when a shape mismatch is skipped.
Missing, malformed or non-finite time metadata gives `numpy.nan`, not an inferred
time. For one file, `m, time = mx3sw.read_ovf("m000000.ovf", return_times=True)`
reads its `Total simulation time` description (or OVF 1.0's `Time (s)`).
Calls without `return_times=True` keep their original return values.

## API overview

Everything is importable from the top-level `mx3sw` package.

| Module | Function | Purpose |
|---|---|---|
| `io` | `read_table(path)` | MuMax3 `table.txt` → pandas DataFrame |
| `io` | `read_ovf(path, return_times=False)` | One OVF file → array `(component, z, y, x)` |
| `io` | `read_ovf_series(folder, pattern="m*.ovf", return_times=False)` | A series of OVF files → array `(time, component, z, y, x)` |
| `io` | `read_ovf_cellsize(path)` | OVF header → cell size `(dx, dy, dz)` in metres |
| `spectrum` | `fft_spectrum(signal, dt, window="hann")` | Windowed FFT of a time signal |
| `spectrum` | `peak_frequency(signal, dt=None, fmin=0, fmax=None, times=...)` | Frequency of the strongest peak |
| `spectrum` | `resample_uniform(times, signal)` | Resample unevenly saved data onto an even time grid |
| `spectrum` | `dispersion_map(m_tx, dt, dx)` | 2D FFT of m(t, x) → `k`, `f`, power |
| `spectrum` | `wavelength_from_profile(x, profile)` | Wavelength from peak spacing |
| `phase` | `phasor(signal, times, freq)` | Amplitude and phase at the drive frequency, for one signal or a whole map |
| `phase` | `fit_travelling_wave(x, z)` | Wave number and decay length from a phasor profile |
| `plot` | `plot_dispersion(k, f, power, ...)` | Log-scale f(k) map, with optional theory curve |
| `theory` | `kittel_inplane(B, Ms)` | In-plane thin-film Kittel frequency |
| `theory` | `kittel_outofplane(B, Ms, Ku=0, gamma=GAMMA)` | Out-of-plane thin-film Kittel frequency, `nan` below the stability threshold |
| `theory` | `exchange_dispersion(k, B, Aex, Ms)` | Exchange spin-wave dispersion |
| `theory` | `film_dispersion(k, B, Ms, Aex, thickness, geometry, Ku=0)` | Thin-film dispersion with dipolar terms: backward volume, Damon-Eshbach or forward volume |
| `theory` | `fit_kittel_ms(B, f)` | Fit Msat from an f(B) sweep |
| `run` | `run_mumax3(script, name, workdir=".")` | Write a `.mx3` script, run MuMax3, return the table |

Constants `GAMMA` and `MU0` are also exported. See the docstrings for full signatures.

## Examples

Both figures below come from [`examples/tutorial.ipynb`](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/examples/tutorial.ipynb), which runs in seconds on synthetic data (no MuMax3 or GPU needed).

![FMR peak: fixed dt vs. resampled times](https://raw.githubusercontent.com/Dark-atoms/mumax3-spinwave-tools/main/docs/images/fmr_spectrum.svg)

*Left as is, the uneven save times in `table.txt` move the FMR peak by about 8% here; `times=` recovers the true frequency.*

![Dispersion from the 2D FFT vs. exchange theory](https://raw.githubusercontent.com/Dark-atoms/mumax3-spinwave-tools/main/docs/images/dispersion.svg)

*The 2D FFT ridge of m(t, x) follows the analytical exchange dispersion. A wave travelling in +x appears at k > 0, f > 0.*

![Thin-film dispersion of a 100 nm YIG film in three geometries](https://raw.githubusercontent.com/Dark-atoms/mumax3-spinwave-tools/main/docs/images/film_modes.svg)

*From `examples/03_film_modes.py`: the direction of the magnetisation changes the dispersion, and the exchange-only curve misses this at long wavelengths.*

| Script | What it shows |
|---|---|
| `examples/tutorial.ipynb` | Step-by-step: FMR frequency from `table.txt`, dispersion from m(t, x) |
| `examples/kittel_fit.ipynb` | FMR field sweep to Msat, on tables from a single-spin model (no MuMax3 or GPU needed) |
| `examples/01_permalloy_dispersion.py` | Sinc-pulse excitation in a Permalloy waveguide, f(k) map vs. exchange theory |
| `examples/02_kittel_sweep.py` | FMR frequency vs. bias field, Kittel fit recovers Msat |
| `examples/03_film_modes.py` | Backward-volume, Damon-Eshbach and forward-volume dispersion of a YIG film (no MuMax3 or GPU needed) |

## Tests

```bash
pytest
```

The tests use synthetic data (OVF round-trips, known sine waves, known Kittel curves), so they run without MuMax3. The OVF reader was also checked against `mumax3-convert -numpy` output from a real simulation.

## Formulas

- Kittel (in-plane thin film): f = γ/2π · √(B (B + μ₀Mₛ))
- Kittel (out-of-plane thin film) gives f = γ/2π · (B − μ₀Mₛ + 2Kᵤ/Mₛ). The frequency is zero at the stability threshold and `nan` below it.
- Exchange dispersion: f = γ/2π · (B + 2A_ex k² / Mₛ)

- Thin film with dipolar terms (`film_dispersion`): f = γ/2π · √(b₁ b₂), with Bₖ = B + 2A_ex k² / Mₛ and P = 1 − (1 − e^(−kd)) / (kd). The table assumes `Ku=0`.

| Geometry | Magnetisation | b₁ | b₂ |
|---|---|---|---|
| `"BV"` backward volume | in plane, along k | Bₖ | Bₖ + μ₀Mₛ (1 − P) |
| `"DE"` Damon-Eshbach | in plane, across k | Bₖ + μ₀Mₛ P | Bₖ + μ₀Mₛ (1 − P) |
| `"FV"` forward volume | out of plane | Bₖ − μ₀Mₛ | b₁ + μ₀Mₛ P |

At k = 0 in the forward-volume geometry, P = 0 and both effective fields reduce to B − μ₀Mₛ + 2Kᵤ/Mₛ, giving the out-of-plane Kittel formula.

Dipolar contributions are not included in `exchange_dispersion`; use it as a guide for short wavelengths. `film_dispersion` is the lowest mode of an infinite film (B. A. Kalinikos and A. N. Slavin, [J. Phys. C 19, 7013 (1986)](https://doi.org/10.1088/0022-3719/19/35/014)). A narrow strip will differ, because its edges change the internal field.

## Related projects

mx3sw has a small, dependency-free OVF reader so it works on its own, but its focus is the spin-wave analysis. For more complete file I/O and wider workflows, see:

- [pyovf](https://pypi.org/project/pyovf/): fast reading and writing of OVF files
- [ubermag](https://ubermag.github.io/): full micromagnetic workflow in Python, including a MuMax3 calculator (mumax3c)
- [mx3import](https://github.com/AbsoluteVacuum/mumax-utilities/blob/main/python/mx3import.py) by [AbsoluteVacuum](https://github.com/AbsoluteVacuum): single-file MuMax3 importer with partial, parallel and `.tar` loading

## How to cite

If you use mx3sw in work that leads to a publication, please cite it.
GitHub's **"Cite this repository"** button (right sidebar) gives APA and BibTeX from [`CITATION.cff`](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/CITATION.cff), or use:

```bibtex
@software{mandal_mx3sw_2026,
  author  = {Mandal, Subhrojyoti},
  title   = {mx3sw: spin-wave analysis tools for MuMax3},
  version = {0.6.0},
  year    = {2026},
  doi     = {10.5281/zenodo.24375849},
  url     = {https://github.com/Dark-atoms/mumax3-spinwave-tools},
  license = {MIT}
}
```

If you copy or adapt the code, the MIT license requires keeping the copyright notice in [LICENSE](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/LICENSE).

## Contributing

Issues and pull requests are welcome, especially other analysis steps you repeat in your own MuMax3 work.
See [CONTRIBUTING.md](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/CONTRIBUTING.md) for how to report a problem, set up a development install and open a pull request. In short:

1. Fork the repo and create a branch.
2. Add a test for new behaviour in `tests/test_mx3sw.py`.
3. Run `python -m pytest` and open a pull request describing the change.

Thanks to [jwalith4418-Mj](https://github.com/jwalith4418-Mj) for adding OVF simulation-time support (#3), to [Eljees](https://github.com/Eljees) for the `mx3sw peak` command (#7), to [zawarudo-coder](https://github.com/zawarudo-coder) for its `--fmin` and `--fmax` options and clearer warnings and errors (#12, #13, #14, #26) and for reading the OVF cell size (#28), to [ramlokesh05](https://github.com/ramlokesh05) for testing Python 3.9 and the plotting code on every change (#16), to [Navinkumar2001](https://github.com/Navinkumar2001) for making `run_mumax3` work with relative folders (#25), to [piyushkumarr16](https://github.com/piyushkumarr16) for finding the wavelength of noisy profiles (#27), and to [SatyaA27](https://github.com/SatyaA27) for the out-of-plane Kittel formula (#29).

## License

MIT. See [LICENSE](https://github.com/Dark-atoms/mumax3-spinwave-tools/blob/main/LICENSE).
