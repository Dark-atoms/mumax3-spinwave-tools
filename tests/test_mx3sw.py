import numpy as np
import pytest

import mx3sw


def _write_ovf2(path, arr, mode="text", desc=()):
    """Write a (3, nz, ny, nx) array as a minimal OVF 2.0 file."""
    dim, nz, ny, nx = arr.shape
    header = (
        "# OOMMF OVF 2.0\n# Segment count: 1\n# Begin: Segment\n# Begin: Header\n"
        f"# valuedim: {dim}\n# xnodes: {nx}\n# ynodes: {ny}\n# znodes: {nz}\n"
        + "".join(f"# Desc: {line}\n" for line in desc)
        + "# End: Header\n"
    )
    flat = arr.transpose(1, 2, 3, 0).reshape(-1, dim)
    with open(path, "wb") as f:
        f.write(header.encode())
        if mode == "text":
            f.write(b"# Begin: Data Text\n")
            for row in flat:
                f.write((" ".join(f"{v:.9g}" for v in row) + "\n").encode())
            f.write(b"# End: Data Text\n")
        else:
            size = 4 if mode == "b4" else 8
            check = 1234567.0 if size == 4 else 123456789012345.0
            dt = np.dtype(f"<f{size}")
            f.write(f"# Begin: Data Binary {size}\n".encode())
            f.write(np.array([check], dtype=dt).tobytes())
            f.write(flat.astype(dt).tobytes())
            f.write(f"\n# End: Data Binary {size}\n".encode())
        f.write(b"# End: Segment\n")


@pytest.mark.parametrize("mode", ["text", "b4", "b8"])
def test_read_ovf_roundtrip(tmp_path, mode):
    rng = np.random.default_rng(0)
    arr = rng.normal(size=(3, 2, 4, 5)).astype(np.float32).astype(float)
    p = tmp_path / f"m_{mode}.ovf"
    _write_ovf2(p, arr, mode)
    out = mx3sw.read_ovf(p)
    assert out.shape == arr.shape
    assert np.allclose(out, arr, atol=1e-6)


def test_read_ovf_text_truncated(tmp_path):
    arr = np.ones((3, 1, 2, 2))
    p = tmp_path / "m_short.ovf"
    _write_ovf2(p, arr, "text")
    lines = p.read_bytes().splitlines(keepends=True)
    del lines[-4]  # drop one data row
    p.write_bytes(b"".join(lines))
    with pytest.raises(ValueError, match="Expected 12 values"):
        mx3sw.read_ovf(p)


def test_read_ovf_series(tmp_path):
    for i in range(3):
        _write_ovf2(tmp_path / f"m{i:06d}.ovf", np.full((3, 1, 2, 2), float(i)))
    files, stack = mx3sw.read_ovf_series(tmp_path)
    assert len(files) == 3 and stack.shape == (3, 3, 1, 2, 2)
    assert stack[2].max() == 2.0


def test_read_table(tmp_path):
    p = tmp_path / "table.txt"
    p.write_text("# t (s)\tmx ()\tm.region4x ()\tB_exty (T)\n0\t0.1\t0.2\t0.1\n1e-11\t0.3\t0.4\t0.1\n")
    t = mx3sw.read_table(p)
    assert list(t.columns) == ["t", "mx", "m.region4x", "B_exty"]
    assert t["mx"].iloc[1] == pytest.approx(0.3)


def test_peak_frequency():
    dt = 25e-12
    t = np.arange(4000) * dt
    sig = np.sin(2 * np.pi * 7.5e9 * t) + 0.2 * np.sin(2 * np.pi * 3e9 * t)
    assert mx3sw.peak_frequency(sig, dt) == pytest.approx(7.5e9, rel=0.01)


def test_peak_frequency_rejects_a_signal_without_a_peak():
    with pytest.raises(ValueError, match="No signal in the requested frequency range"):
        mx3sw.peak_frequency([0.0, 1.0], dt=1e-11)  # two samples: the Hann window is zero
    with pytest.raises(ValueError, match="No signal in the requested frequency range"):
        mx3sw.peak_frequency(np.ones(32), dt=25e-12)  # constant signal


@pytest.mark.parametrize("n", [1000, 2000])
@pytest.mark.parametrize("value", [0.1, -0.7, 0.123456])
def test_peak_frequency_rejects_constants_with_an_inexact_mean(value, n):
    signal = np.full(n, value)
    with pytest.raises(ValueError, match="No signal in the requested frequency range"):
        mx3sw.peak_frequency(signal, dt=25e-12)
    with pytest.raises(ValueError, match="No signal in the requested frequency range"):
        mx3sw.peak_frequency(signal, times=np.arange(n) * 25e-12)


def test_peak_frequency_finds_a_weak_peak_on_a_large_offset():
    t = np.arange(2000) * 25e-12
    signal = 0.9 + 1e-9 * np.sin(2 * np.pi * 5e9 * t)
    assert mx3sw.peak_frequency(signal, dt=25e-12) == pytest.approx(5e9, rel=0.01)


def test_peak_frequency_rejects_nan():
    with pytest.raises(ValueError, match="NaN"):
        mx3sw.peak_frequency([0.1, np.nan, 0.3, 0.2], dt=25e-12)


def test_peak_frequency_uneven_times():
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(20e-12, 30e-12, 800))
    sig = np.sin(2 * np.pi * 9.25e9 * t)
    assert mx3sw.peak_frequency(sig, times=t) == pytest.approx(9.25e9, rel=0.01)


@pytest.mark.parametrize(("options", "expected"), [([], 9.25e9), (["--column", "mx"], 5.5e9)])
def test_peak_cli_with_uneven_times(tmp_path, capsys, options, expected):
    from mx3sw.cli import main

    t = np.cumsum(np.random.default_rng(1).uniform(20e-12, 30e-12, 800))
    path = tmp_path / "table with spaces.txt"
    np.savetxt(
        path,
        np.column_stack((t, np.sin(2 * np.pi * 5.5e9 * t), np.sin(2 * np.pi * 9.25e9 * t))),
        delimiter="\t",
        header="t (s)\tmx ()\tmy ()",
    )

    assert main(["peak", str(path), *options]) == 0

    value, unit = capsys.readouterr().out.split()
    assert float(value) == pytest.approx(expected, rel=0.01)
    assert unit == "Hz"


def test_peak_cli_frequency_range_picks_the_weaker_peak(tmp_path, capsys):
    from mx3sw.cli import main

    dt = 25e-12
    t = np.arange(4000) * dt
    path = tmp_path / "table.txt"
    np.savetxt(path, np.column_stack((t, np.sin(2 * np.pi * 7.5e9 * t) + 0.2 * np.sin(2 * np.pi * 3e9 * t))),
               delimiter="\t", header="t (s)\tmy ()")

    assert main(["peak", str(path), "--fmin", "2e9", "--fmax", "4e9"]) == 0

    value, unit = capsys.readouterr().out.split()
    assert float(value) == pytest.approx(3e9, rel=0.01)
    assert unit == "Hz"


@pytest.mark.parametrize(("header", "missing"), [("x ()\tmy ()", "t"), ("t (s)\tmx ()", "my")])
def test_peak_cli_reports_missing_column(tmp_path, capsys, header, missing):
    from mx3sw.cli import main

    path = tmp_path / "table.txt"
    path.write_text(f"# {header}\n0\t0.1\n1e-11\t0.2\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(["peak", str(path)])

    result = capsys.readouterr()
    assert exc.value.code == 2
    assert f"missing column {missing!r}" in result.err
    assert "available:" in result.err
    for column in header.split("\t"):
        assert column.split()[0] in result.err
    assert not result.out


@pytest.mark.parametrize("n", [0, 1])
def test_resample_uniform_needs_two_samples(n):
    with pytest.raises(ValueError, match=f"at least 2 time samples, got {n}"):
        mx3sw.resample_uniform(np.zeros(n), np.zeros(n))


def test_peak_cli_reports_single_row_table(tmp_path, capsys):
    from mx3sw.cli import main

    path = tmp_path / "table.txt"
    path.write_text("# t (s)\tmy ()\n0\t0.1\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        main(["peak", str(path)])

    result = capsys.readouterr()
    assert exc.value.code == 2
    assert "at least 2 time samples, got 1" in result.err
    assert not result.out


def test_dispersion_map_finds_wave():
    dt, dx = 25e-12, 10e-9
    t = np.arange(512)[:, None] * dt
    x = np.arange(256)[None, :] * dx
    k0, f0 = 2 * np.pi / (16 * dx), 5e9
    m = np.cos(k0 * x - 2 * np.pi * f0 * t)
    k, f, P = mx3sw.dispersion_map(m, dt, dx)
    i, j = np.unravel_index(np.argmax(P), P.shape)
    assert abs(abs(f[i]) - f0) / f0 < 0.02
    assert abs(abs(k[j]) - k0) / k0 < 0.02


def test_dispersion_map_sign_convention():
    # a wave travelling in +x must appear at k > 0 and f > 0
    dt, dx = 25e-12, 10e-9
    t = np.arange(256)[:, None] * dt
    x = np.arange(128)[None, :] * dx
    m = np.cos(2 * np.pi / (16 * dx) * x - 2 * np.pi * 5e9 * t)
    k, f, P = mx3sw.dispersion_map(m, dt, dx)
    assert np.all(np.diff(f) > 0)
    # real signals also have the mirror peak at (-k, -f); look at the k > 0 half
    Pk = P[:, k > 0]
    i, j = np.unravel_index(np.argmax(Pk), Pk.shape)
    assert f[i] > 0
    assert Pk[f < 0].max() < 1e-6 * Pk.max()


def test_wavelength_from_profile():
    x = np.linspace(0, 10e-6, 2001)
    assert mx3sw.wavelength_from_profile(x, np.cos(2 * np.pi * x / 1.5e-6)) == pytest.approx(1.5e-6, rel=0.01)


@pytest.mark.parametrize("noise", [0.01, 0.03])
def test_wavelength_from_noisy_profile(noise):
    x = np.arange(1000) * 5e-9
    profile = np.cos(2 * np.pi * x / 400e-9)
    profile += noise * np.random.default_rng(0).normal(size=x.size)
    assert mx3sw.wavelength_from_profile(x, profile) == pytest.approx(400e-9, rel=0.01)


def test_wavelength_prominence_fraction():
    x = np.arange(7)
    profile = [0, 10, 0, 0.5, 0, 10, 0]
    assert mx3sw.wavelength_from_profile(x, profile) == 4
    assert mx3sw.wavelength_from_profile(x, profile, prominence_fraction=0.04) == 2
    assert mx3sw.wavelength_from_profile(x, profile, prominence_fraction=0) == 2
    assert mx3sw.wavelength_from_profile(x, profile, 1, prominence_fraction=0) == 4


def test_wavelength_with_missing_sample():
    profile = [0, 1, 0, np.nan, 0, 1, 0]
    assert mx3sw.wavelength_from_profile(np.arange(len(profile)), profile) == 4


@pytest.mark.parametrize("fraction", [-0.1, 1.1, np.nan])
def test_wavelength_invalid_prominence_fraction(fraction):
    with pytest.raises(ValueError, match="prominence_fraction"):
        mx3sw.wavelength_from_profile([0, 1, 2], [0, 1, 0], prominence_fraction=fraction)


@pytest.mark.parametrize("profile", [[], [1, 1, 1], [0, 1, 0]])
def test_wavelength_without_two_peaks(profile):
    assert np.isnan(mx3sw.wavelength_from_profile(np.arange(len(profile)), profile))


def test_kittel_fit_recovers_ms():
    B = np.linspace(0.01, 0.15, 15)
    f = mx3sw.kittel_inplane(B, 8e5)
    ms, _ = mx3sw.fit_kittel_ms(B, f, Ms_guess=5e5)
    assert ms == pytest.approx(8e5, rel=1e-4)


def test_kittel_outofplane_scalar_array_and_stability():
    Ms = 8e5
    Ku = 2.5e4
    gamma = 1.7e11
    threshold = mx3sw.MU0 * Ms - 2 * Ku / Ms

    stable = mx3sw.kittel_outofplane(threshold + 0.2, Ms, Ku=Ku, gamma=gamma)
    assert np.isscalar(stable)
    assert stable == pytest.approx(gamma / (2 * np.pi) * 0.2)

    fields = np.array([threshold + 0.2, threshold, threshold - 0.2])
    frequencies = mx3sw.kittel_outofplane(fields, Ms, Ku=Ku, gamma=gamma)
    assert frequencies.shape == fields.shape
    assert frequencies[0] == pytest.approx(stable)
    assert frequencies[1] == pytest.approx(0.0)
    assert np.isnan(frequencies[2])
    assert "kittel_outofplane" in mx3sw.__all__


def test_kittel_outofplane_matches_forward_volume_at_zero_wavevector():
    Ms = 8e5
    B = mx3sw.MU0 * Ms + 0.2
    kittel = mx3sw.kittel_outofplane(B, Ms)
    forward_volume = mx3sw.film_dispersion(0, B, Ms, 1.3e-11, 80e-9, "FV")
    assert kittel == pytest.approx(mx3sw.GAMMA / (2 * np.pi) * 0.2)
    assert kittel == pytest.approx(forward_volume)


def test_exchange_dispersion_k0_is_larmor():
    assert mx3sw.exchange_dispersion(0.0, 0.1, 13e-12, 8e5) == pytest.approx(mx3sw.GAMMA * 0.1 / (2 * np.pi))


@pytest.mark.parametrize("mode", ["text", "b4", "b8"])
@pytest.mark.parametrize("time", [0.0, 1.25e-12, 2.5])
def test_read_ovf_returns_time_without_changing_data(tmp_path, mode, time):
    path = tmp_path / "m.ovf"
    data = np.arange(12.0).reshape(3, 1, 2, 2)
    _write_ovf2(path, data, mode, desc=[
        "unrelated description", f"Total simulation time: {time} s", "another description",
    ])
    frame, seconds = mx3sw.read_ovf(path, return_times=True)
    np.testing.assert_allclose(frame, data)
    assert seconds == time
    np.testing.assert_array_equal(mx3sw.read_ovf(path), frame)


@pytest.mark.parametrize("desc", [
    (), ("unrelated",), ("Total simulation time:",),
    ("Total simulation time: unknown s",), ("Total simulation time: inf s",),
])
def test_unavailable_time_is_nan_not_a_fabricated_zero(tmp_path, desc):
    path = tmp_path / "m.ovf"
    _write_ovf2(path, np.ones((3, 1, 1, 1)), desc=desc)
    frame, seconds = mx3sw.read_ovf(path, return_times=True)
    assert np.isnan(seconds)
    np.testing.assert_array_equal(frame, mx3sw.read_ovf(path))


def test_series_times_follow_retained_frames_in_filename_order(tmp_path):
    for name, shape, desc in [
        ("m003.ovf", (3, 1, 1, 1), ("Total simulation time: 3e-9 s",)),
        ("m001.ovf", (3, 1, 1, 2), ("Total simulation time: 1e-9 s",)),
        ("m000.ovf", (3, 1, 1, 1), ("Total simulation time: 0 s",)),
        ("m002.ovf", (3, 1, 1, 1), ()),
    ]:
        _write_ovf2(tmp_path / name, np.ones(shape), desc=desc)
    with pytest.warns(UserWarning, match="skipping m001.ovf"):
        files, frames, times = mx3sw.read_ovf_series(tmp_path, return_times=True)
    assert [f.name for f in files] == ["m000.ovf", "m002.ovf", "m003.ovf"]
    np.testing.assert_allclose(times, [0.0, np.nan, 3e-9], equal_nan=True)
    assert times.shape == (frames.shape[0],)
    with pytest.warns(UserWarning, match="skipping m001.ovf"):
        old_files, old_frames = mx3sw.read_ovf_series(tmp_path)
    assert old_files == files
    np.testing.assert_array_equal(old_frames, frames)


@pytest.mark.parametrize("version", ["OVF 2.0", "OVF 1.0"])
def test_read_ovf_cellsize(tmp_path, version):
    path = tmp_path / "m.ovf"
    path.write_text(
        f"# OOMMF {version}\n# Segment count: 1\n# Begin: Segment\n# Begin: Header\n"
        "# xnodes: 2\n# ynodes: 1\n# znodes: 1\n"
        "# xstepsize: 5e-9\n# ystepsize: 4e-9\n# zstepsize: 3e-9\n"
        "# End: Header\n# Begin: Data Text\nnot numbers\n",
        encoding="utf-8",
    )
    assert mx3sw.read_ovf_cellsize(path) == pytest.approx((5e-9, 4e-9, 3e-9))


def test_read_ovf_cellsize_needs_the_header_stepsizes(tmp_path):
    path = tmp_path / "m.ovf"
    path.write_text(
        "# OOMMF OVF 2.0\n# Begin: Header\n# xnodes: 2\n# End: Header\n# Begin: Data Text\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="xstepsize"):
        mx3sw.read_ovf_cellsize(path)


def test_legacy_ovf1_time_description(tmp_path):
    path = tmp_path / "m.ovf"
    data = np.ones((3, 1, 1, 1))
    _write_ovf2(path, data, desc=["Time (s): 2e-9"])
    path.write_bytes(path.read_bytes().replace(b"OVF 2.0", b"OVF 1.0"))
    frame, seconds = mx3sw.read_ovf(path, return_times=True)
    np.testing.assert_array_equal(frame, data)
    assert seconds == 2e-9


# --- plot_dispersion ---------------------------------------------------------

def _wave_map():
    dt, dx, f0, k0 = 25e-12, 10e-9, 8e9, 2 * np.pi / 200e-9
    t = np.arange(256)[:, None] * dt
    x = np.arange(128)[None, :] * dx
    return mx3sw.dispersion_map(np.cos(k0 * x - 2 * np.pi * f0 * t), dt=dt, dx=dx), (k0, f0)


def test_plot_dispersion_draws_map_and_theory():
    plt = pytest.importorskip("matplotlib.pyplot")
    (k, f, power), (k0, f0) = _wave_map()
    ax = mx3sw.plot_dispersion(k, f, power, kmax=60e6, fmax=20e9,
                               theory=lambda kk: np.full_like(kk, f0))
    try:
        mesh = ax.collections[0]
        assert mesh.get_array().max() == pytest.approx(0.0)      # log of normalised power
        assert ax.get_xlim() == pytest.approx((-60, 60))         # rad/um
        assert ax.get_ylim() == pytest.approx((0, 20))           # GHz
        line = ax.lines[0]
        assert np.allclose(line.get_ydata(), f0 * 1e-9)
        assert ax.get_xlabel() == "k (rad/µm)" and ax.get_ylabel() == "f (GHz)"
    finally:
        plt.close(ax.figure)


def test_plot_dispersion_linear_scale_and_units():
    plt = pytest.importorskip("matplotlib.pyplot")
    (k, f, power), _ = _wave_map()
    fig, ax = plt.subplots()
    try:
        out = mx3sw.plot_dispersion(k, f, power, ax=ax, log=False, k_unit="rad/m",
                                    f_unit="Hz", colorbar=False)
        assert out is ax
        assert ax.collections[0].get_array().max() == pytest.approx(1.0)
        assert len(fig.axes) == 1                                # no colour bar added
    finally:
        plt.close(fig)


def test_plot_dispersion_rejects_bad_input():
    pytest.importorskip("matplotlib")
    (k, f, power), _ = _wave_map()
    with pytest.raises(ValueError, match="shape"):
        mx3sw.plot_dispersion(k, f, power.T)
    with pytest.raises(ValueError, match="k_unit"):
        mx3sw.plot_dispersion(k, f, power, k_unit="1/m")


def test_run_mumax3_relative_workdir(tmp_path, monkeypatch):
    import sys
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    # Run the generated file as Python to exercise path resolution without MuMax3.
    script = (
        "from pathlib import Path\n"
        "out = Path('sample.out')\n"
        "out.mkdir()\n"
        "out.joinpath('table.txt').write_text('# t (s)\\tmx ()\\n0\\t0.25\\n')\n"
    )
    table, outdir = mx3sw.run_mumax3(script, "sample", workdir="runs", mumax3=sys.executable)
    assert outdir == Path("runs/sample.out")
    assert table["mx"].iloc[0] == pytest.approx(0.25)


@pytest.mark.parametrize("workdir", [".", "runs"])
def test_run_mumax3_name_with_subfolder(tmp_path, monkeypatch, workdir):
    import sys

    monkeypatch.chdir(tmp_path)
    (tmp_path / workdir / "sweep").mkdir(parents=True)
    table, outdir = mx3sw.run_mumax3("print('ok')", "sweep/b10mT", workdir=workdir, mumax3=sys.executable)
    assert table is None
    assert (tmp_path / workdir / "sweep" / "b10mT.mx3").exists()
