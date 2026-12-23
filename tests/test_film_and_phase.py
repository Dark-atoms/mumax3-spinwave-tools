import numpy as np
import pytest

import mx3sw


def test_film_dispersion_k0_limits():
    # at k = 0, both in-plane geometries give Kittel and "FV" gives the out-of-plane formula
    Ms, Aex, d = 800e3, 13e-12, 20e-9
    for geometry in ("BV", "DE"):
        assert mx3sw.film_dispersion(0, 0.05, Ms, Aex, d, geometry) == pytest.approx(
            mx3sw.kittel_inplane(0.05, Ms))
    fv = mx3sw.film_dispersion(0, 1.2, Ms, Aex, d, "FV")
    assert fv == pytest.approx(mx3sw.GAMMA / (2 * np.pi) * (1.2 - mx3sw.MU0 * Ms))


def test_film_dispersion_shapes():
    k = np.linspace(0, 5e6, 50)
    args = (k, 0.05, 800e3, 13e-12, 100e-9)
    assert (np.diff(mx3sw.film_dispersion(*args, "DE")) > 0).all()   # surface wave rises
    assert (np.diff(mx3sw.film_dispersion(*args, "BV")) < 0).all()   # backward wave falls
    assert mx3sw.film_dispersion(-3e6, *args[1:], "de") == mx3sw.film_dispersion(3e6, *args[1:], "DE")


def test_film_dispersion_exchange_limit():
    # short waves: exchange dispersion plus a dipolar shift of mu0 Ms / (2 k d)
    k, Ms, Aex, d = np.array([4e8, 5e8]), 800e3, 13e-12, 20e-9
    shift = mx3sw.GAMMA / (2 * np.pi) * mx3sw.MU0 * Ms / (2 * k * d)
    expected = mx3sw.exchange_dispersion(k, 0.1, Aex, Ms) + shift
    assert mx3sw.film_dispersion(k, 0.1, Ms, Aex, d, "BV") == pytest.approx(expected, rel=2e-4)


def test_film_dispersion_matches_damon_eshbach_for_thin_films():
    # Damon-Eshbach without exchange: w^2 = wH (wH + wM) + wM^2 / 4 (1 - exp(-2 k d))
    B, Ms, d = 0.05, 800e3, 10e-9
    k = np.linspace(1e5, 5e6, 20)   # k d <= 0.05; the two differ by about (k d)^2 / 12
    Bm = mx3sw.MU0 * Ms
    de = mx3sw.GAMMA / (2 * np.pi) * np.sqrt(B * (B + Bm) - Bm**2 / 4 * np.expm1(-2 * k * d))
    assert mx3sw.film_dispersion(k, B, Ms, 0, d, "DE") == pytest.approx(de, rel=2e-3)


def test_film_dispersion_anisotropy_and_stability():
    Ms, Aex, d = 1250e3, 3.5e-12, 1e-9
    assert np.isnan(mx3sw.film_dispersion(0, 0.1, Ms, Aex, d, "FV"))   # demag field wins
    Ku = 0.5 * Ms * (mx3sw.MU0 * Ms + 0.2)                             # 0.2 T net easy axis
    f = mx3sw.film_dispersion(0, 0.1, Ms, Aex, d, "FV", Ku=Ku)
    assert f == pytest.approx(mx3sw.GAMMA / (2 * np.pi) * 0.3)
    assert np.isnan(mx3sw.film_dispersion(0, 0.1, Ms, Aex, d, "BV", Ku=Ku))
    with pytest.raises(ValueError):
        mx3sw.film_dispersion(0, 0.1, Ms, Aex, d, "MSSW")
    with pytest.raises(ValueError):
        mx3sw.film_dispersion(0, 0.1, Ms, Aex, 0, "BV")


def test_phasor_uneven_times_and_offset():
    rng = np.random.default_rng(0)
    f = 5.3e9
    t = np.sort(rng.uniform(0, 3.4 / f, 60))          # uneven, not a whole number of periods
    signal = 0.7 + 0.02 * np.cos(2 * np.pi * f * t - 1.1)
    z = mx3sw.phasor(signal, t, f)
    assert isinstance(z, complex)
    assert abs(z) == pytest.approx(0.02)
    assert np.angle(z) == pytest.approx(1.1)


def test_phasor_rejects_bad_input():
    with pytest.raises(ValueError):
        mx3sw.phasor(np.zeros(5), np.arange(4.0), 1.0)
    with pytest.raises(ValueError):
        mx3sw.phasor(np.zeros(2), np.arange(2.0), 1.0)
    with pytest.raises(ValueError, match="cannot resolve"):
        mx3sw.phasor(np.zeros(20), np.arange(20) * 1e-9, 1e9)   # one sample per period


@pytest.mark.parametrize("direction", [1, -1])
def test_travelling_wave_from_phasor_map(direction):
    f, k, L = 7e9, direction * 2 * np.pi / 400e-9, 3e-6
    x, t = np.arange(300) * 10e-9, np.arange(80) * 9e-12
    decay = np.exp(-direction * x / L)
    m = 1e-3 * decay * np.cos(k * x - 2 * np.pi * f * t[:, None])
    z = mx3sw.phasor(m, t, f)
    assert z.shape == x.shape
    k_fit, L_fit = mx3sw.fit_travelling_wave(x, z)
    assert k_fit == pytest.approx(k, rel=1e-6)
    assert L_fit == pytest.approx(L, rel=1e-6)


def test_fit_travelling_wave_rejects_bad_input():
    with pytest.raises(ValueError):
        mx3sw.fit_travelling_wave(np.arange(5.0), np.ones(4))
    with pytest.raises(ValueError):
        mx3sw.fit_travelling_wave(np.arange(5.0), np.zeros(5))
