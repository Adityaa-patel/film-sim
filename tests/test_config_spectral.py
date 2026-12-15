"""Configuration, physical geometry and spectral-stack tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from film_sim import FilmFormat, SimulationConfig, SpectralConfig, get_stock
from film_sim.config import (
    BLUE_LONGER_CENTERS_RGB_NM,
    STANDARD_RECORD_CENTERS_RGB_NM,
    CrystalPopulation,
    LayerSpec,
)
from film_sim.scan import scanner_crosstalk_matrix
from film_sim.spectral import (
    build_spectral_model,
    dye_spectra,
    filter_transmission,
    wavelength_grid,
)


def test_35mm_pixel_pitch_and_geometry():
    fmt = FilmFormat()
    # 3:2 image fills the 36 x 24 mm frame.
    assert fmt.pixel_pitch_um(800, 1200) == pytest.approx(30.0)
    assert fmt.covered_mm(800, 1200) == pytest.approx((36.0, 24.0))
    # 4:3 fits inside the frame by height; no stretch or crop.
    pitch = fmt.pixel_pitch_um(900, 1200)
    assert pitch == pytest.approx(24.0 * 1000.0 / 900.0)
    w_mm, h_mm = fmt.covered_mm(900, 1200)
    assert h_mm == pytest.approx(24.0)
    assert w_mm == pytest.approx(32.0)
    assert w_mm <= 36.0 and h_mm <= 24.0


def test_invalid_configuration_is_rejected():
    with pytest.raises(ValueError):
        CrystalPopulation("bad", 0.0, 1.0, 0.5, 1.0, 3, 1.0, 1.0)
    with pytest.raises(ValueError):
        CrystalPopulation("bad", 1.0, 1.0, 0.5, 1.0, 0, 1.0, 1.0)
    pop = CrystalPopulation("p", 1.0, 0.8, 0.5, 1.0, 3, 1.0, 1.0)
    with pytest.raises(ValueError):
        # Layers must be yellow, magenta, cyan in that order.
        from film_sim.config import FilmStock

        FilmStock(
            "bad",
            "bad",
            400,
            (
                LayerSpec("cyan", 0, (pop,)),
                LayerSpec("magenta", 1, (pop,)),
                LayerSpec("yellow", 2, (pop,)),
            ),
        )
    stock = get_stock("generic400")
    with pytest.raises(ValueError):
        SimulationConfig(stock=stock, oversample=2)
    with pytest.raises(ValueError):
        SimulationConfig(stock=stock, oversample=9)
    with pytest.raises(ValueError):
        SimulationConfig(stock=stock, oversample=3.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SimulationConfig(stock=stock, oversample=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SimulationConfig(stock=stock, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SimulationConfig(stock=stock, exposure_stops=float("nan"))


def test_nonfinite_and_malformed_wavelength_configs_are_rejected():
    # NaN used to pass comparisons in the centre check and produce a silent
    # all-zero exposure plus NaN tokens in the manifest.
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            SpectralConfig(record_centers_nm=(650.0, 550.0, bad))
        with pytest.raises(ValueError):
            SpectralConfig().with_blue_wavelength(bad)
        with pytest.raises(ValueError):
            SpectralConfig(lambda_min_nm=bad)
        with pytest.raises(ValueError):
            SpectralConfig(lambda_max_nm=bad)
        with pytest.raises(ValueError):
            SpectralConfig(step_nm=bad)
    with pytest.raises(ValueError):
        SpectralConfig(record_fwhm_nm=(50.0, float("nan"), 55.0))

    # Grid construction is validated instead of failing later in linspace/diff.
    with pytest.raises(ValueError, match="at least two samples"):
        SpectralConfig(step_nm=1000.0)  # one sample -> IndexError before
    with pytest.raises(ValueError, match="integer multiple"):
        SpectralConfig(step_nm=11.0)  # used to produce a hidden 11.05 nm grid
    with pytest.raises(ValueError, match="too many samples"):
        SpectralConfig(lambda_min_nm=300.0, lambda_max_nm=700.0, step_nm=0.1)

    # Stock wavelengths must be finite as well.
    stock = get_stock("generic400")
    for field in (
        "filter_cutoff_nm",
        "filter_width_nm",
        "mask_cutoff_nm",
        "mask_width_nm",
    ):
        with pytest.raises(ValueError):
            replace(stock, **{field: float("nan")})
        with pytest.raises(ValueError):
            replace(stock, **{field: float("inf")})


def test_blue_longer_moves_blue_record_past_red():
    standard = SpectralConfig()
    blue_longer = standard.with_blue_longer()
    assert (
        standard.record_centers_nm
        == STANDARD_RECORD_CENTERS_RGB_NM
        == (650.0, 550.0, 450.0)
    )
    assert (
        blue_longer.record_centers_nm
        == BLUE_LONGER_CENTERS_RGB_NM
        == (650.0, 550.0, 700.0)
    )
    assert blue_longer.record_centers_nm[2] > blue_longer.record_centers_nm[0]
    # The integration grid covers the 3-sigma tails of the moved band.
    lam, _ = wavelength_grid(blue_longer)
    assert lam[0] == 360.0 and lam[-1] == 780.0
    sigma_b = 55.0 / (2.0 * (2.0 * np.log(2.0)) ** 0.5)
    assert blue_longer.record_centers_nm[2] + 3 * sigma_b <= 780.0
    assert blue_longer.record_centers_nm[2] - 3 * sigma_b >= 360.0


def test_band_profiles_are_normalised_and_layer_sensitisation_follows_its_record():
    stock = get_stock("generic400")
    cfg = SimulationConfig(stock=stock, spectral=SpectralConfig().with_blue_longer())
    model = build_spectral_model(stock, cfg.spectral)
    lam, weights = wavelength_grid(cfg.spectral)
    integrals = np.sum(model.band_profiles * weights[None, :], axis=1)
    assert np.allclose(integrals, 1.0)
    # Peak positions of the three layer profiles: blue layer follows B=700 nm,
    # green stays 550, red stays 650.
    peaks = lam[np.argmax(model.layer_profiles, axis=1)]
    assert peaks.tolist() == [700.0, 550.0, 650.0]
    assert np.all(model.optical_depth >= 0)


def test_standard_stack_has_clean_colour_separation():
    stock = get_stock("generic400")
    model = build_spectral_model(stock, SimulationConfig(stock=stock).spectral)
    d = model.direct_absorption  # rows Y,M,C; cols R,G,B
    # Each raw channel primarily exposes its own layer.
    assert np.argmax(d[:, 0]) == 2  # R -> cyan layer
    assert np.argmax(d[:, 1]) == 1  # G -> magenta layer
    assert np.argmax(d[:, 2]) == 0  # B -> yellow layer
    assert d[2, 0] > 0.55 and d[1, 1] > 0.5 and d[0, 2] > 0.55
    # Off-diagonal direct absorption is tiny in the standard stack.
    assert d[0, 0] < 1e-3 and d[2, 2] < 1e-3
    # Residual blue is absorbed by the yellow filter; almost none reaches red.
    assert d[2, 2] < 1e-3
    # Absorbed fractions cannot exceed the incident band flux.
    assert np.all(model.direct_absorption.sum(axis=0) <= 1.0)
    assert np.all(
        model.halation_absorption.sum(axis=0) <= model.base_reflected_fraction + 1e-12
    )
    # Blue light is strongly filtered; red is not.
    lam = model.lam_nm
    yf = filter_transmission(lam, stock)
    assert yf[np.argmin(abs(lam - 450))] < 0.02
    assert yf[np.argmin(abs(lam - 650))] > 0.95


def test_halation_comes_from_base_bounce_and_is_strongest_in_the_reds():
    stock = get_stock("generic400")
    model = build_spectral_model(stock, SimulationConfig(stock=stock).spectral)
    hal = model.halation_absorption  # incident channel -> layer absorbed after bounce
    # Red record (channel 0) is re-absorbed mostly in the bottom cyan layer.
    assert hal[2, 0] > 0.02
    assert hal[2, 0] > 10 * hal[1, 0]
    # Blue mostly fails to reach the base (small base_reflected_fraction).
    assert model.base_reflected_fraction[2] < 0.03 * model.base_reflected_fraction[0]
    # Halation is much weaker than direct exposure.
    assert hal[2, 0] < 0.1 * model.direct_absorption[2, 0]
    # A stronger anti-halation underlayer reduces the returned light exponentially.
    stronger = stock.__class__(
        **{**stock.__dict__, "anti_halation_od": stock.anti_halation_od + 1.0}
    )
    model2 = build_spectral_model(stronger, SimulationConfig(stock=stronger).spectral)
    assert np.allclose(model2.halation_absorption, model.halation_absorption / 10.0)
    assert np.allclose(model2.direct_absorption, model.direct_absorption)


def test_blue_longer_changes_transport_crosstalk_and_halation():
    stock = get_stock("generic400")
    std = build_spectral_model(stock, SimulationConfig(stock=stock).spectral)
    cfg = SimulationConfig(stock=stock, spectral=SpectralConfig().with_blue_longer())
    alt = build_spectral_model(stock, cfg.spectral)

    # Blue record @700 nm is no longer blocked by the yellow filter and is
    # absorbed by the red-sensitised (cyan-forming) layer as well as its own.
    assert alt.direct_absorption[2, 2] > 0.05
    assert alt.direct_absorption[0, 2] > 0.5
    # Red @650 nm now exposes the top blue-sensitised layer too.
    assert alt.direct_absorption[0, 0] > 0.15
    # The base sees the long "blue" photons, so blue-record halation becomes
    # comparable to (and broader than) red halation.
    assert alt.halation_absorption[0, 2] > 0.01
    assert alt.halation_absorption[2, 2] > 0.004
    assert alt.base_reflected_fraction[2] > 20 * std.base_reflected_fraction[2]
    assert alt.halation_sigma_per_channel_um[2] > alt.halation_sigma_per_channel_um[1]
    assert alt.band_effective_wavelength_nm[2] > 680.0
    assert alt.band_effective_wavelength_nm[0] < 660.0


def test_dyes_and_scanner_weights_are_physical():
    stock = get_stock("generic400")
    model = build_spectral_model(stock, SimulationConfig(stock=stock).spectral)
    lam = model.lam_nm
    y, m, c = dye_spectra(lam)
    # Yellow absorbs blue, magenta green, cyan red.
    assert lam[np.argmax(y)] == pytest.approx(445.0, abs=6.0)
    assert lam[np.argmax(m)] == pytest.approx(545.0, abs=6.0)
    assert lam[np.argmax(c)] == pytest.approx(678.0, abs=6.0)
    assert (
        np.max(y) == pytest.approx(1.0)
        and np.max(m) == pytest.approx(1.0)
        and np.max(c) == pytest.approx(1.0)
    )
    # Magenta and cyan have blue/green unwanted absorption, which is why the
    # scanner crosstalk matrix is not diagonal and the inverter must unmix it.
    assert m[np.argmin(abs(lam - 430))] > 0.2
    assert c[np.argmin(abs(lam - 540))] > 0.15
    integrals = np.sum(model.scanner_response * model.weights_nm[None, :], axis=1)
    assert np.allclose(integrals, 1.0)
    # Unwanted absorption shows up as off-diagonal scanner crosstalk.
    mtx = scanner_crosstalk_matrix(
        model, (0.0, 0.0, 0.0)
    )  # rows scanner R,G,B; columns dye Y,M,C
    assert mtx[2, 0] > 0.45  # blue scanner sees yellow
    assert mtx[1, 1] > 0.45  # green scanner sees magenta
    assert mtx[0, 2] > 0.35  # red scanner sees cyan
    assert mtx[2, 0] > mtx[2, 1] > mtx[2, 2]  # blue scanner crosstalk ordering
    assert mtx[0, 2] > 2.0 * mtx[0, 1]  # red scanner sees cyan more than magenta
    assert mtx[2, 0] > 2.0 * mtx[2, 1]  # blue scanner sees yellow more than magenta


def test_spectral_config_overrides_validate_grid_containment():
    cfg = SpectralConfig()
    assert cfg.with_blue_wavelength(680.0).record_centers_nm[2] == 680.0
    assert cfg.with_blue_wavelength(700.0).record_centers_nm[2] == 700.0
    # A band whose 3-sigma tails leave the integration grid is rejected instead
    # of being silently truncated (720 nm grid used to cut the 700 nm band).
    with pytest.raises(ValueError, match="outside"):
        cfg.with_blue_wavelength(755.0)
    with pytest.raises(ValueError, match="outside"):
        cfg.with_blue_wavelength(950.0)
    with pytest.raises(ValueError):
        cfg.with_centers((650.0, 550.0))  # type: ignore[arg-type]
    # Widening the grid makes previously rejected centres valid.
    wide = SpectralConfig(lambda_min_nm=340.0, lambda_max_nm=860.0)
    assert wide.with_blue_wavelength(755.0).record_centers_nm[2] == 755.0
