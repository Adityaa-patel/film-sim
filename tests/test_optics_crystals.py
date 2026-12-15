"""Physics tests for exposure optics, crystal statistics and dye clouds."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.stats import poisson

from film_sim import SimulationConfig, get_stock
from film_sim.crystals import (
    _develop_layer_micro,
    characteristic_curve,
    develop_layers,
    developability_probability,
    downsample_micro,
    expected_developed_density,
    expected_dye_density,
    expected_population_probabilities,
    mean_effective_hits,
    upsample_exposure,
)
from film_sim.optics import ExposureResult, compute_exposure, incident_photons
from film_sim.spectral import build_spectral_model

MODEL_CACHE = {}


def _model(stock, spectral=None):
    spectral = spectral or SimulationConfig(stock=stock).spectral
    key = (stock, spectral.record_centers_nm)
    if key not in MODEL_CACHE:
        MODEL_CACHE[key] = build_spectral_model(stock, spectral)
    return MODEL_CACHE[key]


def _uniform_exposures(h, w, photon_value=100.0):
    arr = np.full((3, h, w), photon_value, dtype=np.float64)
    return ExposureResult(
        direct=arr.copy(), halation=np.zeros_like(arr), total=arr.copy()
    )


# ---------------------------------------------------------------------------
# Optics
# ---------------------------------------------------------------------------


def test_incident_photons_scale_and_never_normalise_or_clip():
    stock = get_stock("generic400")
    cfg = SimulationConfig(stock=stock)
    rgb = np.array([[[0.18, 1.0, 25.0]]], dtype=np.float32)
    photons = incident_photons(rgb, cfg)
    k = 78.0 / 400.0 * 4090.0
    assert photons[0, 0, 2] == pytest.approx(25.0 * k)  # highlight not clipped
    assert photons[0, 0, 0] == pytest.approx(0.18 * k)
    # Exposure trim is an exact 2**stops multiplier.
    cfg_plus1 = replace(cfg, exposure_stops=1.0)
    assert np.allclose(incident_photons(rgb, cfg_plus1), 2.0 * photons)
    # Scaling the scene scales exposure linearly; no auto-exposure.
    assert np.allclose(incident_photons(rgb * 0.37, cfg), 0.37 * photons)
    with pytest.raises(ValueError):
        incident_photons(np.ones((2, 2, 3), dtype=np.uint8), cfg)
    with pytest.raises(ValueError):
        incident_photons(-np.ones((2, 2, 3), dtype=np.float32), cfg)
    bad = np.ones((2, 2, 3), dtype=np.float32)
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        incident_photons(bad, cfg)


def test_exposure_is_linear_and_sums_direct_plus_halation():
    stock = get_stock("generic400")
    cfg = SimulationConfig(stock=stock)
    pitch = 30.0
    model = _model(stock)
    rgb = np.full((24, 32, 3), 0.18, dtype=np.float32)
    inc = incident_photons(rgb, cfg)
    ex = compute_exposure(inc, model, cfg, pitch)
    assert ex.total.shape == (3, 24, 32)
    assert np.allclose(ex.total, ex.direct + ex.halation)
    assert np.all(ex.total >= 0)
    ex2 = compute_exposure(2.0 * inc, model, cfg, pitch)
    assert np.allclose(ex2.total, 2.0 * ex.total)
    # Uniform direct absorption equals the spectral coefficient summed over
    # all three exposing channels (matched band + tiny off-band leakage).
    for layer, channel in ((0, 2), (1, 1), (2, 0)):
        expected = (
            0.18
            * cfg.film_plane_photons_per_raw_unit
            * float(np.sum(model.direct_absorption[layer]))
        )
        assert ex.direct[layer, 5, 5] == pytest.approx(expected, rel=1e-5)
        assert model.direct_absorption[layer, channel] > 0.99 * np.sum(
            model.direct_absorption[layer]
        )


def test_halation_is_lateral_base_bounce_not_an_overlay():
    stock = get_stock("generic400")
    cfg = SimulationConfig(stock=stock)
    model = _model(stock)
    pitch = 30.0
    h = w = 81
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    cy, cx = h // 2, w // 2
    rgb[cy, cx, 0] = 800.0  # red-only point source
    inc = incident_photons(rgb, cfg)
    ex = compute_exposure(inc, model, cfg, pitch)

    # Red record exposes the bottom (cyan) layer directly at the source.
    assert ex.direct[2, cy, cx] > 0
    # Blue-layer off-band absorption is negligible (parts per million).
    assert ex.direct[0, cy, cx] < 1e-5 * ex.direct[2, cy, cx]
    # Halation appears metres... rather micrometres away: >1 pixel from source.
    halo = ex.halation[2]
    assert halo[cy, cx + 2] > 1e-6
    assert halo[cy, cx + 2] < halo[cy, cx]
    # It decays smoothly with distance (Gaussian base scatter).
    assert halo[cy, cx + 2] > halo[cy, cx + 5] > halo[cy, cx + 9]
    # The halo is red-light driven: the red layer receives it; blue gets none.
    assert ex.halation[2].sum() > 1000 * max(ex.halation[0].sum(), 1e-30)
    # Red-record return light is re-absorbed overwhelmingly by the red layer,
    # not by the green or blue layers above it.
    assert ex.halation[1].sum() < 0.01 * ex.halation[2].sum()

    # Anti-halation attenuation is exponential in OD: +2 OD -> 1/100 return.
    stock_ah = replace(stock, anti_halation_od=stock.anti_halation_od + 2.0)
    ex_ah = compute_exposure(inc, _model(stock_ah), cfg, pitch)
    assert np.allclose(ex_ah.halation, ex.halation / 100.0)
    assert np.allclose(ex_ah.direct, ex.direct)

    # A base with zero reflectance cannot produce halation at all.
    stock_black = replace(stock, base_reflectance_rgb=(0.0, 0.0, 0.0))
    ex_black = compute_exposure(inc, _model(stock_black), cfg, pitch)
    assert np.all(ex_black.halation == 0)


def test_blue_longer_creates_blue_halation():
    stock = get_stock("generic400")
    h = w = 65
    pitch = 30.0
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[h // 2, w // 2, 2] = 800.0  # blue-only point
    std_cfg = SimulationConfig(stock=stock)
    alt_cfg = replace(std_cfg, spectral=std_cfg.spectral.with_blue_longer())
    std_model = _model(stock, std_cfg.spectral)
    alt_model = _model(stock, alt_cfg.spectral)
    ex_std = compute_exposure(incident_photons(rgb, std_cfg), std_model, std_cfg, pitch)
    ex_alt = compute_exposure(incident_photons(rgb, alt_cfg), alt_model, alt_cfg, pitch)
    # Standard film: blue light is absorbed by its own layer or the yellow
    # filter; almost none reaches the base, so there is no measurable halo.
    assert ex_std.halation[2].sum() < 0.02 * ex_alt.halation[2].sum()
    assert ex_std.halation.sum() < 0.01 * ex_alt.halation.sum()
    # Long-wavelength "blue" now reaches the base and returns into the top
    # blue-sensitised layer (and the bottom red-sensitised layer, via crosstalk).
    assert ex_alt.halation[0].sum() > 0
    assert ex_alt.halation[2].sum() > 0
    assert ex_alt.halation[0, h // 2, w // 2 + 2] > 0


# ---------------------------------------------------------------------------
# Crystals
# ---------------------------------------------------------------------------


def test_developability_is_poisson_multi_hit():
    lam = np.array([0.0, 0.2, 1.5, 4.0, 12.0, 40.0])
    for m in (1, 2, 3, 5):
        p = developability_probability(lam, m, 0.0)
        expected = poisson.sf(m - 1, lam)
        assert np.allclose(p, expected, atol=1e-12)
    assert developability_probability(0.0, 3, 0.0) == 0.0
    assert developability_probability(0.0, 3, 0.002) == pytest.approx(0.002)
    assert np.all(np.diff(developability_probability(lam, 3, 0.002)) >= 0)


def test_mean_hits_uses_cross_section_absorption_share_and_sensitivity():
    stock = get_stock("generic400")
    layer = stock.layers[0]
    e = 100.0
    tau = layer.total_peak_cross_section_per_um2
    for k, pop in enumerate(layer.populations):
        expected = pop.sensitivity * e * pop.peak_absorption_cross_section_um2 / tau
        assert mean_effective_hits(e, layer, k) == pytest.approx(expected)
    # Fraction of absorbed photons hitting each population follows N_k sigma_k.
    shares = [layer.absorption_share(k) for k in range(len(layer.populations))]
    assert sum(shares) == pytest.approx(1.0)
    # Each coarse crystal has a much larger cross-section than a fine crystal,
    # even though the numerous fine crystals collectively absorb more photons.
    assert (
        layer.populations[0].peak_absorption_cross_section_um2
        > 4 * layer.populations[2].peak_absorption_cross_section_um2
    )
    assert shares[2] > shares[0]


def test_characteristic_curve_is_monotonic_and_calibrated():
    expected_ranges = {
        "generic400": ((0.055, 0.17), (0.60, 0.85), (2.25, 2.60)),
        "remjetfree800": ((0.065, 0.20), (0.63, 0.90), (2.25, 2.60)),
        "finegrain100": ((0.055, 0.17), (0.60, 0.82), (2.20, 2.50)),
    }
    raw_points = np.array([0.01026, 0.18, 0.36, 0.72, 1.44, 2.88, 5.76, 20.0])
    for name, ranges in expected_ranges.items():
        stock = get_stock(name)
        model = _model(stock)
        layer_idx = 0  # blue-sensitive layer, exposed by channel 2 (B)
        a = model.direct_absorption[layer_idx, 2]
        fog = float(expected_dye_density(0.0, stock, layer_idx))
        e_abs = raw_points * (78.0 / stock.iso * 4090.0) * a
        curve = characteristic_curve(stock, e_abs, layer_idx)
        above_fog = curve["dye_density"] - fog
        assert np.all(np.diff(curve["dye_density"]) >= -1e-12)
        assert np.all(np.diff(curve["developed_fraction"]) >= -1e-12)
        assert np.all(
            (curve["population_probabilities"] >= stock.fog_fraction - 1e-15)
            & (curve["population_probabilities"] <= 1.0)
        )
        lo, hi = ranges[0]
        assert lo <= above_fog[0] <= hi, (name, "speed point", above_fog[0])
        lo, hi = ranges[1]
        assert lo <= above_fog[1] <= hi, (name, "mid-grey", above_fog[1])
        dmax = float(expected_dye_density(1e6, stock, layer_idx))
        lo, hi = ranges[2]
        assert lo <= dmax <= hi, (name, "Dmax", dmax)
        # Shoulder: +4 stops from mid-grey adds much less density than +2 stops.
        assert above_fog[-1] > above_fog[-2] > above_fog[-3]
        # At the speed point only the fast population is meaningfully active.
        p_speed = curve["population_probabilities"][:, 0]
        assert p_speed[0] > 5 * p_speed[1]
        # High exposure eventually develops almost every crystal.
        assert np.all(curve["population_probabilities"][:, -1] > 0.9)


def test_expected_density_helpers_are_consistent():
    stock = get_stock("generic400")
    e = np.array([0.0, 5.0, 50.0, 500.0])
    p = expected_population_probabilities(e, stock, 1)
    assert p.shape == (3, 4)
    dens = expected_developed_density(e, stock, 1)
    layer = stock.layers[1]
    manual = sum(
        pop.areal_density_per_um2 * p[k] for k, pop in enumerate(layer.populations)
    )
    assert np.allclose(dens, manual)
    dye = expected_dye_density(e, stock, 1)
    assert np.allclose(
        dye,
        sum(
            pop.areal_density_per_um2 * p[k] * pop.dye_yield_um2
            for k, pop in enumerate(layer.populations)
        )
        / np.log(10),
    )


def test_upsample_and_downsample_preserve_mean_and_shape():
    rng = np.random.default_rng(3)
    field = rng.random((11, 17)).astype(np.float32)
    for os_factor in (1, 2, 3, 4, 5):
        up = upsample_exposure(field, os_factor)
        assert up.shape == (11 * os_factor, 17 * os_factor)
        down = downsample_micro(up, os_factor)
        assert down.shape == field.shape
        # Bilinear resampling and block averaging conserve the field mean.
        assert down.mean() == pytest.approx(field.mean(), rel=1e-5)


def test_microcell_development_matches_expected_curve_and_has_counting_noise():
    stock = get_stock("generic400")
    rng = np.random.default_rng(123)
    h = w = 48
    area = 16.0  # 4 um x 4 um microcells
    e_abs = np.full((h, w), 100.0, dtype=np.float32)
    dye, dev, stats = _develop_layer_micro(e_abs, stock, 0, area, 4.0, rng)

    expected_d = float(expected_dye_density(100.0, stock, 0))
    expected_dev = float(expected_developed_density(100.0, stock, 0))
    # Mean over a finite lattice agrees with the homogeneous characteristic curve.
    assert np.mean(dye) == pytest.approx(expected_d, rel=0.03)
    assert np.mean(dev) == pytest.approx(expected_dev, rel=0.03)
    # Density is not a smooth function: there is crystal counting noise.
    rel_std_dye = float(np.std(dye) / np.mean(dye))
    rel_std_dev = float(np.std(dev) / np.mean(dev))
    assert rel_std_dye > 0.02
    assert rel_std_dev > 0.02
    # Expected and realised crystal counts agree within counting error.
    assert stats["realized_developed_fraction"] == pytest.approx(
        stats["expected_developed_fraction"], rel=0.03
    )

    # Dye-cloud diffusion conserves total dye density (within reflect-border error).
    assert np.sum(dye) == pytest.approx(expected_d * h * w, rel=0.03)


def test_fog_develops_crystals_with_no_exposure_and_is_stochastic():
    stock = get_stock("generic400")
    e_abs = np.zeros((64, 64), dtype=np.float32)
    dye, dev, stats = _develop_layer_micro(
        e_abs, stock, 0, 9.0, 3.0, np.random.default_rng(7)
    )
    # No photons: only spontaneous fog crystals develop, but they are real.
    assert np.mean(dev) > 0
    assert np.std(dev) > 0
    assert stats["crystal_populations"][0]["mean_effective_hits"] == 0.0
    fog_density = float(expected_dye_density(0.0, stock, 0))
    assert np.mean(dye) == pytest.approx(fog_density, rel=0.25)
    assert np.any(dev > 0)


def test_granularity_comes_from_finite_crystals():
    stock = get_stock("generic400")
    # Reduce every crystal density by 10x (leaving the exposure and dye yield
    # unchanged): counting noise per unit area must grow roughly sqrt(10).
    low_layers = tuple(
        replace(
            layer,
            populations=tuple(
                replace(p, areal_density_per_um2=p.areal_density_per_um2 / 10.0)
                for p in layer.populations
            ),
        )
        for layer in stock.layers
    )
    low_stock = replace(stock, layers=low_layers)  # type: ignore[arg-type]
    e_abs = np.full((80, 80), 600.0, dtype=np.float32)  # push high exposure so p ~ 1
    dye_n, dev_n, _ = _develop_layer_micro(
        e_abs, stock, 0, 16.0, 4.0, np.random.default_rng(11)
    )
    dye_l, dev_l, _ = _develop_layer_micro(
        e_abs, low_stock, 0, 16.0, 4.0, np.random.default_rng(11)
    )
    rel_n = np.std(dev_n) / np.mean(dev_n)
    rel_l = np.std(dev_l) / np.mean(dev_l)
    assert rel_l > 2.0 * rel_n
    # Both remain unbiased for their own expected density.
    assert np.mean(dye_n) == pytest.approx(
        float(expected_dye_density(600.0, stock, 0)), rel=0.04
    )
    assert np.mean(dye_l) == pytest.approx(
        float(expected_dye_density(600.0, low_stock, 0)), rel=0.12
    )


def test_dye_cloud_diffusion_blurs_edges_and_conserves_density():
    stock = get_stock("generic400")
    layer = stock.layers[0]
    soft_pops = tuple(
        replace(p, cloud_sigma_um=p.cloud_sigma_um * 4.0 + 2.0)
        for p in layer.populations
    )
    soft_stock = replace(
        stock,
        layers=(
            replace(layer, populations=soft_pops),
            stock.layers[1],
            stock.layers[2],
        ),
    )
    e_abs = np.zeros((40, 40), dtype=np.float32)
    e_abs[:, :20] = 300.0
    hard, _, _ = _develop_layer_micro(
        e_abs, stock, 0, 9.0, 3.0, np.random.default_rng(5)
    )
    soft, _, _ = _develop_layer_micro(
        e_abs, soft_stock, 0, 9.0, 3.0, np.random.default_rng(5)
    )
    assert np.sum(hard) == pytest.approx(np.sum(soft), rel=0.02)
    # A soft cloud lowers the step contrast between the two halves.
    contrast_hard = abs(np.mean(hard[:, :16]) - np.mean(hard[:, 24:]))
    contrast_soft = abs(np.mean(soft[:, :16]) - np.mean(soft[:, 24:]))
    assert contrast_soft < contrast_hard
    assert contrast_soft > 0


def test_develop_layers_seed_and_shapes():
    stock = get_stock("generic400")
    cfg = SimulationConfig(stock=stock, oversample=3, seed=42)
    exposures = _uniform_exposures(16, 20)
    r1 = develop_layers(exposures, stock, cfg, 25.0, np.random.default_rng(42))
    r2 = develop_layers(exposures, stock, cfg, 25.0, np.random.default_rng(42))
    r3 = develop_layers(exposures, stock, cfg, 25.0, np.random.default_rng(43))
    assert r1.dye_density.shape == (16, 20, 3)
    assert r1.dye_density.dtype == np.float32
    assert np.array_equal(r1.dye_density, r2.dye_density)
    assert not np.array_equal(r1.dye_density, r3.dye_density)
    assert np.all(r1.dye_density >= 0) and np.all(r1.developed_crystals_per_um2 >= 0)
    assert r1.stats["microcell_pitch_um"] == pytest.approx(25.0 / 3.0)
    assert r1.stats["microcell_area_um2"] == pytest.approx((25.0 / 3.0) ** 2)
    for layer_stats in r1.stats["layers"].values():
        assert layer_stats["mean_dye_density"] > 0
