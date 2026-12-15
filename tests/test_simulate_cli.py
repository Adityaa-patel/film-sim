"""End-to-end simulation, physical-look emergence and CLI tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from film_sim import FilmFormat, SimulationConfig, get_stock, simulate
from film_sim.cli import main
from film_sim.stocks import GENERIC_400, REMJETFREE_800

# A 3.6 x 2.4 mm crop of the 36 x 24 mm frame keeps the same 30 um pitch at
# 120 x 80 pixels, so halation radii are resolved in fast tests.
CROP_30UM = FilmFormat(
    name="35mm-3.6x2.4mm-crop", image_width_mm=3.6, image_height_mm=2.4
)


def _cfg(stock=None, **overrides):
    stock = stock or GENERIC_400
    options = {"stock": stock, "oversample": 3, "seed": 0, "format": CROP_30UM}
    options.update(overrides)
    return SimulationConfig(**options)  # type: ignore[arg-type]


def test_geometry_is_reported_as_35mm():
    cfg = _cfg(format=FilmFormat(), oversample=3)
    rgb = np.full((40, 60, 3), 0.18, dtype=np.float32)
    res = simulate(rgb, cfg)
    geo = res.manifest["geometry"]
    assert geo["format"] == "35mm"
    assert geo["image_area_mm"] == [36.0, 24.0]
    # 60 px across 36 mm -> 600 um per pixel; 40 px * 600 um = 24 mm.
    assert res.pixel_pitch_um == pytest.approx(600.0)
    assert geo["covered_width_mm"] == pytest.approx(36.0)
    assert geo["covered_height_mm"] == pytest.approx(24.0)
    assert geo["microcell_pitch_um"] == pytest.approx(200.0)
    assert res.dye_density_ymc.shape == (40, 60, 3)
    assert res.raw_linear.shape == (40, 60, 3)
    assert res.raw_linear.dtype == np.float32


def test_simulation_always_returns_positive_and_negative_data():
    rng = np.random.default_rng(0)
    rgb = rng.random((24, 36, 3)).astype(np.float32) * 0.4
    rgb[8, 18] = (20.0, 15.0, 10.0)
    first = simulate(rgb, _cfg(seed=9))
    second = simulate(rgb, _cfg(seed=9))
    assert first.positive.linear.shape == rgb.shape
    assert np.array_equal(first.positive.linear, second.positive.linear)
    assert np.array_equal(first.raw_linear, second.raw_linear)
    assert first.raw_linear.shape == rgb.shape
    assert "positive" in first.manifest
    assert "inversion" not in first.manifest
    assert "inverted" not in first.manifest["simulation"]


def test_raw_negative_tones_colours_and_positive_order():
    # Tiles: black, mid-grey, white, red, green, blue.  Tile width 12 px at
    # 30 um pitch is much wider than the halo, so tile centres are uncontaminated.
    colours = [
        (0.002, 0.002, 0.002),
        (0.18, 0.18, 0.18),
        (2.0, 2.0, 2.0),
        (0.6, 0.06, 0.06),
        (0.06, 0.6, 0.06),
        (0.06, 0.06, 0.6),
    ]
    rgb = np.zeros((24, 72, 3), dtype=np.float32)
    for i, c in enumerate(colours):
        rgb[:, i * 12 : (i + 1) * 12] = c
    res = simulate(rgb, _cfg())
    raw = res.raw_linear
    centre = [raw[12, i * 12 + 6] for i in range(6)]
    black, mid, white = centre[0], centre[1], centre[2]
    # Negative: brighter scene -> denser dye -> less scanner light.
    assert np.all(black > mid) and np.all(mid > white)
    # Dye fields: cyan in the red patch, magenta in green, yellow in blue.
    dye = res.dye_density_ymc
    red_dye = dye[12, 3 * 12 + 6]
    green_dye = dye[12, 4 * 12 + 6]
    blue_dye = dye[12, 5 * 12 + 6]
    assert np.argmax(red_dye) == 2 and red_dye[2] > 1.2
    assert np.argmax(green_dye) == 1 and green_dye[1] > 1.2
    assert np.argmax(blue_dye) == 0 and blue_dye[0] > 1.2
    # Fixed print transform recovers the scene hues.
    pos = res.positive.linear
    p_red, p_green, p_blue = (
        pos[12, 3 * 12 + 6],
        pos[12, 4 * 12 + 6],
        pos[12, 5 * 12 + 6],
    )
    assert p_red[0] > 1.8 * max(p_red[1], p_red[2])
    assert p_green[1] > 1.8 * max(p_green[0], p_green[2])
    assert p_blue[2] > 1.8 * max(p_blue[0], p_blue[1])
    # Clear ordering in the positive: black < mid < white.
    assert np.all(pos[12, 0 * 12 + 6] < 0.02)
    assert 0.1 < np.mean(pos[12, 1 * 12 + 6]) < 0.35
    assert np.all(pos[12, 2 * 12 + 6] > 0.6)


def test_halation_halo_emerges_from_base_reflection():
    """A bright point on black produces a real halo in the simulated negative."""
    h, w = 80, 120
    rgb = np.full((h, w, 3), 0.004, dtype=np.float32)  # near-black night scene
    rgb[40, 60] = (300.0, 250.0, 180.0)  # tiny clipped-in-camera? no: scene highlight
    generic = simulate(rgb, _cfg(stock=GENERIC_400))
    remjet = simulate(rgb, _cfg(stock=REMJETFREE_800))
    # Pigment at a point 3 px (90 um) to the right of the highlight, same for both.
    y, x = 40, 63
    halo_generic = generic.dye_density_ymc[y, x, 2]
    halo_remjet = remjet.dye_density_ymc[y, x, 2]
    # With a normal anti-halation layer there is a red-driven halo...
    assert halo_generic > 0.0
    # ...and removing the anti-halation underlayer makes it much stronger.
    assert halo_remjet > 2.0 * halo_generic
    # The same halo is visible directly in raw pixels: less red scanner light.
    assert remjet.raw_linear[y, x, 0] < generic.raw_linear[y, x, 0]
    # Far from the highlight there is no halo: it is not a global glow filter.
    far_dye_generic = generic.dye_density_ymc[5, 5, 0]
    far_dye_remjet = remjet.dye_density_ymc[5, 5, 0]
    assert abs(float(far_dye_generic) - float(far_dye_remjet)) < 0.03
    # The halo decays with distance from the point.
    near = remjet.dye_density_ymc[40, 62, 2]
    mid = remjet.dye_density_ymc[40, 66, 2]
    far = remjet.dye_density_ymc[40, 76, 2]
    assert near > mid > far
    # In a blue record impulse, standard film shows no blue-driven halo:
    rgb_b = np.full((h, w, 3), 0.004, dtype=np.float32)
    rgb_b[40, 60] = (0.0, 0.0, 500.0)
    std_b = simulate(rgb_b, _cfg())
    halo_b_std = std_b.dye_density_ymc[40, 63, 0]
    halo_b_expected_bg = std_b.dye_density_ymc[5, 5, 0]
    assert abs(float(halo_b_std) - float(halo_b_expected_bg)) < 0.05


def test_blue_longer_produces_crosstalk_in_the_simulated_negative():
    h, w = 48, 72
    rgb = np.full((h, w, 3), 0.004, dtype=np.float32)
    rgb[24, 36] = (0.0, 0.0, 300.0)  # pure "blue" point in raw channel 2
    std_cfg = _cfg()
    alt_cfg = _cfg(spectral=std_cfg.spectral.with_blue_longer())
    std = simulate(rgb, std_cfg)
    alt = simulate(rgb, alt_cfg)
    assert std.manifest["spectral"]["record_centers_rgb_nm"] == [650.0, 550.0, 450.0]
    assert alt.manifest["spectral"]["record_centers_rgb_nm"] == [650.0, 550.0, 700.0]
    # Standard: blue only forms yellow dye.  Blue-longer: the long "blue" light
    # also exposes the red-sensitised layer (cyan dye) and creates halation.
    y_std, y_alt = std.dye_density_ymc[24, 36], alt.dye_density_ymc[24, 36]
    assert y_std[2] < 0.03  # no cyan dye in standard
    assert y_alt[2] > 0.5  # strong cyan crosstalk
    assert y_alt[2] > 0.05 * y_alt[0]
    # The spatial halation footprint also changes.
    assert np.sum(alt.exposure.halation) > np.sum(std.exposure.halation) + 1.0
    # Raw negative pixels differ accordingly.
    assert not np.allclose(std.raw_linear, alt.raw_linear)
    # A uniform blue field gives a different layer mix.
    flat = np.full((12, 18, 3), (0.0, 0.0, 0.3), dtype=np.float32)
    a = simulate(flat, std_cfg)
    b = simulate(flat, alt_cfg)
    assert np.mean(b.dye_density_ymc[:, :, 2]) > 0.25
    assert np.mean(a.dye_density_ymc[:, :, 2]) < 0.03


def test_granularity_and_fog_are_emergent_not_overlaid():
    # Flat mid-grey: any spatial variation in dye comes only from crystal
    # counting statistics and fog, since the input is perfectly uniform.
    cfg = _cfg(seed=1)
    rgb = np.full((48, 72, 3), 0.18, dtype=np.float32)
    r1 = simulate(rgb, cfg)
    r2 = simulate(rgb, cfg)
    r3 = simulate(rgb, _cfg(seed=2))
    for l_idx in range(3):
        field = r1.dye_density_ymc[:, :, l_idx]
        assert np.std(field) > 0.005  # real stochastic granularity
        assert np.mean(field) > 0.3
    assert np.array_equal(r1.raw_linear, r2.raw_linear)
    assert not np.array_equal(r1.raw_linear, r3.raw_linear)
    # The mean density is stable across seeds; only the micro-pattern changes.
    assert np.mean(r1.dye_density_ymc) == pytest.approx(
        np.mean(r3.dye_density_ymc), rel=0.03
    )
    # Even unexposed film develops fog grains, giving a non-flat raw baseline.
    dark = simulate(np.zeros((24, 36, 3), dtype=np.float32), _cfg(seed=5))
    assert np.std(dark.dye_density_ymc) > 0
    assert np.std(dark.raw_linear) > 0
    # Coarser / sparser crystals (finegrain100 has far more, smaller crystals)
    # change the granularity amplitude; this is not a fixed grain overlay.
    fine = simulate(rgb, _cfg(stock=get_stock("finegrain100"), seed=1))
    assert (
        abs(np.std(fine.dye_density_ymc[:, :, 0]) - np.std(r1.dye_density_ymc[:, :, 0]))
        > 1e-4
    )


def test_manifest_contains_physics_audit_and_invariants():
    res = simulate(np.full((12, 18, 3), 0.18, dtype=np.float32), _cfg())
    m = res.manifest
    assert m["schema"] == "film-sim.manifest.v3"
    assert m["stock"]["name"] == "generic400"
    assert m["simulation"]["seed"] == 0 and m["simulation"]["oversample"] == 3
    assert "inverted" not in m["simulation"]
    assert m["positive"]["mid_target"] == pytest.approx(0.18)
    assert m["positive"]["print_contrast"] == pytest.approx(1.25)
    assert res.positive.linear.shape == (12, 18, 3)
    assert m["spectral"]["direct_absorption_layer_by_rgb_channel"][2][0] > 0.5
    assert m["spectral"]["halation_sigma_rgb_um"][0] == pytest.approx(40.0, abs=0.1)
    assert len(m["optics"]["mean_absorbed_photons_per_um2"]) == 3
    assert len(m["development"]["layers"]) == 3
    layers = m["development"]["layers"]
    for dye in ("yellow", "magenta", "cyan"):
        assert layers[dye]["dye"] == dye
        assert layers[dye]["expected_developed_fraction"] == pytest.approx(
            layers[dye]["realized_developed_fraction"], rel=0.06
        )
    assert (
        m["scan"]["unexposed_raw_linear_rgb"][0]
        > m["scan"]["unexposed_raw_linear_rgb"][1]
        > m["scan"]["unexposed_raw_linear_rgb"][2]
    )
    assert any("No grain texture" in line for line in m["invariants"])
    json.dumps(m)  # fully JSON serialisable


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture()
def tiny_scene(tmp_path):
    rng = np.random.default_rng(0)
    scene = (0.02 + 0.2 * rng.random((18, 27, 3))).astype(np.float32)
    scene[6:10, 8:14] = (15.0, 8.0, 2.0)  # highlight
    path = tmp_path / "scene.npy"
    np.save(path, scene)
    return path


def test_cli_render_writes_files_and_summary(tiny_scene, tmp_path, capsys):
    out = tmp_path / "render_out"
    code = main(
        [
            "render",
            str(tiny_scene),
            "-o",
            str(out),
            "--stem",
            "cli",
            "--oversample",
            "3",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert summary["ok"] is True
    assert summary["stock"] == "generic400"
    assert summary["record_centers_rgb_nm"] == [650.0, 550.0, 450.0]
    assert "what_if" not in summary
    assert summary["negative_preview"] is False
    assert "inverted" not in summary
    assert summary["input"]["kind"] == "scene-linear-rgb"
    names = set(summary["files"])
    assert names == {"cli_positive.png", "cli_film_data.npz"}
    for name in names:
        assert (out / name).exists()
    assert not (out / "cli_negative_view.png").exists()
    assert (out / "cli_manifest.json").exists()
    manifest = json.loads((out / "cli_manifest.json").read_text(encoding="utf-8"))
    assert manifest["cli"]["command"] == "render"
    assert manifest["input"]["kind"] == "scene-linear-rgb"
    assert manifest["input"]["crop_xywh"] is None
    assert manifest["outputs"]["negative_preview"] is False
    assert "inverted" not in manifest["simulation"]
    assert "positive" in manifest

    # The negative is an optional extra, not the primary output.
    out_neg = tmp_path / "render_negative"
    assert (
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(out_neg),
                "--negative",
                "--stem",
                "cli",
            ]
        )
        == 0
    )
    neg_summary = json.loads(capsys.readouterr().out)
    assert neg_summary["negative_preview"] is True
    assert {
        "cli_negative_raw_16bit.png",
        "cli_negative_view.png",
        "cli_positive.png",
        "cli_film_data.npz",
    } <= set(neg_summary["files"])


def test_cli_look_modes(tiny_scene, tmp_path, capsys):
    for look in ("natural", "cinematic"):
        out = tmp_path / look
        assert (
            main(
                [
                    "render",
                    str(tiny_scene),
                    "-o",
                    str(out),
                    "--look",
                    look,
                    "--stem",
                    "look",
                ]
            )
            == 0
        )
        summary = json.loads(capsys.readouterr().out)
        assert summary["look"] == look
        manifest = json.loads((out / "look_manifest.json").read_text(encoding="utf-8"))
        assert manifest["simulation"]["look"] == look
        assert manifest["positive"]["look"] == look
    with pytest.raises(SystemExit) as exit_info:
        main(
            ["render", str(tiny_scene), "-o", str(tmp_path / "bad"), "--look", "sepia"]
        )
    assert exit_info.value.code == 2


def test_cli_crop(tiny_scene, tmp_path, capsys):
    out = tmp_path / "cropped"
    assert (
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(out),
                "--crop",
                "3,2,10,8",
                "--oversample",
                "3",
            ]
        )
        == 0
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["input"]["shape"] == [8, 10]
    manifest = json.loads((out / "render_manifest.json").read_text(encoding="utf-8"))
    assert manifest["input"]["crop_xywh"] == [3, 2, 10, 8]
    assert manifest["geometry"]["height_px"] == 8
    assert manifest["geometry"]["width_px"] == 10

    # Out-of-frame and malformed crops are handled errors.
    assert (
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(tmp_path / "badcrop"),
                "--crop",
                "20,10,20,20",
            ]
        )
        == 2
    )
    assert "exceeds frame size" in capsys.readouterr().err
    with pytest.raises(SystemExit) as crop_exit:
        main(["render", str(tiny_scene), "-o", str(tmp_path / "x"), "--crop", "1,2,3"])
    assert crop_exit.value.code == 2


def test_cli_blue_longer_and_wavelength_overrides(tiny_scene, tmp_path, capsys):
    out = tmp_path / "blue"
    code = main(
        [
            "render",
            str(tiny_scene),
            "-o",
            str(out),
            "--blue-longer",
            "--blue-wavelength-nm",
            "690",
            "--stock",
            "remjetfree800",
            "--seed",
            "7",
            "--stem",
            "blue",
        ]
    )
    assert code == 0
    capsys.readouterr()
    manifest = json.loads((out / "blue_manifest.json").read_text(encoding="utf-8"))
    assert manifest["stock"]["name"] == "remjetfree800"
    assert "what_if" not in manifest["simulation"]
    # Explicit wavelength overrides the --blue-longer preset of 700 nm.
    assert manifest["spectral"]["record_centers_rgb_nm"] == [650.0, 550.0, 690.0]
    assert manifest["simulation"]["seed"] == 7
    assert "blue_positive.png" in {p.name for p in out.iterdir()}
    assert "blue_negative_view.png" not in {p.name for p in out.iterdir()}

    # Preset alone gives 700 nm.
    out2 = tmp_path / "blue700"
    assert (
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(out2),
                "--blue-longer",
                "--oversample",
                "3",
            ]
        )
        == 0
    )
    capsys.readouterr()
    m2 = json.loads((out2 / "render_manifest.json").read_text(encoding="utf-8"))
    assert m2["spectral"]["record_centers_rgb_nm"] == [650.0, 550.0, 700.0]


def test_cli_inspect_stocks_and_physics(tiny_scene, capsys):
    assert main(["inspect", str(tiny_scene)]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["kind"] == "scene-linear-rgb" and info["shape"] == [18, 27, 3]

    assert main(["stocks"]) == 0
    stocks = json.loads(capsys.readouterr().out)
    assert {s["name"] for s in stocks} == {
        "generic400",
        "remjetfree800",
        "finegrain100",
    }
    assert all(len(s["layers"]) == 3 for s in stocks)

    assert main(["physics", "--stock", "generic400", "--blue-longer"]) == 0
    physics = json.loads(capsys.readouterr().out)
    assert physics["record_centers_rgb_nm"] == [650.0, 550.0, 700.0]
    assert physics["spectral"]["record_centers_rgb_nm"] == [650.0, 550.0, 700.0]
    assert physics["spectral"]["halation_absorption_layer_by_rgb_channel"][0][2] > 0.015
    assert (
        physics["spectral"]["halation_absorption_layer_by_rgb_channel"][2][2] > 0.0045
    )


def test_cli_errors_are_reported_without_traceback(tmp_path, capsys):
    assert (
        main(["render", str(tmp_path / "missing.npy"), "-o", str(tmp_path / "x")]) == 2
    )
    err = capsys.readouterr().err
    assert "film-sim: error:" in err

    uint_scene = tmp_path / "uint.npy"
    np.save(uint_scene, np.zeros((4, 4, 3), dtype=np.uint16))
    assert main(["render", str(uint_scene), "-o", str(tmp_path / "x")]) == 2
    assert "floating point" in capsys.readouterr().err

    bad = tmp_path / "bad.npy"
    arr = np.full((4, 4, 3), 0.1, dtype=np.float32)
    arr[0, 0, 0] = np.nan
    np.save(bad, arr)
    assert main(["render", str(bad), "-o", str(tmp_path / "x")]) == 2
    assert "NaN" in capsys.readouterr().err

    # A record band that would leave the integration grid is rejected.
    assert (
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(tmp_path / "x"),
                "--blue-wavelength-nm",
                "755",
            ]
        )
        == 2
    )
    assert "outside" in capsys.readouterr().err

    # NaN wavelength must not silently produce an all-zero exposure.
    assert (
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(tmp_path / "x"),
                "--blue-wavelength-nm",
                "nan",
            ]
        )
        == 2
    )
    assert "finite" in capsys.readouterr().err

    # Non-finite raw gains are an argparse error.
    with pytest.raises(SystemExit) as gains_exit:
        main(
            [
                "render",
                str(tiny_scene),
                "-o",
                str(tmp_path / "x"),
                "--raw-gains",
                "nan,1,1",
            ]
        )
    assert gains_exit.value.code == 2
    assert "finite and positive" in capsys.readouterr().err

    # An output path that is an existing file is a handled error, not a traceback.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    assert main(["render", str(tiny_scene), "-o", str(blocker)]) == 2
    assert "film-sim: error:" in capsys.readouterr().err

    # argparse handles invalid CLI choices itself (exit code 2, no traceback).
    with pytest.raises(SystemExit) as exit_info:
        main(["render", "--stock", "nope", "x"])
    assert exit_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
