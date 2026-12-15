"""Canonical raw loading and minimal camera-RAW mosaic decode tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from film_sim.raw_io import (
    CameraRawMosaic,
    RawDecodeOptions,
    _resolve_gains,
    bilinear_cfa_reconstruct,
    inspect_raw,
    load_camera_raw,
    load_raw_frame,
    load_scene_linear_npy,
    normalize_cfa_mosaic,
)


def _bayer_colors(h: int, w: int) -> np.ndarray:
    """RGGB colour map using rawpy indices: R=0, G=1, B=2, G2=3."""
    colours = np.empty((h, w), dtype=np.uint8)
    colours[0::2, 0::2] = 0
    colours[0::2, 1::2] = 1
    colours[1::2, 0::2] = 3
    colours[1::2, 1::2] = 2
    return colours


def _fake_mosaic(h: int = 8, w: int = 8) -> CameraRawMosaic:
    colours = _bayer_colors(h, w)
    mosaic = np.zeros((h, w), dtype=np.uint16)
    mosaic[colours == 0] = 1000  # R
    mosaic[(colours == 1) | (colours == 3)] = 500  # G
    mosaic[colours == 2] = 2000  # B
    return CameraRawMosaic(
        mosaic=mosaic,
        colors=colours,
        cfa_pattern=(0, 1, 1, 2),
        black_levels=(100.0, 100.0, 100.0, 100.0),
        white_levels=(4000.0, 4000.0, 4000.0, 4000.0),
        camera_whitebalance=(2.0, 1.0, 1.5, 1.0),
        daylight_whitebalance=(2.2, 1.0, 1.6, 1.0),
        color_desc="RGBG",
        sizes={"raw_height": h, "raw_width": w},
        rawpy_version="test",
    )


# ---------------------------------------------------------------------------
# Canonical .npy / .npz
# ---------------------------------------------------------------------------


def test_load_scene_linear_npy_and_npz_roundtrip(tmp_path):
    rng = np.random.default_rng(0)
    arr = (rng.random((7, 9, 3)) * 30.0).astype(np.float32)
    p = tmp_path / "frame.npy"
    np.save(p, arr)
    loaded, meta = load_scene_linear_npy(p)
    assert loaded.dtype == np.float32
    assert np.array_equal(loaded, arr)  # no clipping of HDR values > 1
    assert meta["container"] == "npy" and meta["stored_dtype"] == "float32"

    pz = tmp_path / "frame.npz"
    np.savez_compressed(pz, scene_linear_rgb=arr.astype(np.float64))
    loaded2, meta2 = load_scene_linear_npy(pz)
    assert meta2["container"] == "npz" and meta2["key"] == "scene_linear_rgb"
    assert np.allclose(loaded2, arr)
    assert loaded2.dtype == np.float32

    single = tmp_path / "single.npz"
    np.savez(single, my_custom_key=arr.astype(np.float16))
    loaded3, meta3 = load_scene_linear_npy(single)
    assert meta3["key"] == "my_custom_key"
    assert loaded3.shape == (7, 9, 3)

    ambiguous = tmp_path / "ambiguous.npz"
    np.savez(ambiguous, a=arr, b=arr)
    with pytest.raises(ValueError):
        load_scene_linear_npy(ambiguous)


def test_load_scene_linear_rejects_non_raw_data(tmp_path):
    uint = tmp_path / "u8.npy"
    np.save(uint, np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="floating point"):
        load_scene_linear_npy(uint)

    neg = tmp_path / "neg.npy"
    a = np.zeros((4, 4, 3), dtype=np.float32)
    a[0, 0, 0] = -0.01
    np.save(neg, a)
    with pytest.raises(ValueError, match="negative"):
        load_scene_linear_npy(neg)

    nan = tmp_path / "nan.npy"
    a[0, 0, 0] = np.nan
    np.save(nan, a)
    with pytest.raises(ValueError, match="NaN"):
        load_scene_linear_npy(nan)

    badshape = tmp_path / "shape.npy"
    np.save(badshape, np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="shape"):
        load_scene_linear_npy(badshape)

    empty = tmp_path / "empty.npy"
    np.save(empty, np.zeros((0, 0, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="empty"):
        load_scene_linear_npy(empty)
    with pytest.raises(ValueError, match="empty"):
        inspect_raw(empty)

    txt = tmp_path / "scene.png"
    txt.write_text("not an image")
    with pytest.raises(ValueError, match="npy or .npz"):
        load_scene_linear_npy(txt)


def test_load_raw_frame_dispatches_canonical_and_inspect_reports_pixels(tmp_path):
    arr = np.zeros((5, 6, 3), dtype=np.float32)
    arr[:] = (0.18, 0.5, 2.5)
    p = tmp_path / "scene.npy"
    np.save(p, arr)
    frame = load_raw_frame(p)
    assert frame.kind == "scene-linear-rgb"
    assert frame.source == str(p.resolve())
    assert np.array_equal(frame.scene_linear_rgb, arr)
    info = inspect_raw(p)
    assert info["kind"] == "scene-linear-rgb"
    assert info["shape"] == [5, 6, 3]
    assert info["max_rgb"] == pytest.approx([0.18, 0.5, 2.5])
    assert info["processing"] == "none (linear scene values loaded as stored)"
    json.dumps(info)


# ---------------------------------------------------------------------------
# Camera RAW mosaic handling
# ---------------------------------------------------------------------------


def test_normalize_cfa_mosaic_black_white_gains_and_highlight_preservation():
    colours = _bayer_colors(4, 4)
    mosaic = np.zeros((4, 4), dtype=np.uint16)
    mosaic[colours == 0] = 1000
    mosaic[(colours == 1) | (colours == 3)] = 600
    mosaic[colours == 2] = 2100
    black = (100.0, 100.0, 100.0, 100.0)
    white = (4000.0, 4000.0, 4000.0, 4000.0)
    gains = (2.0, 1.0, 1.5, 1.0)
    norm = normalize_cfa_mosaic(mosaic, colours, black, white, gains)
    expected = {
        0: (1000 - 100) / 3900 * 2.0,
        1: (600 - 100) / 3900 * 1.0,
        2: (2100 - 100) / 3900 * 1.5,
        3: (600 - 100) / 3900 * 1.0,
    }
    for idx, val in expected.items():
        assert np.allclose(norm[colours == idx], val)

    # Black clipping: values below black become zero, not negative.
    dark = np.full((4, 4), 50, dtype=np.uint16)
    assert np.all(normalize_cfa_mosaic(dark, colours, black, white, gains) == 0.0)
    # Scene highlights above the white point are preserved, not clipped.
    hot = np.full((4, 4), 5000, dtype=np.uint16)
    hot_norm = normalize_cfa_mosaic(hot, colours, black, white, (1.0, 1.0, 1.0, 1.0))
    assert np.all(hot_norm > 1.0)
    with pytest.raises(ValueError):
        normalize_cfa_mosaic(
            mosaic, colours, (100, 100, 100, 100), (100, 100, 100, 100), gains
        )
    with pytest.raises(ValueError):
        normalize_cfa_mosaic(mosaic[:3], colours, black, white, gains)
    with pytest.raises(ValueError, match="finite"):
        normalize_cfa_mosaic(
            mosaic, colours, (100.0, float("nan"), 100.0, 100.0), white, gains
        )
    with pytest.raises(ValueError, match="finite"):
        normalize_cfa_mosaic(
            mosaic, colours, black, white, (1.0, float("inf"), 1.0, 1.0)
        )
    with pytest.raises(ValueError, match="empty"):
        normalize_cfa_mosaic(mosaic[:0, :0], colours[:0, :0], black, white, gains)


def test_bilinear_cfa_reconstruct_constant_and_known_sites():
    colours = _bayer_colors(16, 16)
    # Constant true RGB field: every CFA sample comes from that field, so the
    # reconstruction must recover it exactly, including at missing sites.
    true = np.zeros((16, 16, 3), dtype=np.float32)
    true[:, :, 0] = 0.2
    true[:, :, 1] = 0.4
    true[:, :, 2] = 0.6
    mosaic = (
        true[:, :, 0] * (colours == 0)
        + true[:, :, 1] * ((colours == 1) | (colours == 3))
        + true[:, :, 2] * (colours == 2)
    )
    rec = bilinear_cfa_reconstruct(mosaic.astype(np.float32), colours)
    assert rec.shape == (16, 16, 3)
    for c in range(3):
        assert np.allclose(rec[:, :, c], true[:, :, c], atol=1e-6)
    # Known photosites are preserved sample-for-sample.
    assert np.allclose(rec[colours == 0, 0], mosaic[colours == 0])
    assert np.allclose(rec[colours == 2, 2], mosaic[colours == 2])
    assert np.allclose(
        rec[(colours == 1) | (colours == 3), 1], mosaic[(colours == 1) | (colours == 3)]
    )

    # Smooth linear ramp: bilinear reconstruction recovers the interior exactly.
    yy, xx = np.mgrid[0:16, 0:16]
    ramp = np.stack(
        [0.1 + 0.01 * xx, 0.3 + 0.005 * yy, 0.2 + 0.002 * (xx + yy)], axis=-1
    ).astype(np.float32)
    m2 = (
        ramp[:, :, 0] * (colours == 0)
        + ramp[:, :, 1] * ((colours == 1) | (colours == 3))
        + ramp[:, :, 2] * (colours == 2)
    )
    rec2 = bilinear_cfa_reconstruct(m2, colours)
    assert np.allclose(rec2[2:-2, 2:-2], ramp[2:-2, 2:-2], atol=1e-5)

    # Non-Bayer 3x3-like maps with a missing channel are rejected.
    bad = np.zeros((4, 4), dtype=np.uint8)  # only R
    with pytest.raises(ValueError):
        bilinear_cfa_reconstruct(np.zeros((4, 4), dtype=np.float32), bad)
    with pytest.raises(ValueError):
        bilinear_cfa_reconstruct(
            np.zeros((4, 4), dtype=np.float32), np.full((4, 4), 5, dtype=np.uint8)
        )


def test_resolve_gains_precedence_and_fallbacks():
    cam = (2.0, 1.0, 1.5, 1.0)
    day = (2.2, 1.0, 1.6, 1.0)
    assert _resolve_gains(RawDecodeOptions(gains_rgb=(3, 1, 2)), cam, day) == (
        (3.0, 1.0, 2.0, 1.0),
        "explicit_gains_rgb",
    )
    assert _resolve_gains(RawDecodeOptions(white_balance="metadata"), cam, day) == (
        cam,
        "camera_whitebalance",
    )
    assert _resolve_gains(RawDecodeOptions(white_balance="daylight"), cam, day) == (
        day,
        "daylight_whitebalance",
    )
    assert _resolve_gains(RawDecodeOptions(white_balance="none"), cam, day) == (
        (1.0, 1.0, 1.0, 1.0),
        "none",
    )
    # Bad metadata falls back, ultimately to unity gains.
    assert _resolve_gains(RawDecodeOptions(white_balance="metadata"), None, day) == (
        day,
        "fallback_whitebalance",
    )
    assert _resolve_gains(
        RawDecodeOptions(white_balance="daylight"), cam, (0, 0, 0, 0)
    ) == (cam, "fallback_whitebalance")
    assert _resolve_gains(RawDecodeOptions(white_balance="metadata"), None, None) == (
        (1.0, 1.0, 1.0, 1.0),
        "none_available",
    )
    with pytest.raises(ValueError):
        RawDecodeOptions(gains_rgb=(1, 0, 1))
    for bad_gains in (
        (float("nan"), 1.0, 1.0),
        (float("inf"), 1.0, 1.0),
        (1.0, 1.0, -2.0),
    ):
        with pytest.raises(ValueError, match="finite positive"):
            RawDecodeOptions(gains_rgb=bad_gains)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="white_balance"):
        RawDecodeOptions(white_balance="bogus")  # type: ignore[arg-type]

    # LibRaw reports integer-style multipliers (e.g. NEF daylight 576/256/432/256).
    # They must be normalised to G=1 before use; missing G2 inherits the G gain.
    raw_meta = (576.0, 256.0, 432.0, 256.0)
    assert _resolve_gains(
        RawDecodeOptions(white_balance="metadata"), raw_meta, None
    ) == (
        (2.25, 1.0, 1.6875, 1.0),
        "camera_whitebalance",
    )
    raw_day_no_g2 = (2.444, 0.930, 1.164, 0.0)
    gains, source = _resolve_gains(
        RawDecodeOptions(white_balance="daylight"), None, raw_day_no_g2
    )
    assert source == "daylight_whitebalance"
    assert gains[1] == 1.0 and gains[3] == 1.0
    assert gains[0] == pytest.approx(2.444 / 0.930, rel=1e-4)
    assert gains[2] == pytest.approx(1.164 / 0.930, rel=1e-4)
    # A zero green multiplier is unusable metadata.
    assert _resolve_gains(
        RawDecodeOptions(white_balance="metadata"), (0, 0, 0, 0), None
    ) == (
        (1.0, 1.0, 1.0, 1.0),
        "none_available",
    )


def test_camera_raw_path_never_uses_camera_rendering(monkeypatch, tmp_path):
    fake = _fake_mosaic()
    monkeypatch.setattr("film_sim.raw_io.load_camera_raw_mosaic", lambda path: fake)
    dummy = tmp_path / "photo.cr3"
    dummy.write_bytes(b"not parsed because the loader is monkeypatched")

    frame = load_camera_raw(dummy, RawDecodeOptions(gains_rgb=(2.0, 1.0, 1.5)))
    assert frame.kind == "camera-raw-mosaic"
    expected = np.array(
        [
            (1000 - 100) / 3900 * 2.0,
            (500 - 100) / 3900 * 1.0,
            (2000 - 100) / 3900 * 1.5,
        ],
        dtype=np.float32,
    )
    for c in range(3):
        assert np.allclose(frame.scene_linear_rgb[:, :, c], expected[c], atol=1e-6)
    meta = frame.metadata
    assert meta["postprocess_called"] is False
    assert meta["kind"] == "camera-raw-mosaic"
    assert meta["applied_gains_rg_g2"] == [2.0, 1.0, 1.5, 1.0]
    assert meta["white_balance_source"] == "explicit_gains_rgb"
    assert "bilinear CFA reconstruction" in meta["decode"]
    assert meta["cfa_pattern_2x2"] == [0, 1, 1, 2]

    # Metadata white balance path.
    frame2 = load_camera_raw(dummy, RawDecodeOptions(white_balance="metadata"))
    assert frame2.metadata["white_balance_source"] == "camera_whitebalance"
    assert np.allclose(frame2.scene_linear_rgb[:, :, 0], (900 / 3900) * 2.0, atol=1e-6)

    # inspect_raw on a camera raw file reports the bare mosaic, not a rendered image.
    monkeypatch.setattr("film_sim.raw_io.load_camera_raw_mosaic", lambda path: fake)
    info = inspect_raw(dummy)
    assert info["kind"] == "camera-raw-mosaic"
    assert info["mosaic_shape"] == [8, 8]
    assert info["cfa_colour_counts"] == {"R": 16, "G": 32, "B": 16}
    assert info["postprocess_called"] is False
    json.dumps(info)


def test_raw_frame_type_keeps_loaded_mosaic_plain(tmp_path):
    # A .npz file with an extra metadata key is not mistaken for image data.
    arr = np.full((3, 5, 3), 0.18, dtype=np.float32)
    path = tmp_path / "scene.npz"
    np.savez(path, rgb=arr, note=np.array("hello"))
    frame = load_raw_frame(path)
    assert np.array_equal(frame.scene_linear_rgb, arr)
    assert frame.metadata["container"] == "npz"
