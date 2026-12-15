"""Scanner physics, positive rendering, PNG encoding and raw outputs."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib

import numpy as np
import pytest

from film_sim import SimulationConfig, get_stock, simulate
from film_sim.io import (
    load_film_data,
    negative_view_uint8,
    positive_uint16,
    write_outputs,
    write_png_rgb,
)
from film_sim.scan import (
    neutral_reference_dye_density,
    render_positive,
    scanner_density,
    scanner_raw_linear,
    srgb_eotf,
    srgb_oetf,
    srgb_oetf_uint16,
    unexposed_raw_linear,
    unexposed_status_density,
)
from film_sim.spectral import build_spectral_model

STOCK = get_stock("generic400")
MODEL = build_spectral_model(STOCK, SimulationConfig(stock=STOCK).spectral)


def _uniform_density(
    y: float, m: float, c: float, h: int = 6, w: int = 8
) -> np.ndarray:
    arr = np.empty((h, w, 3), dtype=np.float32)
    arr[:] = (y, m, c)
    return arr


def _decode_png(path) -> tuple[tuple[int, ...], np.ndarray]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    pos = 8
    idat = b""
    ihdr = None
    while pos < len(data):
        length, tag = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR":
            ihdr = struct.unpack(">IIBBBBB", chunk)
        elif tag == b"IDAT":
            idat += chunk
    assert ihdr is not None
    w, h, depth, colour_type, compression, filter_method, interlace = ihdr
    assert (
        colour_type == 2 and compression == 0 and filter_method == 0 and interlace == 0
    )
    raw = zlib.decompress(idat)
    bpp = 3 * (depth // 8)
    stride = 1 + w * bpp
    rows = []
    for y in range(h):
        assert raw[y * stride] == 0
        rows.append(raw[y * stride + 1 : (y + 1) * stride])
    dtype = np.dtype(">u2") if depth == 16 else np.dtype("u1")
    return ihdr, np.frombuffer(b"".join(rows), dtype=dtype).reshape(h, w, 3)


# ---------------------------------------------------------------------------
# Negative scan
# ---------------------------------------------------------------------------


def test_unexposed_processed_film_is_orange_and_matches_reference():
    raw = np.zeros((4, 4, 3), dtype=np.float32)
    out = scanner_raw_linear(raw, MODEL)
    reference = unexposed_raw_linear(MODEL)
    assert np.allclose(out, reference[None, None, :], atol=1e-6)
    assert reference[0] > reference[1] > reference[2]
    assert 0.75 < reference[0] < 0.87
    assert 0.4 < reference[1] < 0.6
    assert 0.1 < reference[2] < 0.25
    d_min = unexposed_status_density(MODEL)
    assert np.allclose(d_min, scanner_density(reference))
    assert d_min[0] < d_min[1] < d_min[2]


def test_dye_channels_absorb_their_complementary_scanner_light():
    raw0 = scanner_raw_linear(_uniform_density(0, 0, 0), MODEL).mean(axis=(0, 1))
    cases = {
        "yellow": (1.0, 0.0, 0.0, 2),
        "magenta": (0.0, 1.0, 0.0, 1),
        "cyan": (0.0, 0.0, 1.0, 0),
    }
    for name, (y, m, c, channel) in cases.items():
        raw = scanner_raw_linear(_uniform_density(y, m, c), MODEL).mean(axis=(0, 1))
        drop = raw0 - raw
        assert drop[channel] > 0.5 * np.sum(drop), name
        assert drop[channel] == max(drop), name
        raw_more = scanner_raw_linear(
            _uniform_density(2 * y, 2 * m, 2 * c), MODEL
        ).mean(axis=(0, 1))
        assert np.all(raw_more < raw)


def test_scanner_density_clips_underflow_only():
    assert scanner_density(np.array([2.0, 0.0]))[0] == pytest.approx(-np.log10(2.0))
    assert np.isfinite(scanner_density(np.array([0.0]))[0])
    with pytest.raises(ValueError):
        scanner_raw_linear(np.ones((2, 2, 3), dtype=np.float32) * -1, MODEL)
    with pytest.raises(ValueError):
        scanner_raw_linear(np.ones((2, 2), dtype=np.float32), MODEL)


# ---------------------------------------------------------------------------
# Primary positive
# ---------------------------------------------------------------------------


def test_positive_neutral_calibration_maps_mid_grey_to_mid_grey():
    mid_ymc = neutral_reference_dye_density(STOCK, MODEL)
    dye = np.empty((5, 7, 3), dtype=np.float32)
    dye[:] = mid_ymc
    positive = render_positive(dye, STOCK, MODEL)
    assert np.allclose(positive.linear, positive.mid_target, atol=1e-6)
    assert positive.calibration_dye_ymc == pytest.approx(mid_ymc)
    # White point is above mid-grey density, leaving highlight headroom.
    assert all(w > max(mid_ymc) * 2 for w in positive.white_density_rgb)
    # Pointwise transform: no image statistics.
    mixed = np.zeros((20, 30, 3), dtype=np.float32)
    mixed[:] = (0.02, 0.6, 0.1)
    mixed[8:13, 12:19] = mid_ymc
    embedded = render_positive(mixed, STOCK, MODEL).linear[8:13, 12:19]
    assert np.allclose(embedded, positive.linear, atol=1e-6)


def test_positive_recovers_colour_order_from_dye_density():
    mid = np.array(neutral_reference_dye_density(STOCK, MODEL))
    # Tiles are dye densities in Y, M, C order.
    tiles = np.stack(
        [
            np.array([0.0, 0.0, 0.0]),  # black
            mid,  # neutral mid-grey
            np.array([2.2, 2.2, 2.2]),  # white
            np.array([0.05, 0.05, 1.6]),  # red scene: cyan dye
            np.array([0.05, 1.6, 0.05]),  # green scene: magenta dye
            np.array([1.6, 0.05, 0.05]),  # blue scene: yellow dye
        ]
    ).astype(np.float32)
    size = 6
    dye = np.zeros((8, len(tiles) * size, 3), dtype=np.float32)
    for i, tile in enumerate(tiles):
        dye[:, i * size : (i + 1) * size, :] = tile
    pos = render_positive(dye, STOCK, MODEL).linear
    means = [pos[:, i * size : (i + 1) * size, :].mean(axis=(0, 1)) for i in range(6)]
    black, mid_grey, white, red, green, blue = means
    assert np.all(black < 0.01)
    assert np.allclose(mid_grey, 0.18, atol=0.02)
    assert np.all(white > 0.65)
    assert np.all(white > mid_grey) and np.all(mid_grey > black)
    assert red[0] > 1.8 * max(red[1], red[2])
    assert green[1] > 1.8 * max(green[0], green[2])
    assert blue[2] > 1.8 * max(blue[0], blue[1])


def test_positive_looks_are_fixed_and_distinct():
    mid = np.array(neutral_reference_dye_density(STOCK, MODEL), dtype=np.float32)
    dye = np.empty((10, 14, 3), dtype=np.float32)
    dye[:] = mid
    dye[:, :, 2] *= 1.4  # red patch, stronger cyan density
    natural = render_positive(dye, STOCK, MODEL, look="natural")
    cinematic = render_positive(dye, STOCK, MODEL, look="cinematic")
    assert natural.look == "natural" and cinematic.look == "cinematic"
    assert cinematic.print_contrast > natural.print_contrast
    assert cinematic.saturation > natural.saturation
    assert not np.allclose(natural.linear, cinematic.linear)
    # Both remain neutral where the dye field is neutral.
    neutral = np.empty((4, 4, 3), dtype=np.float32)
    neutral[:] = mid
    for look in ("natural", "cinematic"):
        result = render_positive(neutral, STOCK, MODEL, look=look)
        assert np.allclose(result.linear, result.mid_target, atol=1e-6)
    with pytest.raises(ValueError, match="look"):
        render_positive(neutral, STOCK, MODEL, look="sepia")


def test_positive_rejects_invalid_input_and_parameters():
    good = np.full((4, 4, 3), 0.5, dtype=np.float32)
    bad = good.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        render_positive(bad, STOCK, MODEL)
    with pytest.raises(ValueError, match="finite and non-negative"):
        render_positive(-good, STOCK, MODEL)
    with pytest.raises(ValueError):
        render_positive(good, STOCK, MODEL, print_contrast=float("nan"))
    with pytest.raises(ValueError):
        render_positive(good, STOCK, MODEL, mid_target=1.2)


# ---------------------------------------------------------------------------
# Transfer functions and PNG
# ---------------------------------------------------------------------------


def test_srgb_transfer_and_quantisation():
    x = np.linspace(0, 1, 101)
    assert np.allclose(srgb_eotf(srgb_oetf(x)), x, atol=1e-9)
    assert srgb_oetf(0.0) == 0.0 and srgb_oetf(1.0) == pytest.approx(1.0)
    q = srgb_oetf_uint16(np.array([[[0.0, 0.18, 1.0]]]))
    assert q.dtype == np.uint16 and q[0, 0, 0] == 0 and q[0, 0, 2] == 65535
    assert positive_uint16(np.array([[[0.0, 0.18, 1.0]]]))[0, 0, 2] == 65535
    neg = negative_view_uint8(np.array([[[0.0, 0.5, 1.0]]]))
    assert neg.dtype == np.uint8 and neg[0, 0, 0] == 0 and neg[0, 0, 2] == 255


def test_png_encoder_roundtrip_8_and_16_bit(tmp_path):
    rng = np.random.default_rng(23)
    a16 = rng.integers(0, 65536, size=(5, 7, 3), dtype=np.uint16)
    p16 = tmp_path / "a16.png"
    write_png_rgb(p16, a16)
    ihdr, decoded = _decode_png(p16)
    assert ihdr == (7, 5, 16, 2, 0, 0, 0)
    assert np.array_equal(decoded.astype(np.uint16), a16)

    a8 = rng.integers(0, 256, size=(4, 6, 3), dtype=np.uint8)
    p8 = tmp_path / "a8.png"
    write_png_rgb(p8, a8)
    ihdr, decoded = _decode_png(p8)
    assert ihdr == (6, 4, 8, 2, 0, 0, 0)
    assert np.array_equal(decoded, a8)

    with pytest.raises(ValueError):
        write_png_rgb(tmp_path / "bad.png", np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(ValueError):
        write_png_rgb(tmp_path / "bad.png", np.zeros((4, 4, 3), dtype=np.float32))


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------


def test_write_outputs_positive_by_default_and_negative_on_request(tmp_path):
    cfg = SimulationConfig(stock=STOCK, oversample=3, seed=4)
    rgb = np.full((12, 18, 3), 0.18, dtype=np.float32)
    rgb[3:6, 4:8] = (1.5, 0.2, 0.1)
    result = simulate(rgb, cfg)

    written = write_outputs(
        result,
        tmp_path / "out",
        stem="unit",
        extra_manifest={"cli": {"command": "unit-test", "gain": np.float32(1.5)}},
    )
    names = set(written["files_by_name"])
    assert names == {
        "unit_positive.png",
        "unit_film_data.npz",
    }
    assert (tmp_path / "out" / "unit_manifest.json").exists()
    assert not (tmp_path / "out" / "unit_negative_view.png").exists()

    data = load_film_data(tmp_path / "out" / "unit_film_data.npz")
    assert data["positive_linear"].shape == (12, 18, 3)
    assert data["raw_scanner_linear"].shape == (12, 18, 3)
    assert data["raw_scanner_linear"].dtype == np.float32
    assert data["dye_density_ymc"].shape == (12, 18, 3)
    assert data["developed_crystals_per_um2"].shape == (12, 18, 3)
    assert data["absorbed_photons_per_um2"].shape == (3, 12, 18)
    assert data["halation_absorbed_photons_per_um2"].shape == (3, 12, 18)
    assert data["dye_order"].tolist() == ["yellow", "magenta", "cyan"]
    assert data["channel_order"].tolist() == ["R", "G", "B"]
    assert isinstance(data["metadata"], dict)
    assert data["metadata"]["schema"] == "film-sim.manifest.v3"
    assert data["metadata"]["cli"]["command"] == "unit-test"
    assert data["metadata"]["cli"]["gain"] == 1.5
    assert data["metadata"]["outputs"]["negative_preview"] is False
    assert np.allclose(data["positive_linear"], result.positive.linear, atol=1e-6)
    assert np.allclose(data["raw_scanner_linear"], result.raw_linear, atol=1e-6)
    assert np.allclose(data["dye_density_ymc"], result.dye_density_ymc, atol=1e-6)

    manifest = json.loads(
        (tmp_path / "out" / "unit_manifest.json").read_text(encoding="utf-8")
    )
    for name, info in manifest["files"].items():
        raw = (tmp_path / "out" / name).read_bytes()
        assert info["bytes"] == len(raw)
        assert info["sha256"] == hashlib.sha256(raw).hexdigest()
    ihdr, _ = _decode_png(tmp_path / "out" / "unit_positive.png")
    assert ihdr[2] == 16 and ihdr[3] == 2
    assert manifest["positive"]["auto_exposure"] is False
    assert manifest["positive"]["auto_white_balance"] is False
    assert "inversion" not in manifest

    # Adding the extra negative previews, then removing them again.
    written_neg = write_outputs(result, tmp_path / "out", stem="unit", negative=True)
    names_neg = set(written_neg["files_by_name"])
    assert names_neg == {
        "unit_positive.png",
        "unit_film_data.npz",
        "unit_negative_raw_16bit.png",
        "unit_negative_view.png",
    }
    ihdr_neg, _ = _decode_png(tmp_path / "out" / "unit_negative_raw_16bit.png")
    assert ihdr_neg[2] == 16 and ihdr_neg[3] == 2
    write_outputs(result, tmp_path / "out", stem="unit", negative=False)
    assert not (tmp_path / "out" / "unit_negative_raw_16bit.png").exists()
    assert not (tmp_path / "out" / "unit_negative_view.png").exists()


def test_write_outputs_rejects_nonfinite_extra_manifest(tmp_path):
    cfg = SimulationConfig(stock=STOCK, oversample=3)
    result = simulate(np.full((10, 15, 3), 0.18, dtype=np.float32), cfg)
    with pytest.raises(ValueError):
        write_outputs(
            result,
            tmp_path / "badmeta",
            stem="bad",
            extra_manifest={"cli": {"gain": np.float32("nan")}},
        )
    with pytest.raises(ValueError):
        write_outputs(result, tmp_path, stem="../escape")
