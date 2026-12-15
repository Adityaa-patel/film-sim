"""Scanner physics, fixed negative inversion, PNG encoding and raw outputs."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from dataclasses import replace

import numpy as np
import pytest

from film_sim import SimulationConfig, get_stock, simulate
from film_sim.io import load_raw_negative, write_outputs, write_png_rgb
from film_sim.scan import (
    invert_negative,
    linear_to_uint16,
    scanner_crosstalk_matrix,
    scanner_density,
    scanner_raw_linear,
    srgb_eotf,
    srgb_oetf,
    srgb_oetf_uint16,
    unexposed_raw_linear,
    unexposed_status_density,
)
from film_sim.spectral import build_spectral_model

MODEL = build_spectral_model(
    get_stock("generic400"), SimulationConfig(stock=get_stock("generic400")).spectral
)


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


def test_unexposed_processed_film_is_orange_and_matches_reference():
    raw = np.zeros((4, 4, 3), dtype=np.float32)
    out = scanner_raw_linear(raw, MODEL)
    reference = unexposed_raw_linear(MODEL)
    assert np.allclose(out, reference[None, None, :], atol=1e-6)
    # Orange mask: red transmits most, green less, blue least.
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
        "yellow": (1.0, 0.0, 0.0, 2),  # mainly reduces scanner B
        "magenta": (0.0, 1.0, 0.0, 1),  # mainly reduces scanner G
        "cyan": (0.0, 0.0, 1.0, 0),  # mainly reduces scanner R
    }
    for name, (y, m, c, channel) in cases.items():
        raw = scanner_raw_linear(_uniform_density(y, m, c), MODEL).mean(axis=(0, 1))
        drop = raw0 - raw
        assert drop[channel] > 0.5 * np.sum(drop), name
        assert drop[channel] == max(drop), name
        # More density transmits less light in every channel.
        raw_more = scanner_raw_linear(
            _uniform_density(2 * y, 2 * m, 2 * c), MODEL
        ).mean(axis=(0, 1))
        assert np.all(raw_more < raw)


def test_scanner_crosstalk_matrix_and_inversion_are_well_formed():
    mtx = scanner_crosstalk_matrix(MODEL)
    assert mtx.shape == (3, 3)
    assert np.all(mtx > 0)
    # Diagonal terms (yellow->B, magenta->G, cyan->R) dominate.
    diag = mtx[np.arange(3), [2, 1, 0]]
    assert np.argmax(mtx, axis=1).tolist() == [2, 1, 0]
    assert np.all(diag > 0.35)
    for row in range(3):
        off = np.delete(mtx[row], [2, 1, 0][row])
        assert diag[row] > 1.5 * np.max(off)
    inverse = np.linalg.pinv(mtx)
    assert np.allclose(mtx @ inverse, np.eye(3), atol=1e-9)
    with pytest.raises(ValueError):
        scanner_raw_linear(np.ones((2, 2, 3), dtype=np.float32) * -1, MODEL)
    with pytest.raises(ValueError):
        scanner_raw_linear(np.ones((2, 2), dtype=np.float32), MODEL)


def test_fixed_inversion_maps_dye_density_to_positive_order():
    # Tiles encoded as negative dye densities (Y, M, C): bright scene = high density.
    tiles = np.array(
        [
            [0.0, 0.0, 0.0],  # black
            [0.70, 0.70, 0.70],  # neutral mid-grey
            [2.20, 2.20, 2.20],  # white
            [0.05, 0.05, 1.40],  # red scene (strong cyan dye)
            [0.05, 1.40, 0.05],  # green scene (strong magenta dye)
            [1.40, 0.05, 0.05],  # blue scene (strong yellow dye)
        ],
        dtype=np.float32,
    )
    size = 8
    pigment = np.zeros((size, len(tiles) * size, 3), dtype=np.float32)
    for i, t in enumerate(tiles):
        pigment[:, i * size : (i + 1) * size, :] = t
    raw = scanner_raw_linear(pigment, MODEL)
    inv = invert_negative(raw, MODEL)
    pos = inv.positive_linear
    means = [
        pos[:, i * size : (i + 1) * size, :].mean(axis=(0, 1))
        for i in range(len(tiles))
    ]
    black, mid, white, red, green, blue = means
    # Monotonic tone: black < mid < white.
    assert np.all(black < 0.02)
    assert 0.10 < np.mean(mid) < 0.35
    assert np.all(white > 0.45)
    assert np.all(white > mid) and np.all(mid > black)
    # Complementary colour recovery (channels are R, G, B).
    assert red[0] > 1.8 * max(red[1], red[2])
    assert green[1] > 1.8 * max(green[0], green[2])
    assert blue[2] > 1.8 * max(blue[0], blue[1])
    # Estimated dye densities are non-negative and close to input away from gamut edges.
    assert np.all(inv.estimated_dye_density >= 0)
    assert np.allclose(inv.estimated_dye_density[0, 0], tiles[0], atol=0.03)
    # The one-step linear dye unmixing is accurate at low/mid density and
    # compresses high densities; the positive remains correctly ordered.
    assert np.allclose(inv.estimated_dye_density[0, 2 * size], tiles[2], atol=0.7)
    assert np.all(inv.estimated_dye_density[0, 2 * size] > 1.3)
    assert inv.print_contrast == 1.25 and inv.white_density == 2.4
    assert pos.dtype == np.float64 and pos.min() >= 0.0 and pos.max() <= 1.0


def test_inversion_uses_no_image_statistics():
    model = MODEL
    patch = _uniform_density(0.7, 0.7, 0.7, 4, 4)
    raw_patch = scanner_raw_linear(patch, model)
    # Same patch beside a black region or beside a very bright region.
    dark_ctx = np.concatenate(
        [np.zeros((4, 4, 3), dtype=np.float32), patch + 0.0], axis=1
    )
    # Make the two halves separately: left = zeros, right = patch values.
    for i in range(4):
        for j in range(3):
            dark_ctx[:, i, j] = 0.0
            dark_ctx[:, 4 + i, j] = patch[0, 0, j]
    bright_ctx = np.concatenate(
        [np.full((4, 4, 3), 3.0, dtype=np.float32), patch], axis=1
    )
    p1 = invert_negative(scanner_raw_linear(dark_ctx, model), model).positive_linear
    p2 = invert_negative(scanner_raw_linear(bright_ctx, model), model).positive_linear
    assert np.allclose(p1[:, 4:, :], p2[:, 4:, :], atol=1e-12)
    # And the isolated patch gives the same answer again.
    p3 = invert_negative(raw_patch, model).positive_linear
    assert np.allclose(p1[:, 4:, :], p3, atol=1e-12)


def test_srgb_transfer_and_quantisation():
    x = np.linspace(0, 1, 101)
    assert np.allclose(srgb_eotf(srgb_oetf(x)), x, atol=1e-9)
    assert srgb_oetf(0.0) == 0.0 and srgb_oetf(1.0) == pytest.approx(1.0)
    q = srgb_oetf_uint16(np.array([[[0.0, 0.18, 1.0]]]))
    assert q.dtype == np.uint16 and q[0, 0, 0] == 0 and q[0, 0, 2] == 65535
    lin = linear_to_uint16(np.array([[[-1.0, 0.5, 2.0]]]))
    assert lin[0, 0, 0] == 0 and lin[0, 0, 2] == 65535
    assert abs(int(lin[0, 0, 1]) - round(0.5 * 65535)) <= 1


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


def test_write_outputs_and_raw_npz_access(tmp_path):
    stock = get_stock("generic400")
    cfg = SimulationConfig(stock=stock, oversample=3, seed=4, inverted=True)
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
        "unit_raw_negative.npz",
        "unit_negative_raw_16bit.png",
        "unit_negative_view.png",
        "unit_positive.npz",
        "unit_positive.png",
    }
    assert (tmp_path / "out" / "unit_manifest.json").exists()
    for info in written["files_by_name"].values():
        assert info["bytes"] > 0 and len(info["sha256"]) == 64

    raw = load_raw_negative(tmp_path / "out" / "unit_raw_negative.npz")
    assert raw["raw_scanner_linear"].shape == (12, 18, 3)
    assert raw["raw_scanner_linear"].dtype == np.float32
    assert raw["dye_density_ymc"].shape == (12, 18, 3)
    assert raw["developed_crystals_per_um2"].shape == (12, 18, 3)
    assert raw["absorbed_photons_per_um2"].shape == (3, 12, 18)
    assert raw["halation_absorbed_photons_per_um2"].shape == (3, 12, 18)
    assert raw["dye_order"].tolist() == ["yellow", "magenta", "cyan"]
    assert raw["channel_order"].tolist() == ["R", "G", "B"]
    assert isinstance(raw["metadata"], dict)
    assert raw["metadata"]["schema"] == "film-sim.manifest.v2"
    # The embedded per-pixel metadata now matches the sidecar manifest,
    # including caller provenance passed through extra_manifest.
    assert raw["metadata"]["cli"]["command"] == "unit-test"
    assert raw["metadata"]["cli"]["gain"] == 1.5
    assert np.allclose(raw["raw_scanner_linear"], result.raw_linear, atol=1e-6)
    assert np.allclose(raw["dye_density_ymc"], result.dye_density_ymc, atol=1e-6)

    # Positive NPZ carries individual-pixel inverted data.
    pos = np.load(tmp_path / "out" / "unit_positive.npz", allow_pickle=False)
    assert pos["positive_linear"].shape == (12, 18, 3)
    assert pos["estimated_dye_density_ymc"].shape == (12, 18, 3)
    assert np.allclose(
        pos["positive_linear"], result.inversion.positive_linear, atol=1e-6
    )

    # Manifest hashes match files on disk, and 16-bit raw PNG really is 16-bit.
    manifest = json.loads(
        (tmp_path / "out" / "unit_manifest.json").read_text(encoding="utf-8")
    )
    for name, info in manifest["files"].items():
        data = (tmp_path / "out" / name).read_bytes()
        assert info["bytes"] == len(data)
        assert info["sha256"] == hashlib.sha256(data).hexdigest()
    ihdr, _ = _decode_png(tmp_path / "out" / "unit_negative_raw_16bit.png")
    assert ihdr[2] == 16 and ihdr[3] == 2
    ihdr_pos, _ = _decode_png(tmp_path / "out" / "unit_positive.png")
    assert ihdr_pos[2] == 16 and ihdr_pos[3] == 2
    assert manifest["cli"]["command"] == "unit-test"
    assert manifest["inversion"]["auto_exposure"] is False
    assert manifest["inversion"]["auto_white_balance"] is False


def test_write_outputs_without_inversion_leaves_negative_only(tmp_path):
    cfg = SimulationConfig(stock=get_stock("generic400"), oversample=3)
    rgb = np.full((10, 15, 3), 0.18, dtype=np.float32)
    # First write an inverted render with this stem, then render it negative-only.
    # The stale positives must be removed so they are not mistaken for output.
    inverted = simulate(rgb, replace(cfg, inverted=True))
    write_outputs(inverted, tmp_path, stem="neg")
    assert (tmp_path / "neg_positive.png").exists()
    assert (tmp_path / "neg_positive.npz").exists()

    result = simulate(rgb, cfg)
    written = write_outputs(result, tmp_path, stem="neg")
    names = set(written["files_by_name"])
    assert "neg_positive.png" not in names and "neg_positive.npz" not in names
    assert not (tmp_path / "neg_positive.png").exists()
    assert not (tmp_path / "neg_positive.npz").exists()
    assert {
        "neg_raw_negative.npz",
        "neg_negative_raw_16bit.png",
        "neg_negative_view.png",
    } <= names
    assert (
        "neg_manifest.json" not in names and (tmp_path / "neg_manifest.json").exists()
    )
    with pytest.raises(ValueError):
        write_outputs(result, tmp_path, stem="../escape")


def test_inversion_and_manifest_reject_invalid_values(tmp_path):
    cfg = SimulationConfig(stock=get_stock("generic400"), oversample=3)
    result = simulate(np.full((10, 15, 3), 0.18, dtype=np.float32), cfg)
    raw = np.full((4, 4, 3), 0.5, dtype=np.float32)
    bad_nan = raw.copy()
    bad_nan[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        invert_negative(bad_nan, MODEL)
    with pytest.raises(ValueError, match="non-negative"):
        invert_negative(-raw, MODEL)
    with pytest.raises(ValueError, match="finite"):
        invert_negative(raw, MODEL, print_contrast=float("nan"))
    # Non-finite extra manifest data is rejected instead of writing NaN tokens.
    with pytest.raises(ValueError):
        write_outputs(
            result,
            tmp_path / "badmeta",
            stem="bad",
            extra_manifest={"cli": {"gain": np.float32("nan")}},
        )
    # scanner_density clips underflow only; transmittance above 1 is not clamped.
    assert scanner_density(np.array([2.0, 0.0]))[0] == pytest.approx(-np.log10(2.0))
    assert np.isfinite(scanner_density(np.array([0.0]))[0])
