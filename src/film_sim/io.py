"""Output files: raw negative arrays, PNG previews, optional positive, manifest.

PNG writing is implemented directly with ``zlib`` and ``struct`` so that
16-bit RGB output does not depend on an imaging library (Pillow does not
currently write 16-bit three-channel PNGs).
"""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from .scan import linear_to_uint16, srgb_oetf, srgb_oetf_uint16
from .simulate import SimulationResult, to_jsonable

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag)
    crc = zlib.crc32(data, crc)
    return (
        struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc & 0xFFFFFFFF)
    )


def write_png_rgb(path: str | Path, array: np.ndarray) -> None:
    """Write an 8-bit or 16-bit RGB PNG without ancillary chunks.

    ``array`` must be (H, W, 3) with dtype uint8 or uint16.  Rows use filter
    type 0 (None), which keeps the encoder trivial and byte-exact.
    """
    arr = np.asarray(array)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"PNG RGB array must have shape (H, W, 3); got {arr.shape}")
    if arr.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"PNG RGB array must be uint8 or uint16; got {arr.dtype}")
    h, w, _ = arr.shape
    if h < 1 or w < 1:
        raise ValueError("PNG image must not be empty")
    bit_depth = 8 if arr.dtype == np.uint8 else 16
    # IHDR: width, height, bit depth, colour type 2 (truecolour), compression, filter, interlace
    ihdr = struct.pack(">IIBBBBB", w, h, bit_depth, 2, 0, 0, 0)

    if bit_depth == 16:
        rows = [b"\x00" + arr[y].astype(">u2", copy=False).tobytes() for y in range(h)]
    else:
        rows = [b"\x00" + arr[y].tobytes() for y in range(h)]
    compressed = zlib.compress(b"".join(rows), level=6)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        handle.write(_PNG_SIGNATURE)
        handle.write(_png_chunk(b"IHDR", ihdr))
        handle.write(_png_chunk(b"IDAT", compressed))
        handle.write(_png_chunk(b"IEND", b""))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_scan_uint16(raw_linear: np.ndarray) -> np.ndarray:
    """Bare negative scan quantised linearly to 16 bits (no gamma, no curve)."""
    return linear_to_uint16(raw_linear)


def negative_view_uint8(raw_linear: np.ndarray) -> np.ndarray:
    """Display-only 8-bit preview of the raw negative (sRGB transfer function only)."""
    return np.round(srgb_oetf(raw_linear) * 255.0).astype(np.uint8)


def positive_uint16(positive_linear: np.ndarray) -> np.ndarray:
    """Display-encoded 16-bit inverted positive (sRGB transfer function only)."""
    return srgb_oetf_uint16(positive_linear)


def write_outputs(
    result: SimulationResult,
    output_dir: str | Path,
    *,
    stem: str = "render",
    extra_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write every output for a simulation and return the paths dictionary.

    Files written
    -------------
    ``<stem>_raw_negative.npz``   float32 per-pixel raw scanner, densities, dye fields
    ``<stem>_negative_raw_16bit.png``  linear 16-bit raw scan (no gamma/curve)
    ``<stem>_negative_view.png``  8-bit display-transfer preview of the negative
    ``<stem>_positive.png``       only when ``config.inverted``; 16-bit sRGB positive
    ``<stem>_positive.npz``       only when ``config.inverted``; float32 positive + estimated dyes
    ``<stem>_manifest.json``      parameters, audit matrices and SHA-256 hashes

    A negative-only render removes stale ``<stem>_positive.*`` files from an
    earlier inverted render with the same stem so old files cannot sit beside a
    manifest that does not list them.
    """
    if "/" in stem or "\\" in stem or stem in ("", ".", ".."):
        raise ValueError(
            "stem must be a plain file-name prefix without path separators"
        )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if result.inversion is None:
        for stale in (out / f"{stem}_positive.png", out / f"{stem}_positive.npz"):
            if stale.is_file():
                stale.unlink()

    base_manifest = dict(result.manifest)
    if extra_manifest:
        base_manifest.update(to_jsonable(extra_manifest))
    meta_json = json.dumps(
        base_manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    paths: dict[str, Path] = {}

    raw_path = out / f"{stem}_raw_negative.npz"
    np.savez_compressed(
        raw_path,
        raw_scanner_linear=np.asarray(result.raw_linear, dtype=np.float32),
        status_density=np.asarray(result.status_density, dtype=np.float32),
        dye_density_ymc=np.asarray(result.dye_density_ymc, dtype=np.float32),
        developed_crystals_per_um2=np.asarray(
            result.developed_crystals_per_um2, dtype=np.float32
        ),
        absorbed_photons_per_um2=np.asarray(result.exposure.total, dtype=np.float32),
        halation_absorbed_photons_per_um2=np.asarray(
            result.exposure.halation, dtype=np.float32
        ),
        dye_order=np.array(["yellow", "magenta", "cyan"]),
        channel_order=np.array(["R", "G", "B"]),
        metadata_json=np.array(meta_json),
    )
    paths["raw_negative_npz"] = raw_path

    raw_png = out / f"{stem}_negative_raw_16bit.png"
    write_png_rgb(raw_png, raw_scan_uint16(result.raw_linear))
    paths["negative_raw_16bit_png"] = raw_png

    view_png = out / f"{stem}_negative_view.png"
    write_png_rgb(view_png, negative_view_uint8(result.raw_linear))
    paths["negative_view_png"] = view_png

    if result.inversion is not None:
        pos_png = out / f"{stem}_positive.png"
        write_png_rgb(pos_png, positive_uint16(result.inversion.positive_linear))
        paths["positive_png"] = pos_png

        pos_npz = out / f"{stem}_positive.npz"
        np.savez_compressed(
            pos_npz,
            positive_linear=np.asarray(
                result.inversion.positive_linear, dtype=np.float32
            ),
            estimated_dye_density_ymc=np.asarray(
                result.inversion.estimated_dye_density, dtype=np.float32
            ),
            dye_order=np.array(["yellow", "magenta", "cyan"]),
            channel_order=np.array(["R", "G", "B"]),
            metadata_json=np.array(meta_json),
        )
        paths["positive_npz"] = pos_npz

    manifest = dict(base_manifest)
    manifest["files"] = {
        path.name: {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        for path in sorted(paths.values(), key=lambda p: p.name)
    }
    manifest_path = out / f"{stem}_manifest.json"
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
    manifest_path.write_text(manifest_text + "\n", encoding="utf-8")

    paths["manifest"] = manifest_path
    return {
        "directory": str(out.resolve()),
        "files": {key: str(path.resolve()) for key, path in paths.items()},
        "files_by_name": manifest["files"],
    }


def load_raw_negative(path: str | Path) -> dict[str, Any]:
    """Load a raw-negative NPZ produced by :func:`write_outputs`.

    Returns a dict of arrays; ``metadata_json`` is decoded to a dict under the
    key ``"metadata"`` while every other key is returned untouched.
    """
    with np.load(Path(path), allow_pickle=False) as archive:
        data: dict[str, Any] = {key: archive[key] for key in archive.files}
    if "metadata_json" in data:
        data["metadata"] = json.loads(str(data.pop("metadata_json")))
    return data
