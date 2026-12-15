"""Bare raw input access.

Two input classes are supported:

1. **Scene-linear raw RGB** (``.npy`` / ``.npz``, floating point, values >= 0).
   This is the canonical, pipeline-free input: one linear scene exposure per
   pixel and channel.  0.18 is mid-grey; values above 1.0 are highlights.
   No processing of any kind is applied on load.

2. **Camera RAW files** (DNG, CR2, CR3, NEF, ARW, RAF, ORF, RW2, ...) through
   the optional :mod:`rawpy` dependency.  film-sim never calls
   ``rawpy.postprocess()``.  It reads the individual photosite values from the
   raw mosaic, applies only black-level subtraction, metadata white-balance
   gains and a bilinear CFA reconstruction.  There is no camera colour matrix,
   tone curve, gamma, denoise, sharpening, highlight recovery or auto
   brightness.  For a completely interpolation-free path, export the linear
   raw RGB yourself and use ``.npy``/``.npz``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.ndimage import convolve

_CANONICAL_KEYS = ("rgb", "scene_linear", "scene_linear_rgb", "raw", "image")
_CFA_KERNEL = np.array(
    [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], dtype=np.float64
)


@dataclass(frozen=True)
class RawDecodeOptions:
    """Minimal linear decode options for camera RAW mosaics."""

    white_balance: Literal["metadata", "daylight", "none"] = "metadata"
    gains_rgb: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if self.white_balance not in ("metadata", "daylight", "none"):
            raise ValueError("white_balance must be 'metadata', 'daylight' or 'none'")
        if self.gains_rgb is not None:
            values = tuple(float(v) for v in self.gains_rgb)
            if len(values) != 3 or not all(isfinite(v) and v > 0 for v in values):
                raise ValueError("gains_rgb must contain three finite positive numbers")


@dataclass
class RawFrame:
    """A loaded raw frame ready for exposure."""

    scene_linear_rgb: np.ndarray  # (H, W, 3) float32, R/G/B
    source: str
    kind: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CameraRawMosaic:
    """The untouched photosite lattice read from a camera RAW file."""

    mosaic: np.ndarray
    colors: np.ndarray
    cfa_pattern: tuple[int, ...]
    black_levels: tuple[float, float, float, float]
    white_levels: tuple[float, float, float, float]
    camera_whitebalance: tuple[float, float, float, float] | None
    daylight_whitebalance: tuple[float, float, float, float] | None
    color_desc: str
    sizes: dict[str, Any]
    rawpy_version: str


# ---------------------------------------------------------------------------
# Canonical scene-linear raw RGB
# ---------------------------------------------------------------------------


def _validate_scene_linear(arr: np.ndarray, origin: str) -> np.ndarray:
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"{origin}: expected shape (H, W, 3); got {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"{origin}: image must not be empty")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(
            f"{origin}: scene-linear raw RGB must be floating point, got {arr.dtype}. "
            "Integer/8-bit files are display code values, not bare scene-linear raw."
        )
    out = np.asarray(arr, dtype=np.float32)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{origin}: contains NaN or infinite values")
    if np.any(out < 0):
        raise ValueError(f"{origin}: contains negative radiance values")
    return out


def load_scene_linear_npy(path: str | Path) -> tuple[np.ndarray, dict[str, Any]]:
    """Load canonical scene-linear RGB from ``.npy`` or ``.npz`` without modification."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, allow_pickle=False)
        meta = {"container": "npy", "key": None}
    elif suffix == ".npz":
        with np.load(p, allow_pickle=False) as archive:
            keys = list(archive.files)
            key = next((k for k in _CANONICAL_KEYS if k in keys), None)
            if key is None:
                if len(keys) != 1:
                    raise ValueError(
                        f"{p.name}: npz must contain one array or a key named one of {_CANONICAL_KEYS}; found {keys}"
                    )
                key = keys[0]
            arr = archive[key]
            meta = {"container": "npz", "key": key}
    else:
        raise ValueError(f"{p.name}: canonical scene-linear input must be .npy or .npz")
    validated = _validate_scene_linear(arr, p.name)
    meta.update(
        {
            "source": str(p.resolve()),
            "stored_dtype": str(arr.dtype),
            "shape": list(arr.shape),
        }
    )
    return validated, meta


# ---------------------------------------------------------------------------
# Camera RAW mosaics
# ---------------------------------------------------------------------------


def _import_rawpy():
    try:
        import rawpy  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "Camera RAW input needs the optional 'rawpy' package. Install with: pip install 'film-sim[raw]'"
        ) from exc
    return rawpy


def load_camera_raw_mosaic(path: str | Path) -> CameraRawMosaic:
    """Read the visible photosite mosaic and calibration tags of a camera RAW file.

    No demosaicing, white balance, colour conversion or rendering is performed
    here; ``rawpy.postprocess`` is deliberately never called.
    """
    rawpy = _import_rawpy()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    try:
        with rawpy.imread(str(p)) as raw:
            mosaic = np.array(raw.raw_image_visible, copy=True)
            if mosaic.ndim != 2:
                raise ValueError(
                    f"{p.name}: RAW is not a flat 2-D Bayer mosaic (shape {mosaic.shape}); "
                    "sRAW/Foveon/linear DNG files are not supported. Export scene-linear RGB to .npy/.npz instead."
                )
            colors = np.array(raw.raw_colors_visible, copy=True)
            black = tuple(float(v) for v in raw.black_level_per_channel[:4])
            whites = raw.camera_white_level_per_channel
            if (
                whites is None
                or len(whites) < 4
                or any(float(v) <= 0 for v in whites[:4])
            ):
                single = float(raw.white_level)
                whites = (single, single, single, single)
            else:
                whites = tuple(float(v) for v in whites[:4])
            cam_wb = getattr(raw, "camera_whitebalance", None)
            day_wb = getattr(raw, "daylight_whitebalance", None)
            sizes_obj = raw.sizes
            try:
                sizes = dict(sizes_obj._asdict())
            except AttributeError:
                sizes = {
                    name: getattr(sizes_obj, name)
                    for name in dir(sizes_obj)
                    if not name.startswith("_")
                }
            raw_pattern = raw.raw_pattern
            if raw_pattern is None:
                pattern = tuple(int(v) for v in colors[:2, :2].flatten())
            else:
                pattern = tuple(int(v) for v in raw_pattern.flatten())
            desc = raw.color_desc
            if isinstance(desc, (bytes, bytearray)):
                desc = desc.decode("ascii", errors="replace")
            return CameraRawMosaic(
                mosaic=mosaic,
                colors=colors.astype(np.uint8, copy=False),
                cfa_pattern=pattern,
                black_levels=black,  # type: ignore[arg-type]
                white_levels=whites,  # type: ignore[arg-type]
                camera_whitebalance=tuple(float(v) for v in cam_wb[:4])
                if cam_wb is not None
                else None,  # type: ignore[arg-type]
                daylight_whitebalance=tuple(float(v) for v in day_wb[:4])
                if day_wb is not None
                else None,  # type: ignore[arg-type]
                color_desc=str(desc),
                sizes=sizes,
                rawpy_version=str(getattr(rawpy, "__version__", "unknown")),
            )
    except rawpy.LibRawError as exc:
        raise RuntimeError(f"could not read camera RAW {p.name}: {exc}") from exc


def _normalise_white_balance(
    wb: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    """Convert rawpy/LibRaw camera multipliers to linear gains normalised to G=1.

    LibRaw reports integer-style camera multipliers, e.g. ``(576, 256, 432, 256)``
    for a daylight NEF.  They must be divided by the green multiplier before
    use; treating 256 as a gain would overexpose the frame by ~8 stops.  G2 is
    optional in some metadata: when absent/zero it inherits the G gain.
    """
    if wb is None or len(wb) < 4:
        return None
    r, g, b, g2 = (float(v) for v in wb[:4])
    green = g if np.isfinite(g) and g > 0 else g2
    if (
        not (np.isfinite(r) and np.isfinite(green) and np.isfinite(b))
        or green <= 0
        or r <= 0
        or b <= 0
    ):
        return None
    second_green = g2 if np.isfinite(g2) and g2 > 0 else green
    return (r / green, 1.0, b / green, second_green / green)


def _resolve_gains(
    options: RawDecodeOptions,
    camera_whitebalance: tuple[float, float, float, float] | None,
    daylight_whitebalance: tuple[float, float, float, float] | None,
) -> tuple[tuple[float, float, float, float], str]:
    if options.gains_rgb is not None:
        r, g, b = (float(v) for v in options.gains_rgb)
        if not all(isfinite(v) and v > 0 for v in (r, g, b)):
            raise ValueError("gains_rgb must contain three finite positive numbers")
        return (r, g, b, g), "explicit_gains_rgb"
    if options.white_balance == "none":
        return (1.0, 1.0, 1.0, 1.0), "none"
    use_daylight = options.white_balance == "daylight"
    wb = daylight_whitebalance if use_daylight else camera_whitebalance
    source_name = "daylight_whitebalance" if use_daylight else "camera_whitebalance"
    gains = _normalise_white_balance(wb)
    if gains is None:
        gains = _normalise_white_balance(
            daylight_whitebalance if not use_daylight else camera_whitebalance
        )
        source_name = "fallback_whitebalance"
    if gains is None:
        return (1.0, 1.0, 1.0, 1.0), "none_available"
    return gains, source_name


def normalize_cfa_mosaic(
    mosaic: np.ndarray,
    colors: np.ndarray,
    black_levels: tuple[float, float, float, float] | list[float],
    white_levels: tuple[float, float, float, float] | list[float],
    gains: tuple[float, float, float, float] | list[float],
) -> np.ndarray:
    """Black-subtract, scale by white level and apply linear channel gains.

    Values are not clipped at the white level: scene highlights above the
    nominal white point stay above 1.0 so film exposure latitude can record
    them.  Only negative values after black subtraction are clamped to zero.
    """
    m = np.asarray(mosaic)
    c = np.asarray(colors, dtype=np.intp)
    if m.shape != c.shape:
        raise ValueError(
            f"mosaic shape {m.shape} and CFA colour map shape {c.shape} differ"
        )
    if m.size == 0:
        raise ValueError("mosaic must not be empty")
    if c.min() < 0 or c.max() > 3:
        raise ValueError("CFA colour indices must be in 0..3 (R, G1, B, G2)")
    black = np.asarray(black_levels, dtype=np.float64)
    white = np.asarray(white_levels, dtype=np.float64)
    gain = np.asarray(gains, dtype=np.float64)
    for name, arr in (
        ("black_levels", black),
        ("white_levels", white),
        ("gains", gain),
    ):
        if arr.shape != (4,):
            raise ValueError(f"{name} must have four values")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{name} must contain finite values")
    span = white - black
    if np.any(span <= 0):
        raise ValueError("white_levels must exceed black_levels for every CFA channel")
    if np.any(gain <= 0):
        raise ValueError("gains must be positive")
    norm = (m.astype(np.float64) - black[c]) / span[c] * gain[c]
    return np.maximum(norm, 0.0).astype(np.float32)


def bilinear_cfa_reconstruct(
    normalized_mosaic: np.ndarray, colors: np.ndarray
) -> np.ndarray:
    """Bilinear RGB reconstruction of a Bayer-like CFA mosaic.

    Known photosites keep their exact sample.  Missing samples are a
    normalised bilinear average of the nearest photosites of that colour.
    This is deliberately the simplest spatial reconstruction, not a
    computational-photography demosaic.
    """
    m = np.asarray(normalized_mosaic, dtype=np.float32)
    c = np.asarray(colors)
    if m.shape != c.shape:
        raise ValueError(
            f"mosaic shape {m.shape} and CFA colour map shape {c.shape} differ"
        )
    if m.ndim != 2:
        raise ValueError("bilinear CFA reconstruction expects a 2-D mosaic")
    maps = (c == 0, (c == 1) | (c == 3), c == 2)
    out = np.empty((m.shape[0], m.shape[1], 3), dtype=np.float32)
    for idx, mask in enumerate(maps):
        if not np.any(mask):
            raise ValueError(
                f"CFA colour map has no photosites for channel index {idx}"
            )
        known = np.where(mask, m, 0.0).astype(np.float64)
        weight = mask.astype(np.float64)
        num = convolve(known, _CFA_KERNEL, mode="reflect")
        den = convolve(weight, _CFA_KERNEL, mode="reflect")
        interp = num / np.maximum(den, 1e-12)
        # Slight smoothing of known sites is avoided by keeping the original
        # photosite value wherever the channel is actually sampled.
        out[:, :, idx] = np.where(mask, m, interp).astype(np.float32)
    return out


def _source_metadata(path: Path, kind: str, extra: dict[str, Any]) -> dict[str, Any]:
    return {"path": str(path.resolve()), "kind": kind, **extra}


def load_camera_raw(
    path: str | Path, options: RawDecodeOptions | None = None
) -> RawFrame:
    """Load a camera RAW file as scene-linear RGB without camera rendering."""
    opts = options or RawDecodeOptions()
    p = Path(path)
    mosaic = load_camera_raw_mosaic(p)
    gains, gain_source = _resolve_gains(
        opts, mosaic.camera_whitebalance, mosaic.daylight_whitebalance
    )
    normalized = normalize_cfa_mosaic(
        mosaic.mosaic, mosaic.colors, mosaic.black_levels, mosaic.white_levels, gains
    )
    rgb = _validate_scene_linear(
        bilinear_cfa_reconstruct(normalized, mosaic.colors), p.name
    )
    metadata = _source_metadata(
        p,
        "camera-raw-mosaic",
        {
            "raw_mosaic_shape": list(mosaic.mosaic.shape),
            "raw_mosaic_dtype": str(mosaic.mosaic.dtype),
            "cfa_pattern_2x2": list(mosaic.cfa_pattern),
            "black_levels": list(mosaic.black_levels),
            "white_levels": list(mosaic.white_levels),
            "camera_whitebalance": list(mosaic.camera_whitebalance)
            if mosaic.camera_whitebalance
            else None,
            "daylight_whitebalance": list(mosaic.daylight_whitebalance)
            if mosaic.daylight_whitebalance
            else None,
            "applied_gains_rg_g2": list(gains),
            "white_balance_source": gain_source,
            "color_desc": mosaic.color_desc,
            "rawpy_version": mosaic.rawpy_version,
            "postprocess_called": False,
            "decode": "black subtraction + white-level scaling + linear channel gains + bilinear CFA reconstruction",
        },
    )
    return RawFrame(
        scene_linear_rgb=rgb,
        source=str(p.resolve()),
        kind="camera-raw-mosaic",
        metadata=metadata,
    )


def peek_frame_shape(path: str | Path) -> tuple[int, int]:
    """Return (height, width) without the full RGB decode where possible."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, mmap_mode="r", allow_pickle=False)
        return int(arr.shape[0]), int(arr.shape[1])
    if suffix == ".npz":
        with np.load(p, allow_pickle=False) as archive:
            key = next((k for k in _CANONICAL_KEYS if k in archive.files), None)
            if key is None:
                if len(archive.files) != 1:
                    raise ValueError(
                        f"{p.name}: npz must contain one array or a key named one of {_CANONICAL_KEYS}"
                    )
                key = archive.files[0]
            shape = archive[key].shape
        return int(shape[0]), int(shape[1])
    mosaic = load_camera_raw_mosaic(p)
    return int(mosaic.mosaic.shape[0]), int(mosaic.mosaic.shape[1])


def validate_crop(crop: tuple[int, int, int, int], shape: tuple[int, int]) -> None:
    """Validate ``(x, y, width, height)`` against an input ``(height, width)``."""
    h, w = shape
    x, y, cw, ch = crop
    if x < 0 or y < 0 or cw < 1 or ch < 1:
        raise ValueError("crop requires X>=0, Y>=0, W>=1, H>=1")
    if x + cw > w or y + ch > h:
        raise ValueError(f"crop X,Y,W,H={crop} exceeds frame size {(w, h)} (W,H)")


def apply_crop(rgb: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    """Crop an RGB array using ``(x, y, width, height)``."""
    h, w = rgb.shape[:2]
    validate_crop(crop, (h, w))
    x, y, cw, ch = crop
    return np.ascontiguousarray(rgb[y : y + ch, x : x + cw])


def load_raw_frame(
    path: str | Path, options: RawDecodeOptions | None = None
) -> RawFrame:
    """Load either canonical scene-linear RGB or a camera RAW file."""
    p = Path(path)
    if p.suffix.lower() in (".npy", ".npz"):
        rgb, meta = load_scene_linear_npy(p)
        return RawFrame(
            scene_linear_rgb=rgb,
            source=str(p.resolve()),
            kind="scene-linear-rgb",
            metadata=_source_metadata(
                p, "scene-linear-rgb", {k: v for k, v in meta.items() if k != "source"}
            ),
        )
    return load_camera_raw(p, options)


def inspect_raw(path: str | Path) -> dict[str, Any]:
    """Return a JSON-friendly description of the bare pixel data in a raw file."""
    p = Path(path)
    if p.suffix.lower() in (".npy", ".npz"):
        rgb, meta = load_scene_linear_npy(p)
        return {
            "path": str(p.resolve()),
            "kind": "scene-linear-rgb",
            "shape": list(rgb.shape),
            "dtype": str(rgb.dtype),
            "channel_order": ["R", "G", "B"],
            "min_rgb": [float(v) for v in rgb.min(axis=(0, 1))],
            "mean_rgb": [float(v) for v in rgb.mean(axis=(0, 1))],
            "max_rgb": [float(v) for v in rgb.max(axis=(0, 1))],
            "processing": "none (linear scene values loaded as stored)",
            **{k: v for k, v in meta.items() if k not in ("shape", "stored_dtype")},
        }
    mosaic = load_camera_raw_mosaic(p)
    return {
        "path": str(p.resolve()),
        "kind": "camera-raw-mosaic",
        "mosaic_shape": list(mosaic.mosaic.shape),
        "mosaic_dtype": str(mosaic.mosaic.dtype),
        "cfa_pattern_2x2": list(mosaic.cfa_pattern),
        "cfa_colour_counts": {
            "R": int(np.sum(mosaic.colors == 0)),
            "G": int(np.sum((mosaic.colors == 1) | (mosaic.colors == 3))),
            "B": int(np.sum(mosaic.colors == 2)),
        },
        "mosaic_min": int(np.min(mosaic.mosaic)),
        "mosaic_max": int(np.max(mosaic.mosaic)),
        "black_levels": list(mosaic.black_levels),
        "white_levels": list(mosaic.white_levels),
        "camera_whitebalance": list(mosaic.camera_whitebalance)
        if mosaic.camera_whitebalance
        else None,
        "daylight_whitebalance": list(mosaic.daylight_whitebalance)
        if mosaic.daylight_whitebalance
        else None,
        "color_desc": mosaic.color_desc,
        "rawpy_version": mosaic.rawpy_version,
        "postprocess_called": False,
        "processing": "raw mosaic only; inspect does not interpolate or render",
    }
