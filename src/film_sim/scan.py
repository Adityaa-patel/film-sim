"""Negative scanning and fixed positive rendering.

The scanner measures light transmitted by the processed negative: Beer-Lambert
attenuation by yellow, magenta and cyan dye clouds plus the support/orange
mask, integrated against a 5500 K illuminant and three broadband R/G/B
responses.  That raw negative data is kept per pixel.

The primary positive image is rendered from the simulated dye densities with a
fixed print transform: complementary dye mapping (C->R, M->G, B->Y), a neutral
mid-grey calibration derived from the stock at 0.18 raw, a print contrast curve
and a mild saturation step.  All constants are fixed per stock/spectrum; no
image statistics enter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import FilmStock
from .crystals import expected_dye_density
from .spectral import SpectralModel

LN10 = float(np.log(10.0))
_TINY = 1e-12
_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


_LOOKS = {
    "natural": {"print_contrast": 1.25, "mid_target": 0.18, "saturation": 1.20},
    # A fixed, more graphic print look. It is intentionally less literal than
    # `natural`: more contrast and chroma, still no per-image statistics.
    "cinematic": {"print_contrast": 1.35, "mid_target": 0.19, "saturation": 1.55},
}


@dataclass(frozen=True)
class PositiveResult:
    """Primary positive rendering and the fixed calibration used for it."""

    linear: np.ndarray
    look: str
    calibration_dye_ymc: tuple[float, float, float]
    white_density_rgb: tuple[float, float, float]
    print_contrast: float
    mid_target: float
    saturation: float


def _scanner_kernel(model: SpectralModel) -> np.ndarray:
    """Weights W[c, lambda] = scanner response * transmittance of mask/support."""
    mask_t = 10.0 ** (-model.mask_density)
    return model.scanner_response * mask_t[None, :] * model.weights_nm[None, :]


def scanner_raw_linear(
    dye_density_ymc: np.ndarray,
    model: SpectralModel,
) -> np.ndarray:
    """Linear scanner RGB transmittance of the processed negative.

    Parameters
    ----------
    dye_density_ymc : (H, W, 3)
        Decadic optical density at the peak of each image dye, layer order
        Y, M, C.  Values must be non-negative.
    """
    d = np.asarray(dye_density_ymc, dtype=np.float32)
    if d.ndim != 3 or d.shape[2] != 3:
        raise ValueError(f"dye density must have shape (H, W, 3); got {d.shape}")
    if not np.all(np.isfinite(d)):
        raise ValueError("dye density contains NaN or infinite values")
    if np.any(d < 0):
        raise ValueError("dye density must be non-negative")

    kernel = _scanner_kernel(model)  # (3, L)
    spectra = model.dye_spectra.astype(np.float32)  # (3, L) Y, M, C
    h, w, _ = d.shape
    acc = np.zeros((3, h, w), dtype=np.float64)
    d0, d1, d2 = d[:, :, 0], d[:, :, 1], d[:, :, 2]

    # Each wavelength is a scalar attenuation of the three dye-density maps,
    # so the full spectral cube never needs to be materialised.
    for l_idx in range(model.lam_nm.size):
        attenuation = (
            d0 * spectra[0, l_idx] + d1 * spectra[1, l_idx] + d2 * spectra[2, l_idx]
        )
        ten = np.exp(np.float32(-LN10) * attenuation).astype(np.float32, copy=False)
        acc[0] += kernel[0, l_idx] * ten
        acc[1] += kernel[1, l_idx] * ten
        acc[2] += kernel[2, l_idx] * ten

    return np.moveaxis(acc, 0, -1).astype(np.float32)


def unexposed_raw_linear(model: SpectralModel) -> np.ndarray:
    """Scanner RGB of fully unexposed, processed film (support + orange mask)."""
    return np.sum(_scanner_kernel(model), axis=1).astype(np.float64)


def scanner_density(raw_linear: np.ndarray) -> np.ndarray:
    """Decadic status density: -log10(transmittance), clipped only at underflow."""
    return -np.log10(np.maximum(np.asarray(raw_linear, dtype=np.float64), _TINY))


def unexposed_status_density(model: SpectralModel) -> np.ndarray:
    """Status density of unexposed film (support + orange mask)."""
    return -np.log10(np.clip(unexposed_raw_linear(model), _TINY, None))


def neutral_reference_dye_density(
    stock: FilmStock,
    model: SpectralModel,
    reference_raw: float = 0.18,
) -> tuple[float, float, float]:
    """Noiseless dye density (Y, M, C) for a neutral raw patch at mid-grey.

    Uses the stock's ISO exposure scale without any exposure trim so the
    positive calibration stays fixed when `--exposure-stops` changes.
    """
    if not np.isfinite(reference_raw) or reference_raw <= 0:
        raise ValueError("reference_raw must be finite and > 0")
    k0 = (78.0 / stock.iso) * 4090.0
    values: list[float] = []
    for layer_index in range(3):
        fraction = float(
            np.sum(model.direct_absorption[layer_index])
            + np.sum(model.halation_absorption[layer_index])
        )
        absorbed = reference_raw * k0 * fraction
        values.append(float(expected_dye_density(absorbed, stock, layer_index)))
    return (values[0], values[1], values[2])


def render_positive(
    dye_density_ymc: np.ndarray,
    stock: FilmStock,
    model: SpectralModel,
    *,
    look: str = "natural",
    print_contrast: float | None = None,
    mid_target: float | None = None,
    saturation: float | None = None,
    reference_raw: float = 0.18,
) -> PositiveResult:
    """Render the primary positive image from the simulated dye densities.

    ``look="natural"`` is the calibrated print rendering. ``look="cinematic"``
    uses a fixed, more graphic print with more contrast and chroma. Both use
    the same physics; explicit parameter overrides are available for
    calibration tests.

    The transform is fixed for a given stock and spectrum:

    * Complementary mapping: cyan -> red, magenta -> green, yellow -> blue.
    * Per-channel white point from the noiseless neutral mid-grey reference,
      so neutral scene areas stay neutral instead of picking up the film
      layers' small speed differences.
    * Print contrast: ``clip(dye / white, 0, 1) ** print_contrast``.
    * Chroma scaling around Rec.709 luminance (``saturation``).

    No per-image statistics, histograms or auto-exposure are used.
    """
    if look not in _LOOKS:
        raise ValueError("look must be 'natural' or 'cinematic'")
    selected = _LOOKS[look]
    contrast = selected["print_contrast"] if print_contrast is None else print_contrast
    target = selected["mid_target"] if mid_target is None else mid_target
    chroma = selected["saturation"] if saturation is None else saturation

    d = np.asarray(dye_density_ymc, dtype=np.float64)
    if d.ndim != 3 or d.shape[2] != 3:
        raise ValueError(f"dye density must have shape (H, W, 3); got {d.shape}")
    if not np.all(np.isfinite(d)) or np.any(d < 0):
        raise ValueError("dye density must be finite and non-negative")
    params = (contrast, target, chroma, reference_raw)
    if not all(np.isfinite(v) for v in params):
        raise ValueError("positive rendering parameters must be finite")
    if contrast <= 0 or not (0 < target < 1) or chroma < 0:
        raise ValueError(
            "require print_contrast > 0, 0 < mid_target < 1 and saturation >= 0"
        )

    mid_ymc = neutral_reference_dye_density(stock, model, reference_raw)
    if any(v <= 0 for v in mid_ymc):
        raise ValueError("neutral reference dye densities must be > 0")
    mid_rgb = (mid_ymc[2], mid_ymc[1], mid_ymc[0])  # C, M, Y -> R, G, B
    scale = target ** (1.0 / contrast)
    white_rgb = tuple(v / scale for v in mid_rgb)

    # Dye order is Y, M, C; positive channels are R<-C, G<-M, B<-Y.
    rgb = np.clip(d[:, :, [2, 1, 0]] / np.asarray(white_rgb), 0.0, 1.0)
    rgb = np.power(rgb, contrast)
    luma = rgb @ _LUMA
    positive = np.clip(luma[:, :, None] + chroma * (rgb - luma[:, :, None]), 0.0, 1.0)

    return PositiveResult(
        linear=positive,
        look=look,
        calibration_dye_ymc=mid_ymc,
        white_density_rgb=(white_rgb[0], white_rgb[1], white_rgb[2]),
        print_contrast=float(contrast),
        mid_target=float(target),
        saturation=float(chroma),
    )


def srgb_oetf(linear: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 sRGB transfer function (display encoding only)."""
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def srgb_eotf(encoded: np.ndarray) -> np.ndarray:
    """Inverse sRGB transfer function."""
    x = np.clip(np.asarray(encoded, dtype=np.float64), 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def srgb_oetf_uint16(linear: np.ndarray) -> np.ndarray:
    """Display-encode linear RGB to a 16-bit unsigned integer array."""
    return np.round(srgb_oetf(linear) * 65535.0).astype(np.uint16)


def linear_to_uint16(linear: np.ndarray) -> np.ndarray:
    """Clamp linear transmittance to [0, 1] and quantise to 16 bits without gamma."""
    x = np.clip(np.asarray(linear, dtype=np.float64), 0.0, 1.0)
    return np.round(x * 65535.0).astype(np.uint16)


def scan_summary(raw_linear: np.ndarray, model: SpectralModel) -> dict[str, object]:
    """Audit summary of the raw negative scan and its unexposed reference."""
    raw = np.asarray(raw_linear, dtype=np.float64)
    dens = scanner_density(raw)
    return {
        "unexposed_raw_linear_rgb": [float(v) for v in unexposed_raw_linear(model)],
        "unexposed_status_density_rgb": [
            float(v) for v in unexposed_status_density(model)
        ],
        "raw_linear_rgb_min": [float(v) for v in raw.min(axis=(0, 1))],
        "raw_linear_rgb_mean": [float(v) for v in raw.mean(axis=(0, 1))],
        "raw_linear_rgb_max": [float(v) for v in raw.max(axis=(0, 1))],
        "status_density_rgb_mean": [float(v) for v in dens.mean(axis=(0, 1))],
        "status_density_rgb_max": [float(v) for v in dens.max(axis=(0, 1))],
    }
