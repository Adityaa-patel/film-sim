"""Physical negative scanning, dye unmixing and fixed inversion.

The "raw scan" is the light actually transmitted by the processed film:
Beer-Lambert attenuation by yellow, magenta and cyan dye clouds plus the
support/orange mask, integrated against a 5500 K scanner illuminant and three
broadband R/G/B responses.  Nothing is normalised per image, white-balanced
from image statistics, sharpened or denoised.

The optional positive rendering uses a fixed print-curve inversion:
scanner densities are converted to dye status densities with a single
stock-level crosstalk matrix, the complementary dyes drive the R/G/B print
densities, and a fixed curve returns linear light.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spectral import SpectralModel

LN10 = float(np.log(10.0))
_TINY = 1e-12


@dataclass(frozen=True)
class InversionResult:
    positive_linear: np.ndarray
    estimated_dye_density: np.ndarray
    unmixing_matrix: np.ndarray
    reference_dye_density_ymc: tuple[float, float, float]
    print_contrast: float
    white_density: float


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


def scanner_crosstalk_matrix(
    model: SpectralModel,
    reference_dye_density_ymc: tuple[float, float, float] = (0.4, 0.4, 0.4),
) -> np.ndarray:
    """3x3 derivative of scanner status density (R,G,B) w.r.t. dye density (Y,M,C).

    Evaluated under the scanner weights at a fixed reference dye density.  Row
    c gives how one unit of each dye adds to scanner channel c.  The diagonal
    (yellow->blue, magenta->green, cyan->red) dominates; off-diagonal terms are
    the dyes' unwanted absorptions and are corrected by the fixed inverter.
    """
    ref = np.asarray(reference_dye_density_ymc, dtype=np.float64)
    if ref.shape != (3,):
        raise ValueError("reference dye density must have three values (Y, M, C)")
    kernel = _scanner_kernel(model)  # (3, L)
    spectra = model.dye_spectra
    ten_ref = 10.0 ** (
        -(ref[0] * spectra[0] + ref[1] * spectra[1] + ref[2] * spectra[2])
    )
    weighted = kernel * ten_ref[None, :]  # (3, L)
    denom = np.sum(weighted, axis=1)  # (3,)
    matrix = np.empty((3, 3), dtype=np.float64)
    for c in range(3):
        for d in range(3):
            matrix[c, d] = np.sum(weighted[c] * spectra[d]) / denom[c]
    return matrix


def unexposed_status_density(model: SpectralModel) -> np.ndarray:
    """Status density of unexposed film; subtracted before dye unmixing."""
    return -np.log10(np.clip(unexposed_raw_linear(model), _TINY, 1.0))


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


def invert_negative(
    raw_linear: np.ndarray,
    model: SpectralModel,
    *,
    print_contrast: float = 1.25,
    white_density: float = 2.4,
    reference_dye_density_ymc: tuple[float, float, float] = (0.4, 0.4, 0.4),
) -> InversionResult:
    """Fixed, image-independent negative-to-positive inversion.

    Steps: subtract the stock's unexposed status density, unmix the three dye
    status densities with one 3x3 matrix, map cyan/magenta/yellow densities to
    red/green/blue print density, and apply the fixed print curve

        V_c = clip(e_c / D_white, 0, 1) ** print_contrast,

    where ``e_c`` is the estimated complementary dye density.  With the
    defaults, mid-grey (negative dye density ~0.67) maps to ~0.2 linear and
    paper white is reached at D_white = 2.4.  The curve and matrix are fixed
    constants shared by every pixel and image, so no image statistics enter.
    """
    raw = np.asarray(raw_linear, dtype=np.float64)
    if raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"raw scan must have shape (H, W, 3); got {raw.shape}")
    if not np.all(np.isfinite(raw)) or np.any(raw < 0):
        raise ValueError("raw scan must be finite and non-negative")
    if (
        not np.isfinite(print_contrast)
        or not np.isfinite(white_density)
        or print_contrast <= 0
        or white_density <= 0
    ):
        raise ValueError("print_contrast and white_density must be finite and > 0")

    matrix = scanner_crosstalk_matrix(model, reference_dye_density_ymc)
    inverse = np.linalg.pinv(matrix)
    d_min = unexposed_status_density(model)
    delta_d = scanner_density(raw) - d_min[None, None, :]
    dye_estimate = np.einsum("...c,dc->...d", delta_d, inverse)
    dye_estimate = np.maximum(dye_estimate, 0.0)

    # Dye order in the negative is Y, M, C; print channels are R<-C, G<-M, B<-Y.
    print_density = dye_estimate[:, :, [2, 1, 0]]
    positive = np.power(
        np.clip(print_density / white_density, 0.0, 1.0), print_contrast
    )

    return InversionResult(
        positive_linear=positive,
        estimated_dye_density=dye_estimate,
        unmixing_matrix=inverse,
        reference_dye_density_ymc=reference_dye_density_ymc,
        print_contrast=float(print_contrast),
        white_density=float(white_density),
    )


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
