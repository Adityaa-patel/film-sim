"""Command-line interface for film-sim (no GUI, no image effects)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from ._version import __version__
from .config import SimulationConfig, SpectralConfig
from .io import write_outputs
from .raw_io import (
    RawDecodeOptions,
    inspect_raw,
    load_camera_raw_mosaic,
    load_raw_frame,
)
from .simulate import simulate
from .spectral import build_spectral_model
from .stocks import STOCKS, get_stock

# Development keeps several float32/float64 fields per microcell in memory.
# Above the warning limit a render is slow and uses GBs of RAM; above the hard
# limit it is likely to exhaust memory, so the CLI refuses to start.
_WARN_MICROCELLS = 25_000_000
_MAX_MICROCELLS = 60_000_000


def _parse_gains(text: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "raw gains must be three comma-separated numbers: R,G,B"
        )
    try:
        values = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("raw gains must be numeric (R,G,B)") from exc
    if not all(isfinite(v) and v > 0 for v in values):
        raise argparse.ArgumentTypeError("raw gains must be finite and positive")
    return values  # type: ignore[return-value]


def _parse_crop(text: str) -> tuple[int, int, int, int]:
    """Parse `--crop X,Y,W,H` in input pixels."""
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "crop must be four comma-separated integers: X,Y,W,H"
        )
    try:
        values = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "crop values must be integers: X,Y,W,H"
        ) from exc
    x, y, w, h = values
    if x < 0 or y < 0 or w < 1 or h < 1:
        raise argparse.ArgumentTypeError("crop requires X>=0, Y>=0, W>=1, H>=1")
    return values


def _add_spectral_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--blue-longer",
        action="store_true",
        help="move the blue record to 700 nm, past red at 650 nm",
    )
    parser.add_argument(
        "--red-wavelength-nm",
        type=float,
        default=None,
        help="set the red record centre wavelength in nm",
    )
    parser.add_argument(
        "--green-wavelength-nm",
        type=float,
        default=None,
        help="set the green record centre wavelength in nm",
    )
    parser.add_argument(
        "--blue-wavelength-nm",
        type=float,
        default=None,
        help="set the blue record centre wavelength in nm (overrides --blue-longer)",
    )


def _build_config(
    args: argparse.Namespace, *, inverted: bool | None = None
) -> SimulationConfig:
    spectral = SpectralConfig()
    if args.blue_longer:
        spectral = spectral.with_blue_longer()
    overrides = (
        args.red_wavelength_nm,
        args.green_wavelength_nm,
        args.blue_wavelength_nm,
    )
    if any(value is not None for value in overrides):
        centers = list(spectral.record_centers_nm)
        for idx, value in enumerate(overrides):
            if value is not None:
                centers[idx] = float(value)
        spectral = spectral.with_centers((centers[0], centers[1], centers[2]))
    return SimulationConfig(
        stock=get_stock(args.stock),
        spectral=spectral,
        oversample=int(args.oversample),
        seed=int(args.seed),
        exposure_stops=float(args.exposure_stops),
        inverted=bool(getattr(args, "inverted", False))
        if inverted is None
        else bool(inverted),
    )


def _peek_frame_shape(path: str | Path) -> tuple[int, int]:
    """Frame size without a full decode, for the micro-lattice size check.

    ``.npy`` is memory-mapped for its header; other containers are read once
    here so an oversized render is refused before reconstruction/development.
    """
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p, mmap_mode="r", allow_pickle=False)
        return int(arr.shape[0]), int(arr.shape[1])
    if suffix == ".npz":
        from .raw_io import _CANONICAL_KEYS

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


def _cmd_render(args: argparse.Namespace) -> int:
    config = _build_config(args)
    raw_options = RawDecodeOptions(
        white_balance=args.raw_wb,
        gains_rgb=args.raw_gains,
    )
    t0 = time.perf_counter()
    full_h, full_w = _peek_frame_shape(args.input)
    if args.crop is not None:
        crop_x, crop_y, crop_w, crop_h = args.crop
        if crop_x + crop_w > full_w or crop_y + crop_h > full_h:
            raise ValueError(
                f"crop X,Y,W,H={args.crop} exceeds frame size {(full_w, full_h)} (W,H)"
            )
        h, w = crop_h, crop_w
    else:
        h, w = full_h, full_w
    microcells = h * w * config.oversample * config.oversample
    if microcells > _MAX_MICROCELLS:
        raise ValueError(
            f"micro-lattice would have {microcells:,} cells per layer; reduce --oversample "
            f"(currently {config.oversample}) or use a smaller crop"
        )
    if microcells > _WARN_MICROCELLS:
        print(
            f"film-sim: note: {microcells:,} microcells per layer; this may take a while and use several GB of RAM",
            file=sys.stderr,
        )
    frame = load_raw_frame(args.input, raw_options)
    rgb = frame.scene_linear_rgb
    if args.crop is not None:
        crop_x, crop_y, crop_w, crop_h = args.crop
        rgb = np.ascontiguousarray(
            rgb[crop_y : crop_y + crop_h, crop_x : crop_x + crop_w]
        )
        h, w = rgb.shape[:2]

    result = simulate(rgb, config, source_metadata=frame.metadata)
    elapsed = time.perf_counter() - t0
    written = write_outputs(
        result,
        args.output,
        stem=args.stem,
        extra_manifest={
            "input": {
                "path": str(Path(args.input).resolve()),
                "kind": frame.kind,
                "crop_xywh": list(args.crop) if args.crop is not None else None,
                "metadata": frame.metadata,
            },
            "cli": {
                "film_sim_version": __version__,
                "command": "render",
                "stock": args.stock,
                "inverted": config.inverted,
            },
        },
    )
    summary: dict[str, Any] = {
        "ok": True,
        "elapsed_seconds": round(elapsed, 3),
        "input": {"path": frame.source, "kind": frame.kind, "shape": [h, w]},
        "output_dir": written["directory"],
        "pixel_pitch_um": result.pixel_pitch_um,
        "microcell_pitch_um": result.pixel_pitch_um / config.oversample,
        "stock": config.stock.name,
        "record_centers_rgb_nm": list(config.spectral.record_centers_nm),
        "oversample": config.oversample,
        "seed": config.seed,
        "exposure_stops": config.exposure_stops,
        "inverted": config.inverted,
        "negative": result.manifest["scan"],
        "files": written["files_by_name"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    print(json.dumps(inspect_raw(args.input), indent=2, sort_keys=True))
    return 0


def _cmd_stocks(_args: argparse.Namespace) -> int:
    data = []
    for name, stock in STOCKS.items():
        data.append(
            {
                "name": name,
                "iso": stock.iso,
                "description": stock.description,
                "anti_halation_od": stock.anti_halation_od,
                "halation_sigma_ref_um": stock.halation_sigma_ref_um,
                "layers": [
                    {
                        "dye": layer.dye,
                        "record_channel": ("R", "G", "B")[layer.record_channel],
                        "crystals_per_um2": layer.total_crystal_density_per_um2,
                        "peak_optical_depth": layer.total_peak_cross_section_per_um2,
                        "populations": [p.name for p in layer.populations],
                    }
                    for layer in stock.layers
                ],
            }
        )
    print(json.dumps(data, indent=2, sort_keys=True))
    return 0


def _cmd_physics(args: argparse.Namespace) -> int:
    config = _build_config(args, inverted=False)
    model = build_spectral_model(config.stock, config.spectral)
    payload = {
        "stock": config.stock.name,
        "record_centers_rgb_nm": list(config.spectral.record_centers_nm),
        "spectral": model.describe(),
        "halation_sigma_formula": "sigma(lambda) = halation_sigma_ref_um * (lambda / 650 nm) ** halation_sigma_dispersion",
        "mean_effective_halation_sigma_rgb_um": model.halation_sigma_per_channel_um.tolist(),
        "exposure_scale_photons_per_um2_at_raw_1": config.film_plane_photons_per_raw_unit,
        "base_reflectance_after_anti_halation_rgb": list(
            config.stock.effective_base_reflectance_rgb
        ),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="film-sim",
        description="First-principles 35 mm colour-negative simulation: halide crystals -> dye clouds -> raw negative.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    render = sub.add_parser(
        "render", help="simulate film exposure and development for a raw frame"
    )
    render.add_argument(
        "input",
        help="scene-linear .npy/.npz raw RGB or a camera RAW file (DNG, CR2, CR3, NEF, ARW, ...)",
    )
    render.add_argument("-o", "--output", required=True, help="output directory")
    render.add_argument(
        "--stock",
        choices=sorted(STOCKS),
        default="generic400",
        help="film stock preset (default: generic400)",
    )
    render.add_argument(
        "--seed",
        type=int,
        default=0,
        help="crystal-development random seed (default: 0)",
    )
    render.add_argument(
        "--oversample",
        type=int,
        default=3,
        help="crystal micro-lattice oversampling per axis, 3..8 (default: 3)",
    )
    render.add_argument(
        "--exposure-stops",
        type=float,
        default=0.0,
        help="global exposure trim in stops (default: 0.0)",
    )
    _add_spectral_arguments(render)
    render.add_argument(
        "--inverted",
        action="store_true",
        help="also write a fixed-curve inverted positive (default: raw negative only)",
    )
    render.add_argument(
        "--stem", default="render", help="output file-name prefix (default: render)"
    )
    render.add_argument(
        "--crop",
        type=_parse_crop,
        default=None,
        metavar="X,Y,W,H",
        help="crop the input frame in pixels before simulating, e.g. --crop 1000,800,2400,1600",
    )
    render.add_argument(
        "--raw-wb",
        choices=("metadata", "daylight", "none"),
        default="metadata",
        help="white-balance gains used only for camera RAW mosaic loading",
    )
    render.add_argument(
        "--raw-gains",
        type=_parse_gains,
        default=None,
        help="explicit linear camera RAW gains R,G,B (overrides --raw-wb)",
    )
    render.set_defaults(func=_cmd_render)

    inspect = sub.add_parser(
        "inspect", help="show bare raw pixel / mosaic information without rendering"
    )
    inspect.add_argument("input")
    inspect.set_defaults(func=_cmd_inspect)

    stocks = sub.add_parser("stocks", help="list built-in film stocks")
    stocks.set_defaults(func=_cmd_stocks)

    physics = sub.add_parser(
        "physics", help="print optical coefficients for a stock and spectral scenario"
    )
    physics.add_argument("--stock", choices=sorted(STOCKS), default="generic400")
    _add_spectral_arguments(physics)
    physics.set_defaults(
        func=_cmd_physics, oversample=3, seed=0, exposure_stops=0.0, inverted=False
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, OSError, RuntimeError, MemoryError) as exc:
        print(f"film-sim: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
