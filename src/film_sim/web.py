"""Local interactive web UI for film-sim.

Run with ``film-sim serve``. The server uses only the standard library, binds
to localhost by default, accepts one uploaded RAW/NPY/NPZ frame at a time,
runs the same simulation pipeline as the CLI and keeps a few recent results in
memory/temp storage for preview and download.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from ._version import __version__
from .config import SimulationConfig, SpectralConfig
from .io import write_outputs
from .raw_io import (
    RawDecodeOptions,
    apply_crop,
    load_raw_frame,
    peek_frame_shape,
    validate_crop,
)
from .simulate import MAX_MICROCELLS, simulate
from .stocks import STOCKS, get_stock

_WEB_DIR = Path(__file__).resolve().parent / "web"
_STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
_MAX_UPLOAD_BYTES = 260 * 1024 * 1024
_EXT_RE = re.compile(r"^\.[A-Za-z0-9]{1,8}$")
_STEM = "render"


@dataclass
class RenderJob:
    id: str
    directory: Path
    files: dict[str, tuple[Path, str]]
    summary: dict[str, Any]
    created: float = field(default_factory=time.time)


class FilmSimHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        handler: type[BaseHTTPRequestHandler],
        *,
        work_root: str | Path | None = None,
        max_upload_bytes: int = _MAX_UPLOAD_BYTES,
        max_jobs: int = 6,
    ) -> None:
        super().__init__(address, handler)
        self.work_root = (
            Path(work_root)
            if work_root
            else Path(tempfile.mkdtemp(prefix="film-sim-web-"))
        )
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, RenderJob] = {}
        self.jobs_lock = threading.Lock()
        self.render_lock = threading.Lock()
        self.max_upload_bytes = int(max_upload_bytes)
        self.max_jobs = max(1, int(max_jobs))

    def register_job(self, job: RenderJob) -> None:
        with self.jobs_lock:
            self.jobs[job.id] = job
            stale = sorted(self.jobs.values(), key=lambda j: j.created)
            while len(stale) > self.max_jobs:
                old = stale.pop(0)
                self.jobs.pop(old.id, None)
                shutil.rmtree(old.directory, ignore_errors=True)

    def get_job(self, job_id: str) -> RenderJob | None:
        with self.jobs_lock:
            return self.jobs.get(job_id)


def _parse_bool(value: str | None) -> bool:
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _parse_crop_param(value: str | None) -> tuple[int, int, int, int] | None:
    text = (value or "").strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("crop must be four comma-separated integers: X,Y,W,H")
    try:
        crop = tuple(int(p) for p in parts)
    except ValueError as exc:
        raise ValueError("crop must be four comma-separated integers: X,Y,W,H") from exc
    if crop[0] < 0 or crop[1] < 0 or crop[2] < 1 or crop[3] < 1:
        raise ValueError("crop requires X>=0, Y>=0, W>=1, H>=1")
    return crop  # type: ignore[return-value]


def _safe_upload_suffix(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix and _EXT_RE.fullmatch(suffix):
        return suffix
    return ".raw"


def _render_upload(
    server: FilmSimHTTPServer,
    *,
    filename: str,
    payload: bytes,
    params: dict[str, str],
) -> dict[str, Any]:
    """Run one upload through the normal pipeline and register its job."""
    stock_name = params.get("stock", "generic400")
    stock = get_stock(stock_name)
    try:
        seed = int(params.get("seed", "0"))
        oversample = int(params.get("oversample", "3"))
        exposure_stops = float(params.get("exposure", "0"))
    except ValueError as exc:
        raise ValueError("seed, oversample and exposure must be numeric") from exc
    blue_longer = _parse_bool(params.get("blue_longer"))
    want_negative = _parse_bool(params.get("negative"))
    look = params.get("look", "natural")
    crop = _parse_crop_param(params.get("crop"))

    spectral = SpectralConfig()
    if blue_longer:
        spectral = spectral.with_blue_longer()
    config = SimulationConfig(
        stock=stock,
        spectral=spectral,
        exposure_stops=exposure_stops,
        oversample=oversample,
        seed=seed,
        look=look,
    )

    job_id = uuid.uuid4().hex[:12]
    job_dir = server.work_root / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    temp_input = job_dir / f"input{_safe_upload_suffix(filename)}"
    temp_input.write_bytes(payload)
    started = time.perf_counter()
    try:
        full_h, full_w = peek_frame_shape(temp_input)
        if crop is not None:
            validate_crop(crop, (full_h, full_w))
            h, w = crop[3], crop[2]
        else:
            h, w = full_h, full_w
        microcells = h * w * config.oversample * config.oversample
        if microcells > MAX_MICROCELLS:
            raise ValueError(
                f"micro-lattice would have {microcells:,} cells per layer (limit "
                f"{MAX_MICROCELLS:,}); crop the image with X,Y,W,H or lower oversampling"
            )
        with server.render_lock:
            frame = load_raw_frame(temp_input, RawDecodeOptions())
            rgb = frame.scene_linear_rgb
            if crop is not None:
                rgb = apply_crop(rgb, crop)
            result = simulate(rgb, config, source_metadata=frame.metadata)
            written = write_outputs(
                result,
                job_dir,
                stem=_STEM,
                negative=want_negative,
                extra_manifest={
                    "input": {
                        "filename": Path(filename).name,
                        "kind": frame.kind,
                        "source_shape_wh": [full_w, full_h],
                        "crop_xywh": list(crop) if crop is not None else None,
                        "metadata": frame.metadata,
                    },
                    "cli": {
                        "film_sim_version": __version__,
                        "command": "serve",
                        "stock": stock_name,
                    },
                },
            )
        elapsed = time.perf_counter() - started
        files_map: dict[str, tuple[Path, str]] = {
            "positive": (Path(written["files"]["positive_png"]), "image/png"),
            "film_data": (
                Path(written["files"]["film_data_npz"]),
                "application/octet-stream",
            ),
            "manifest": (Path(written["files"]["manifest"]), "application/json"),
        }
        if want_negative:
            files_map["negative_raw"] = (
                Path(written["files"]["negative_raw_16bit_png"]),
                "image/png",
            )
            files_map["negative_view"] = (
                Path(written["files"]["negative_view_png"]),
                "image/png",
            )
        base = f"/api/jobs/{job_id}"
        summary: dict[str, Any] = {
            "ok": True,
            "job": job_id,
            "filename": Path(filename).name,
            "elapsed_seconds": round(elapsed, 2),
            "stock": stock_name,
            "look": config.look,
            "blue_longer": blue_longer,
            "negative_preview": want_negative,
            "record_centers_rgb_nm": list(config.spectral.record_centers_nm),
            "seed": config.seed,
            "oversample": config.oversample,
            "exposure_stops": config.exposure_stops,
            "input_kind": frame.kind,
            "source_shape_wh": [full_w, full_h],
            "crop_xywh": list(crop) if crop is not None else None,
            "geometry": result.manifest["geometry"],
            "positive": result.manifest["positive"],
            "scan": result.manifest["scan"],
            "records": {
                "layer_order": result.manifest["optics"]["layer_order"],
                "mean_absorbed_photons_per_um2": result.manifest["optics"][
                    "mean_absorbed_photons_per_um2"
                ],
                "mean_halation_fraction_of_total": result.manifest["optics"][
                    "mean_halation_fraction_of_total"
                ],
                "mean_developed_fraction": {
                    dye: result.manifest["development"]["layers"][dye][
                        "realized_developed_fraction"
                    ]
                    for dye in ("yellow", "magenta", "cyan")
                },
            },
            "files": {key: f"{base}/{key}" for key in files_map},
        }
        # Replace the upload copy with the final file map (input file removed).
        temp_input.unlink(missing_ok=True)
        server.register_job(
            RenderJob(id=job_id, directory=job_dir, files=files_map, summary=summary)
        )
        return summary
    except BaseException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise


class FilmSimHandler(BaseHTTPRequestHandler):
    server: FilmSimHTTPServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str,
        extra: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if extra:
            for key, value in extra.items():
                self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"ok": False, "error": message})

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in _STATIC:
            name, content_type = _STATIC[path]
            file_path = _WEB_DIR / name
            if not file_path.is_file():
                self._error(500, f"missing web asset: {name}")
                return
            self._send(200, file_path.read_bytes(), content_type)
            return
        if path == "/api/health":
            self._json(200, {"ok": True, "version": __version__})
            return
        if path == "/api/config":
            self._json(
                200,
                {
                    "version": __version__,
                    "stocks": [
                        {
                            "name": name,
                            "iso": stock.iso,
                            "anti_halation_od": stock.anti_halation_od,
                            "description": stock.description,
                        }
                        for name, stock in STOCKS.items()
                    ],
                    "max_microcells": MAX_MICROCELLS,
                    "max_upload_mb": round(
                        self.server.max_upload_bytes / (1024 * 1024)
                    ),
                },
            )
            return
        match = re.fullmatch(r"/api/jobs/([0-9a-f]{12})/([a-z_]+)", path)
        if match:
            job = self.server.get_job(match.group(1))
            if job is None:
                self._error(404, "render result expired or not found")
                return
            entry = job.files.get(match.group(2))
            if entry is None:
                self._error(404, "file not found")
                return
            file_path, content_type = entry
            if not file_path.is_file():
                self._error(404, "result file missing")
                return
            query = parse_qs(parsed.query)
            disposition = (
                "attachment"
                if _parse_bool(query.get("download", ["0"])[0])
                else "inline"
            )
            filename = file_path.name
            self._send(
                200,
                file_path.read_bytes(),
                content_type,
                {"Content-Disposition": f'{disposition}; filename="{filename}"'},
            )
            return
        self._error(404, "not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/render":
            self._error(404, "not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            self._error(400, "invalid Content-Length")
            return
        if length <= 0:
            self._error(400, "empty upload")
            return
        if length > self.server.max_upload_bytes:
            self.close_connection = True
            self._error(
                413,
                f"file is too large ({length / 1e6:.1f} MB); limit is "
                f"{self.server.max_upload_bytes / 1e6:.0f} MB",
            )
            return
        payload = self.rfile.read(length)
        filename = unquote(self.headers.get("X-Filename", "upload.raw"))
        params = {k: v[-1] for k, v in parse_qs(parsed.query).items()}
        try:
            summary = _render_upload(
                self.server, filename=filename, payload=payload, params=params
            )
        except (ValueError, KeyError, OSError, RuntimeError, MemoryError) as exc:
            self._error(
                400 if isinstance(exc, (ValueError, KeyError)) else 500, str(exc)
            )
            return
        self._json(200, summary)

    def do_OPTIONS(self) -> None:
        self._send(204, b"", "text/plain")


def make_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    work_root: str | Path | None = None,
    max_upload_bytes: int = _MAX_UPLOAD_BYTES,
    max_jobs: int = 6,
) -> FilmSimHTTPServer:
    """Create a configured server; tests pass port=0 for an ephemeral port."""
    return FilmSimHTTPServer(
        (host, port),
        FilmSimHandler,
        work_root=work_root,
        max_upload_bytes=max_upload_bytes,
        max_jobs=max_jobs,
    )


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    open_browser: bool = True,
) -> int:
    """Run the UI server until interrupted."""
    server = make_server(host, port)
    actual_port = server.server_address[1]
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{display_host}:{actual_port}/"
    print(f"film-sim UI: {url}")
    print("Local only; press Ctrl+C to stop.")
    if open_browser:
        timer = threading.Timer(0.4, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\nstopping film-sim UI")
    finally:
        server.server_close()
        shutil.rmtree(server.work_root, ignore_errors=True)
    return 0
