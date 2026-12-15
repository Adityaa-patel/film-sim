"""Local UI server tests (no browser required)."""

from __future__ import annotations

import io
import json
import shutil
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from film_sim.web import make_server


@pytest.fixture()
def server(tmp_path):
    httpd = make_server("127.0.0.1", 0, work_root=tmp_path / "jobs", max_jobs=2)
    thread = threading.Thread(
        target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
    )
    thread.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        yield httpd, base
    finally:
        httpd.shutdown()
        httpd.server_close()
        shutil.rmtree(httpd.work_root, ignore_errors=True)
        thread.join(timeout=2)


def _get(url: str) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(url, timeout=20) as response:
        return response.status, dict(response.headers), response.read()


def _post_render(base: str, payload: bytes, filename: str, query: str) -> dict:
    request = urllib.request.Request(
        f"{base}/api/render?{query}",
        data=payload,
        method="POST",
        headers={
            "Content-Type": "application/octet-stream",
            "X-Filename": filename,
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def test_static_assets_and_config(server):
    _, base = server
    status, _, body = _get(base + "/")
    assert status == 200 and b"film-sim" in body and b"app.js" in body
    status, _, body = _get(base + "/app.js")
    assert status == 200 and b"/api/render" in body
    status, _, body = _get(base + "/style.css")
    assert status == 200 and b"--accent" in body
    status, _, body = _get(base + "/api/health")
    assert status == 200 and json.loads(body)["ok"] is True
    status, _, body = _get(base + "/api/config")
    config = json.loads(body)
    assert {s["name"] for s in config["stocks"]} == {
        "generic400",
        "remjetfree800",
        "finegrain100",
    }
    assert config["max_microcells"] > 0


def test_render_endpoint_positive_default_then_negative(server, tmp_path):
    httpd, base = server
    scene = np.full((12, 18, 3), 0.18, dtype=np.float32)
    scene[2:4, 3:6] = (1.5, 0.2, 0.1)
    buf = io.BytesIO()
    np.save(buf, scene)
    payload = buf.getvalue()

    result = _post_render(
        base,
        payload,
        "scene.npy",
        "stock=generic400&seed=3&oversample=3&exposure=0&blue_longer=0&negative=0&look=cinematic",
    )
    assert result["ok"] is True
    assert result["look"] == "cinematic"
    assert result["positive"]["look"] == "cinematic"
    assert result["negative_preview"] is False
    assert set(result["files"]) == {"positive", "film_data", "manifest"}
    assert result["geometry"]["width_px"] == 18
    assert result["positive"]["mid_target"] == pytest.approx(0.19)

    status, headers, body = _get(base + result["files"]["positive"])
    assert status == 200 and headers["Content-Type"] == "image/png"
    assert body[:8] == b"\x89PNG\r\n\x1a\n"
    status, _, body = _get(base + result["files"]["film_data"])
    assert status == 200
    assert b"positive_linear" in body
    status, _, body = _get(base + result["files"]["manifest"])
    manifest = json.loads(body)
    assert manifest["schema"] == "film-sim.manifest.v3"
    assert manifest["input"]["filename"] == "scene.npy"
    assert manifest["outputs"]["negative_preview"] is False

    result_neg = _post_render(
        base,
        payload,
        "scene.npy",
        "stock=remjetfree800&seed=4&oversample=3&negative=1&crop=2,1,12,8",
    )
    assert result_neg["blue_longer"] is False
    assert result_neg["negative_preview"] is True
    assert result_neg["crop_xywh"] == [2, 1, 12, 8]
    assert {
        "positive",
        "film_data",
        "manifest",
        "negative_raw",
        "negative_view",
    } == set(result_neg["files"])
    status, _, body = _get(base + result_neg["files"]["negative_view"])
    assert status == 200 and body[:8] == b"\x89PNG\r\n\x1a\n"

    # Only the last two jobs are kept.
    assert len(httpd.jobs) == 2


def test_render_endpoint_rejects_bad_requests(server):
    _, base = server
    request = urllib.request.Request(
        base + "/api/render?stock=missing",
        data=b"not a frame",
        method="POST",
        headers={"Content-Type": "application/octet-stream", "X-Filename": "x.npy"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(request, timeout=20)
    assert exc_info.value.code == 400
    data = json.loads(exc_info.value.read())
    assert "unknown stock" in data["error"]

    request = urllib.request.Request(
        base + "/api/render",
        data=b"x",
        method="POST",
        headers={"Content-Type": "application/octet-stream", "X-Filename": "x.npy"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(request, timeout=20)
    assert exc_info.value.code in (400, 500)
