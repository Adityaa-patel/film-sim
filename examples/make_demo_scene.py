"""Generate the synthetic night-cinema scene used for film-sim examples.

The scene is authored directly in scene-linear RGB and saved as a compressed
``.npz`` with key ``scene_linear_rgb`` (float32, 0.18 = mid-grey, highlights
well above 1.0).  It is only a demo input: the film simulation never adds any
of the neon/lamp glow below; those are light sources and lens-visible emission
in the input scene.  Grain, dye clouds and halation are produced later by the
physics engine.

Usage:
    python examples/make_demo_scene.py
    film-sim render examples/demo_scene.npz -o examples/renders --inverted
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Pillow is needed to run the demo generator: pip install pillow"
    ) from exc


W, H = 1500, 1000
SEED = 35


def _srgb_oetf(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("impact.ttf", "arialbd.ttf", "segoeuib.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except (
        OSError,
        TypeError,
    ):  # pragma: no cover - older Pillow without sized default font
        return ImageFont.load_default()


def _text_mask(text: str, size: int, x: int, y: int, spacing: int = 0) -> np.ndarray:
    canvas = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(canvas)
    if spacing:
        widths = [draw.textlength(ch, font=_font(size)) for ch in text]
        total = sum(widths) + spacing * (len(text) - 1)
        cx = x - total / 2.0
        for ch, w_ch in zip(text, widths):
            draw.text((cx + w_ch / 2.0, y), ch, fill=255, font=_font(size), anchor="mm")
            cx += w_ch + spacing
    else:
        draw.text((x, y), text, fill=255, font=_font(size), anchor="mm")
    return np.asarray(canvas, dtype=np.float32) / 255.0


def _rect(
    img: np.ndarray, x0: int, y0: int, x1: int, y1: int, colour, *, add: bool = False
) -> None:
    if add:
        img[y0:y1, x0:x1] += np.asarray(colour, dtype=np.float32)
    else:
        img[y0:y1, x0:x1] = np.asarray(colour, dtype=np.float32)


def _glow(xx, yy, cx, cy, sx, sy, colour, amp):
    g = np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    return g[..., None] * (np.asarray(colour, dtype=np.float32) * amp)


def _ellipse_mask(xx, yy, cx, cy, rx, ry, soft=1.5):
    d = np.sqrt(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2)
    edge = soft / max(min(rx, ry), 1.0)
    return np.clip((1.0 + edge - d) / (2.0 * edge), 0.0, 1.0).astype(np.float32)


def build_scene() -> np.ndarray:
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.zeros((H, W, 3), dtype=np.float32)

    # ------------------------------------------------------------------ sky
    v = np.clip(yy / 660.0, 0.0, 1.0)
    top = np.array([0.004, 0.008, 0.026], dtype=np.float32)
    horizon = np.array([0.050, 0.024, 0.038], dtype=np.float32)
    sky = (
        top[None, None, :] * (1.0 - v[..., None]) ** 1.6
        + horizon[None, None, :] * v[..., None] ** 2.0
    )
    img += sky
    # Warm city glow on the horizon, right of centre.
    img += _glow(xx, yy, 1080, 640, 380, 170, (0.24, 0.085, 0.032), 1.0)
    img += _glow(xx, yy, 520, 650, 420, 150, (0.035, 0.030, 0.100), 1.0)
    # A few stars: tiny, dim, cold.
    for _ in range(95):
        sx, sy = rng.uniform(0, W), rng.uniform(0, 360)
        b = rng.uniform(0.02, 0.16) ** 2
        img += _glow(xx, yy, sx, sy, 0.9, 0.9, (0.75, 0.85, 1.0), b)

    # ------------------------------------------------------------ skyline
    # Far towers, hazed toward the horizon colour.
    far_col = np.array([0.014, 0.017, 0.034], dtype=np.float32)
    x = -30
    while x < W + 60:
        bw = int(rng.integers(45, 120))
        bh = int(rng.integers(110, 330))
        y0 = 660 - bh
        shade = np.array([0.85, 0.9, 1.05], dtype=np.float32) * rng.uniform(0.8, 1.25)
        _rect(img, max(x, 0), y0, min(x + bw, W), 700, far_col * shade)
        # sparse far windows
        for wy in range(y0 + 14, 620, 18):
            for wx in range(x + 7, x + bw - 6, 12):
                if rng.random() < 0.27:
                    wcol = np.array(rng.choice([0.55, 0.75, 0.95], p=[0.55, 0.3, 0.15]))
                    warm = np.array(
                        [1.0, 0.55 + 0.25 * rng.random(), 0.25 + 0.35 * rng.random()],
                        dtype=np.float32,
                    )
                    if 0 <= wx < W - 4 and 0 <= wy < H - 5:
                        _rect(
                            img,
                            wx,
                            wy,
                            wx + 4,
                            wy + 6,
                            warm * wcol * rng.uniform(0.7, 2.2),
                            add=True,
                        )
        if rng.random() < 0.35:
            # rooftop water tank / antenna / red beacon
            ax = int(x + rng.integers(10, max(11, bw - 10)))
            _rect(img, ax, y0 - 22, ax + 2, y0, far_col * 1.1)
            img += _glow(xx, yy, ax + 1, y0 - 23, 1.8, 1.8, (1.0, 0.06, 0.03), 5.0)
        x += bw + int(rng.integers(-8, 8))

    # Mid skyline with larger, darker buildings and more windows.
    mid_col = np.array([0.011, 0.012, 0.022], dtype=np.float32)
    blocks = [
        (-40, 250, 170),
        (150, 330, 150),
        (300, 200, 130),
        (440, 390, 150),
        (600, 310, 130),
        (1150, 360, 150),
        (1300, 230, 160),
        (1460, 380, 160),
    ]
    for bx, by, bw in blocks:
        _rect(img, max(0, bx), by, min(W, bx + bw), 710, mid_col)
        _rect(img, max(0, bx + 10), by - 8, min(W, bx + bw - 10), by, mid_col * 1.15)
        for wy in range(by + 22, 640, 24):
            for wx in range(bx + 14, bx + bw - 12, 20):
                if rng.random() < 0.36 and 0 <= wx < W - 8:
                    level = rng.uniform(0.25, 2.6)
                    warm = np.array(
                        [1.0, 0.48 + 0.3 * rng.random(), 0.20 + 0.35 * rng.random()],
                        dtype=np.float32,
                    )
                    if rng.random() < 0.12:
                        warm = np.array([0.55, 0.72, 1.0], dtype=np.float32)
                    _rect(img, wx, wy, wx + 9, wy + 11, warm * level, add=True)

    # ------------------------------------------------------ cinema building
    bx0, bx1, by0, by1 = 210, 1290, 398, 790
    brick = np.array([0.060, 0.034, 0.028], dtype=np.float32)
    _rect(img, bx0, by0, bx1, by1, brick)
    # cornice and pilasters give the facade some structure
    _rect(
        img,
        bx0 - 16,
        by0 - 14,
        bx1 + 16,
        by0 + 10,
        np.array([0.085, 0.052, 0.040], dtype=np.float32),
    )
    _rect(
        img,
        bx0 - 10,
        by1 - 18,
        bx1 + 10,
        by1 + 14,
        np.array([0.040, 0.028, 0.025], dtype=np.float32),
    )
    for px in (bx0, 560, 600, 900, 940, bx1 - 34):
        _rect(
            img,
            px,
            by0 + 10,
            px + 34,
            705,
            np.array([0.075, 0.045, 0.035], dtype=np.float32),
        )
    # facade lit by marquee: warm falloff around the entrance
    img += (
        _glow(xx, yy, 750, 650, 430, 180, (0.16, 0.075, 0.035), 1.0)
        * (yy < 790)[..., None]
    )

    # Upper facade sign panel.
    _rect(img, 300, 420, 1200, 585, np.array([0.018, 0.022, 0.030], dtype=np.float32))
    _rect(img, 300, 420, 1200, 426, np.array([0.16, 0.10, 0.05], dtype=np.float32))
    _rect(img, 300, 579, 1200, 585, np.array([0.16, 0.10, 0.05], dtype=np.float32))
    # Row of warm bulbs around the sign panel.
    bulbs = []
    for bx in range(322, 1190, 38):
        for by in (434, 572):
            bulbs.append((bx, by))
    # Marquee canopy underside bulbs.
    for bx in range(660, 860, 22):
        bulbs.append((bx, 692))
    # Additional practical lamps over the doors.
    for bx in (642, 858):
        bulbs.append((bx, 642))

    # Neon sign: CINEMA (hot magenta tubes) + small amber "35 MM" + cyan rule.
    cinema = _text_mask("CINEMA", 150, 750, 500, spacing=6)
    neon_magenta = np.array([1.0, 0.07, 0.46], dtype=np.float32)
    neon_white_hot = np.array([1.0, 0.75, 0.86], dtype=np.float32)
    img += cinema[..., None] * neon_magenta * 34.0
    img += (cinema**4)[..., None] * neon_white_hot * 55.0
    # A thin tube halo in the scene (lens-visible glow of the lit tube itself).
    img += gaussian_filter(cinema, 2.2)[..., None] * neon_magenta * 1.5
    img += gaussian_filter(cinema, 10.0)[..., None] * neon_magenta * 0.09

    # Cyan neon rule under the title (tube with rounded end caps).
    line_mask = np.zeros((H, W), dtype=np.float32)
    line_mask[594:601, 470:1030] = 1.0
    line_mask = gaussian_filter(line_mask, 1.1)
    cyan = np.array([0.04, 0.72, 1.0], dtype=np.float32)
    img += (
        line_mask[..., None] * cyan * 26.0
        + (line_mask**3)[..., None]
        * np.array([0.7, 0.92, 1.0], dtype=np.float32)
        * 30.0
    )
    img += gaussian_filter(line_mask, 5.0)[..., None] * cyan * 0.35

    small = _text_mask("35 MM  ·  COLOUR NEGATIVE", 24, 750, 621)
    amber = np.array([1.0, 0.42, 0.08], dtype=np.float32)
    img += (
        small[..., None] * amber * 10.0
        + (small**3)[..., None] * np.array([1.0, 0.78, 0.45], dtype=np.float32) * 16.0
    )
    img += gaussian_filter(small, 1.6)[..., None] * amber * 0.35

    # Entrance: three warm-glowing doors and poster cases.
    door_cols = [0.70, 0.46, 0.22]
    for i, dx in enumerate((666, 724, 782)):
        _rect(
            img,
            dx,
            694,
            dx + 48,
            786,
            np.array(door_cols, dtype=np.float32) * (0.8 + 0.15 * i),
        )
        # vertical door frame and glass highlight
        _rect(
            img,
            dx + 22,
            694,
            dx + 25,
            786,
            np.array([0.02, 0.012, 0.008], dtype=np.float32),
        )
        _rect(
            img,
            dx + 4,
            702,
            dx + 10,
            770,
            np.array([1.4, 0.95, 0.55], dtype=np.float32) * 0.55,
            add=True,
        )
    # Poster cases on either side.
    for px, tint in ((322, (0.10, 0.42, 0.65)), (1182 - 168, (0.62, 0.18, 0.08))):
        _rect(
            img,
            px,
            676,
            px + 168,
            778,
            np.array([0.025, 0.022, 0.02], dtype=np.float32),
        )
        _rect(
            img,
            px + 8,
            684,
            px + 160,
            770,
            np.array([0.10, 0.10, 0.11], dtype=np.float32),
        )
        # abstract poster: colour blocks + bright disc + dark bars
        base_tint = np.array(tint, dtype=np.float32)
        _rect(img, px + 8, 684, px + 160, 770, base_tint * 0.42)
        _rect(img, px + 24, 698, px + 92, 756, np.clip(base_tint * 0.9 + 0.25, 0, 1))
        img += _glow(xx, yy, px + 124, 720, 18, 18, (1.0, 0.86, 0.62), 1.1)
        _rect(
            img,
            px + 102,
            742,
            px + 148,
            750,
            np.array([0.04, 0.035, 0.03], dtype=np.float32),
        )
        # glass glint
        img += _glow(xx, yy, px + 70, 700, 30, 8, (1.0, 1.0, 1.0), 0.16)

    # Lit marquee fascia with letter-board feel (warm, surprising contrast).
    _rect(img, 602, 646, 898, 694, np.array([0.72, 0.44, 0.20], dtype=np.float32))
    _rect(img, 602, 646, 898, 651, np.array([0.16, 0.08, 0.03], dtype=np.float32))
    _rect(img, 602, 690, 898, 694, np.array([0.05, 0.025, 0.012], dtype=np.float32))
    marquee = _text_mask("TONIGHT · 35 MM", 26, 750, 671)
    img = img * (1.0 - 0.82 * marquee[..., None]) + marquee[..., None] * np.array(
        [0.035, 0.020, 0.014], dtype=np.float32
    )
    # marquee bulbs: tiny hot points; their halos will be created by film physics.
    core_bulbs = np.zeros((H, W, 3), dtype=np.float32)
    for bx, by in bulbs:
        core_bulbs += _glow(xx, yy, bx, by, 2.0, 2.0, (1.0, 0.62, 0.28), 70.0)
        # small physically-finite lamp envelope (not halation)
        core_bulbs += _glow(xx, yy, bx, by, 5.0, 5.0, (1.0, 0.45, 0.16), 0.35)
    img += core_bulbs

    # ------------------------------------------------------ wet street
    street_y = 790
    ground_v = np.clip((yy - street_y) / (H - street_y), 0.0, 1.0)
    asphalt = np.array([0.011, 0.010, 0.013], dtype=np.float32)[None, None, :] * (
        1.0 - 0.45 * ground_v[..., None]
    )
    img[street_y:, :, :] = asphalt[street_y:, :, :]
    # kerb line
    _rect(img, 0, 786, W, 794, np.array([0.022, 0.019, 0.021], dtype=np.float32))
    # warm light spilling from the entrance onto the pavement
    img += _glow(xx, yy, 750, 800, 250, 38, (0.30, 0.16, 0.065), 1.0)
    # Wet reflections: elongated vertical streaks, starting at the horizon
    # line and fading with distance.  Reflection colour follows the source.
    refl = np.zeros((H, W, 3), dtype=np.float32)
    streaks = [
        (360, 0.19, (0.04, 0.30, 0.72), 0.75),
        (470, 0.10, (0.95, 0.06, 0.38), 0.55),
        (585, 0.22, (0.95, 0.08, 0.42), 0.55),
        (680, 0.16, (1.0, 0.28, 0.10), 0.55),
        (750, 0.30, (0.95, 0.55, 0.24), 0.62),
        (840, 0.16, (1.0, 0.35, 0.10), 0.50),
        (930, 0.20, (0.85, 0.06, 0.42), 0.50),
        (1045, 0.18, (0.08, 0.50, 0.85), 0.55),
        (1210, 0.16, (1.0, 0.22, 0.08), 0.42),
    ]
    for sx, sw, scol, amp in streaks:
        # wobbling streak: break the reflection with ripples in the wet surface
        ripple = 1.0 + 0.35 * np.sin(yy * 0.21 + sx * 0.03) * np.exp(
            -(yy - 800) / 110.0
        )
        g = np.exp(
            -0.5
            * (
                (xx - sx - 6.0 * np.sin(yy * 0.045 + sx))
                / (sw * (1.0 + 0.45 * ground_v))
            )
            ** 2
        )
        falloff = np.exp(-(yy - 796) / 190.0) * (yy >= 794)
        # horizontal ripple striations make the reflection read as wet asphalt
        striate = 0.75 + 0.25 * np.sin(yy * 0.9 + np.sin(xx * 0.11) * 1.4)
        refl += (
            (g * falloff * ripple * striate)[..., None]
            * np.asarray(scol, dtype=np.float32)
            * amp
        )
    img += refl
    # soft broad sheen from the marquee
    img += (
        _glow(xx, yy, 750, 900, 330, 90, (0.12, 0.065, 0.03), 1.0)
        * (yy > 790)[..., None]
    )

    # --------------------------------------------------- street lamp (left)
    lamp_x, lamp_y = 102, 262
    silver = np.array([0.026, 0.028, 0.032], dtype=np.float32)
    _rect(img, lamp_x - 4, lamp_y + 14, lamp_x + 4, 886, silver)
    _rect(img, lamp_x - 12, 882, lamp_x + 12, 894, silver * 0.8)
    # curved arm approximated by a polyline of segments
    for i in range(46):
        t = i / 45.0
        ax = lamp_x + 124 * t
        ay = lamp_y + 8 - 34 * np.sin(np.pi * t) + 28 * t * t
        x0, y0 = int(ax - 2.5), int(ay - 2.5)
        _rect(img, x0, y0, x0 + 5, y0 + 5, silver)
    # lamp housing + hot source
    housing = _ellipse_mask(xx, yy, lamp_x + 126, lamp_y + 8, 27, 9)
    img = img * (1.0 - housing[..., None]) + housing[..., None] * silver * 0.8
    lamp_core = _ellipse_mask(xx, yy, lamp_x + 126, lamp_y + 18, 15, 6, soft=1.2)
    img += lamp_core[..., None] * np.array([1.0, 0.86, 0.66], dtype=np.float32) * 380.0
    img += _glow(xx, yy, lamp_x + 126, lamp_y + 18, 24, 15, (1.0, 0.52, 0.22), 1.6)
    # lamp light cone, very faint, over the pavement
    cone_x = lamp_x + 126
    cone = (
        np.exp(-0.5 * ((xx - cone_x) / (80 + 0.26 * np.clip(yy - 270, 0, 700))) ** 2)
        * np.clip((yy - 270) / 500.0, 0, 1)
        * (yy > 270)
        * (yy < 800)
    )
    img += cone[..., None] * np.array([0.035, 0.022, 0.012], dtype=np.float32)
    # wet reflection of the lamp
    img += (
        (
            np.exp(-0.5 * ((xx - cone_x) / (8 + 22 * ground_v)) ** 2)
            * np.exp(-(yy - 790) / 130.0)
            * (yy > 789)
            * (0.7 + 0.3 * np.sin(yy * 0.8))
        )[..., None]
        * np.array([0.9, 0.45, 0.18], dtype=np.float32)
        * 0.8
    )

    # ------------------------------------------- silhouette with umbrella
    # A simple foreground figure at left centre, backlit by the cinema.
    fig_x, fig_top = 548, 736
    head = _ellipse_mask(xx, yy, fig_x, fig_top + 20, 19, 22, soft=2.0)
    # coat: tapered trapezoid
    ty = np.clip((yy - (fig_top + 38)) / 128.0, 0.0, 1.0)
    half_w = 22 + 26 * ty
    coat = (
        np.clip((half_w - np.abs(xx - fig_x + 3 * np.sin(ty * 2.0))) / 2.5, 0, 1)
        * (yy >= fig_top + 36)
        * (yy <= fig_top + 168)
    )
    legs = np.clip((10 - np.abs(xx - (fig_x - 16))) / 2.5, 0, 1) * (
        yy > fig_top + 156
    ) * (yy < fig_top + 220) + np.clip((10 - np.abs(xx - (fig_x + 20))) / 2.5, 0, 1) * (
        yy > fig_top + 156
    ) * (yy < fig_top + 220)
    figure = np.clip(head + coat + legs, 0.0, 1.0)
    umbrella = _ellipse_mask(xx, yy, fig_x - 16, fig_top - 6, 82, 34, soft=2.0) * (
        yy < fig_top + 2
    )
    # cut a scalloped lower edge
    umbrella = np.clip(
        umbrella
        - 0.55
        * np.clip(np.sin((xx - (fig_x - 98)) * 0.14) - 0.1, 0, 1)
        * (yy > fig_top - 6),
        0,
        1,
    )
    # shaft
    shaft = (
        np.clip((2.0 - np.abs(xx - (fig_x + 22))) / 1.2, 0, 1)
        * (yy > fig_top - 28)
        * (yy < fig_top + 95)
    )
    fig_mask = np.clip(figure + umbrella + shaft, 0, 1)
    silhouette = np.array([0.010, 0.009, 0.013], dtype=np.float32)
    # subtle blue rim light on the umbrella's right edge from the cyan tube
    rim = np.clip(
        gaussian_filter(umbrella, 2.0) - gaussian_filter(umbrella, 6.0), 0, 1
    ) * (xx > fig_x - 20)
    img = img * (1.0 - fig_mask[..., None]) + fig_mask[..., None] * silhouette
    img += rim[..., None] * np.array([0.035, 0.10, 0.15], dtype=np.float32)

    # --------------------------------------------------------- 1970s car
    cx0, cx1, cy0, cy1 = 1050, 1468, 812, 928
    body = (yy >= cy0) & (yy <= cy1) & (xx >= cx0) & (xx <= cx1)
    # rounded roof/greenhouse
    roof = _ellipse_mask(xx, yy, 1242, 830, 138, 44, soft=3.0) * (yy <= 852)
    body_mask = np.clip(body.astype(np.float32) + roof, 0, 1)
    # wheel arches cut out dark
    paint = np.array([0.030, 0.042, 0.060], dtype=np.float32)
    img = img * (1.0 - body_mask[..., None]) + body_mask[..., None] * paint
    # rear window: dark glass with cool sky reflection
    glass = _ellipse_mask(xx, yy, 1250, 834, 112, 26, soft=3.0) * (yy <= 850)
    glass_col = np.array([0.022, 0.045, 0.075], dtype=np.float32) + 0.025 * np.clip(
        (xx - 1140) / 220.0, 0, 1
    )[..., None] * np.array([0.2, 0.5, 0.9], dtype=np.float32)
    img = img * (1.0 - glass[..., None]) + glass[..., None] * glass_col
    # chrome bumper strip
    _rect(
        img, cx0 + 4, 908, cx1 - 4, 916, np.array([0.20, 0.21, 0.22], dtype=np.float32)
    )
    # dark wheels below body
    for wx in (1124, 1386):
        wheel = _ellipse_mask(xx, yy, wx, 918, 36, 30, soft=2.0)
        img = img * (1.0 - wheel[..., None]) + wheel[..., None] * np.array(
            [0.004, 0.004, 0.005], dtype=np.float32
        )
    # tail-light bars: very bright red-orange emitters
    tail = np.zeros((H, W), dtype=np.float32)
    tail[856:882, 1078:1156] = 1.0
    tail[856:882, 1340:1418] = 1.0
    tail = gaussian_filter(tail, 2.2)
    tail_core = np.zeros((H, W), dtype=np.float32)
    tail_core[862:876, 1086:1148] = 1.0
    tail_core[862:876, 1348:1410] = 1.0
    tail_core = gaussian_filter(tail_core, 1.6)
    img += tail[..., None] * np.array([1.0, 0.045, 0.018], dtype=np.float32) * 95.0
    img += tail_core[..., None] * np.array([1.0, 0.24, 0.08], dtype=np.float32) * 220.0
    # tail-light glow on the wet road below and on the car body
    img += _glow(xx, yy, 1117, 924, 72, 32, (1.0, 0.06, 0.025), 1.8)
    img += _glow(xx, yy, 1379, 924, 72, 32, (1.0, 0.06, 0.025), 1.8)
    img += _glow(xx, yy, 1117, 846, 55, 16, (1.0, 0.06, 0.03), 0.30)
    img += _glow(xx, yy, 1379, 846, 55, 16, (1.0, 0.06, 0.03), 0.30)

    # A few last editorial touches: lit window silhouettes, tiny foreground
    # bokeh points from distant fixtures (still part of the scene's light).
    for px, py, colour, amp in [
        (1420, 300, (1.0, 0.75, 0.45), 28.0),
        (1410, 360, (0.55, 0.8, 1.0), 12.0),
        (75, 610, (1.0, 0.5, 0.2), 18.0),
    ]:
        img += _glow(xx, yy, px, py, 2.0, 2.0, colour, amp) + _glow(
            xx, yy, px, py, 5.0, 5.0, colour, amp * 0.03
        )

    # Gentle vignette in the optical scene is omitted on purpose: no lens
    # effects are baked into the demo input.  Clip only non-physical tiny
    # numerical negatives (none expected).
    return np.maximum(img, 0.0).astype(np.float32)


def main() -> int:
    out_dir = Path(__file__).resolve().parent
    scene = build_scene()
    scene_path = out_dir / "demo_scene.npz"
    # float16 keeps the smooth synthetic radiance field compact; the raw
    # loader converts to float32 without any normalisation or clipping.
    np.savez_compressed(scene_path, scene_linear_rgb=scene.astype(np.float16))
    # Display-only preview of the input scene (sRGB OETF, no film processing).
    disp = _srgb_oetf(scene)
    preview = (np.clip(disp, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    Image.fromarray(preview, mode="RGB").save(
        out_dir / "demo_scene_view.png", optimize=True
    )
    print(
        f"wrote {scene_path} ({scene_path.stat().st_size / 1e6:.2f} MB), shape={scene.shape}, max={scene.max():.1f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
