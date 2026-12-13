"""Generate the PCC Review app icon: a perspective concrete road with joints and a few cracks.

Same layout as the AC Distress Review icon (sky, grass, crack face) so the two read as a family, but the
pavement is light concrete cut into slabs by a longitudinal joint and perspective-spaced transverse joints,
and the sky is a warm sunset instead of blue so PCC stands apart from the AC icons in a taskbar or dock.

Writes into cpp/review_app/resources/:
  app_icon.png      1024 px master
  app_icon_256.png  Qt runtime window icon (embedded via qt_add_resources)
  app.ico           Windows (16-256 px)
  app.icns          macOS (16-1024 px)

Run from the repo root:  venv/bin/python cpp/review_app/tools/make_icon.py
Only needs Pillow. Output is deterministic (fixed seed), so re-running gives the same files.
"""
from pathlib import Path
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent.parent / "resources"
SS = 4  # supersampling factor
BASE = 1024

# Tile geometry in 1024-px units (macOS grid: 824 px tile, 100 px margin, ~185 px corner radius)
MARGIN = 100
RADIUS = 185
HORIZON = 0.38  # fraction of tile height (small sizes use 0.30)


def lerp(a, b, t):
    return a + (b - a) * t


def lerp_rgb(c0, c1, t):
    return tuple(int(round(lerp(x, y, t))) for x, y in zip(c0, c1))


def vgradient(w, h, top, bottom):
    g = Image.new("RGB", (1, h))
    for y in range(h):
        g.putpixel((0, y), lerp_rgb(top, bottom, y / max(h - 1, 1)))
    return g.resize((w, h))


def render(size, simple):
    """Render the icon at `size` px. `simple` drops texture and thins detail for 16-32 px."""
    s = size * SS
    k = s / BASE  # 1024-unit -> pixel scale
    m, r = MARGIN * k, RADIUS * k
    if simple:  # small sizes: use (almost) the whole canvas, Windows-style
        m, r = 0.04 * s, 0.18 * s
    x0, y0, x1, y1 = m, m, s - m, s - m
    tw, th = x1 - x0, y1 - y0
    hy = y0 + th * (0.30 if simple else HORIZON)
    cx = (x0 + x1) / 2

    art = Image.new("RGB", (s, s))
    # Sky: sunset (deep orange at the top, warm yellow at the horizon)
    art.paste(vgradient(s, int(hy) + 1, (214, 84, 32), (252, 196, 92)), (0, 0))
    # Ground (grass) below the horizon
    art.paste(vgradient(s, s - int(hy), (120, 160, 80), (60, 110, 45)), (0, int(hy)))
    d = ImageDraw.Draw(art)

    # Distant hills for depth (detailed only)
    if not simple:
        d.polygon([(x0 - tw * 0.1, hy), (x0 + tw * 0.15, hy - th * 0.06), (x0 + tw * 0.38, hy - th * 0.025),
                   (x0 + tw * 0.62, hy - th * 0.07), (x0 + tw * 0.88, hy - th * 0.03), (x1 + tw * 0.1, hy)],
                  fill=(110, 120, 80))

    # Road trapezoid: vanishing point slightly below horizon so the far end has width
    vp_half = tw * 0.02
    bot_half = tw * (0.80 if simple else 0.66)
    road = [(cx - vp_half, hy), (cx + vp_half, hy), (cx + bot_half, y1), (cx - bot_half, y1)]
    concrete = (206, 204, 196) if simple else (214, 211, 202)
    d.polygon(road, fill=concrete)

    def road_x(t, u):
        """Point on road: t in [0,1] from horizon (0) to bottom (1); u in [-1,1] across."""
        half = lerp(vp_half, bot_half, t)
        return cx + u * half, lerp(hy, y1, t)

    # Concrete shading: slightly darker toward the viewer
    if not simple:
        shade = Image.new("L", (s, s), 0)
        sd = ImageDraw.Draw(shade)
        steps = 64
        for i in range(steps):
            t0, t1 = i / steps, (i + 1) / steps
            a = int(lerp(0, 70, t1 ** 1.5))
            sd.polygon([road_x(t0, -1), road_x(t0, 1), road_x(t1, 1), road_x(t1, -1)], fill=a)
        art = Image.composite(Image.new("RGB", (s, s), (150, 148, 140)), art, shade)
        # Fine grain
        rng = random.Random(7)
        noise = Image.effect_noise((s // 2, s // 2), 40).resize((s, s))
        grain = Image.new("L", (s, s), 0)
        ImageDraw.Draw(grain).polygon(road, fill=28)
        art = Image.composite(Image.merge("RGB", (noise, noise, noise)), art, grain)
        d = ImageDraw.Draw(art)

    # Joints: equally spaced on the ground, so in screen space t = 1 / (1 + n * spacing).
    # The nearest slab is deep enough to hold the face; joints get thinner toward the horizon.
    joint_col = (128, 128, 128) if simple else (88, 88, 90)  # lighter when small so the cracks dominate
    spacing = 1.8 if simple else 1.45
    n_joints = 2 if simple else 7
    joint_w = (34 if simple else 9) * k
    for n in range(1, n_joints + 1):
        t = 1 / (1 + n * spacing)
        w = max(1.0, joint_w * lerp(0.35, 1.0, t))
        d.line([road_x(t, -1), road_x(t, 1)], fill=joint_col, width=int(round(w)))
    # Longitudinal joint down the middle: a thin wedge so it narrows toward the horizon
    lw = joint_w / 2 / bot_half  # half-width at the bottom, in u units
    d.polygon([road_x(0, -lw * 0.35), road_x(0, lw * 0.35), road_x(1, lw), road_x(1, -lw)], fill=joint_col)

    # Cracks shaped into a happy face (^ ^ eyes, wide grin), jagged so they still read as cracks
    rng = random.Random(42)

    def jag(points, n, jitter):
        """Resample a polyline of (t, u) road points into n segments and jitter the interior points."""
        segs = list(zip(points, points[1:]))
        out = []
        for i in range(n + 1):
            f = i / n * len(segs)
            j = min(int(f), len(segs) - 1)
            (ta, ua), (tb, ub) = segs[j]
            t, u = lerp(ta, tb, f - j), lerp(ua, ub, f - j)
            if 0 < i < n:
                u += rng.uniform(-jitter, jitter)
                t += rng.uniform(-jitter, jitter) * 0.35
            out.append((t, u))
        return out

    def smile(t_top, t_bottom, half_u, n=24):
        return [(lerp(t_bottom, t_top, (u / half_u) ** 2), u)
                for u in (lerp(-half_u, half_u, i / n) for i in range(n + 1))]

    def eye(t_apex, u_c, half_u, drop):
        return [(t_apex + drop, u_c - half_u), (t_apex, u_c), (t_apex + drop, u_c + half_u)]

    if simple:
        crack_specs = [(jag(eye(0.42, -0.30, 0.16, 0.12), 2, 0.0), 70),
                       (jag(eye(0.42, 0.30, 0.16, 0.12), 2, 0.0), 70),
                       (jag(smile(0.62, 0.86, 0.62), 6, 0.03), 75)]
    else:
        crack_specs = [
            # (path, base width in 1024 units)
            (jag(eye(0.52, -0.27, 0.14, 0.10), 4, 0.02), 26),     # left eye
            (jag(eye(0.52, 0.27, 0.14, 0.10), 4, 0.02), 26),      # right eye
            (jag(smile(0.70, 0.90, 0.62), 14, 0.035), 26),        # grin
            # hairline branches off the grin's corners (dimples) keep it looking like cracked pavement
            (jag([(0.70, -0.62), (0.64, -0.74), (0.60, -0.80)], 3, 0.03), 11),
            (jag([(0.70, 0.62), (0.65, 0.73), (0.62, 0.82)], 3, 0.03), 11),
            (jag([(0.90, -0.08), (0.97, -0.14), (1.02, -0.12)], 3, 0.03), 10),
        ]

    for path, w in crack_specs:
        pix = [road_x(t, u) for t, u in path]
        widths = [max(1.0, w * k * lerp(0.35, 1.0, min(max(t, 0), 1))) for t, _ in path]
        for (p, q), wa, wb in zip(zip(pix, pix[1:]), widths, widths[1:]):
            ww = (wa + wb) / 2
            d.line([p, q], fill=(12, 12, 14), width=int(ww))
            d.ellipse([p[0] - ww / 2, p[1] - ww / 2, p[0] + ww / 2, p[1] + ww / 2], fill=(12, 12, 14))

    # Rounded-square mask with a subtle inner top highlight
    mask = Image.new("L", (s, s), 0)
    ImageDraw.Draw(mask).rounded_rectangle([x0, y0, x1, y1], radius=r, fill=255)
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out.paste(art, (0, 0), mask)

    if not simple:
        # Soft drop shadow under the tile
        shadow = Image.new("L", (s, s), 0)
        ImageDraw.Draw(shadow).rounded_rectangle([x0, y0 + 12 * k, x1, y1 + 12 * k], radius=r, fill=90)
        shadow = shadow.filter(ImageFilter.GaussianBlur(18 * k))
        base = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        base.putalpha(ImageChops.subtract(shadow, mask))
        out = Image.alpha_composite(base, out)

    return out.resize((size, size), Image.LANCZOS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sizes = [16, 24, 32, 48, 64, 128, 256, 512, 1024]
    imgs = {sz: render(sz, simple=sz <= 32) for sz in sizes}

    imgs[1024].save(OUT / "app_icon.png")
    imgs[256].save(OUT / "app_icon_256.png")
    ico_sizes = [16, 24, 32, 48, 64, 128, 256]
    imgs[256].save(OUT / "app.ico", sizes=[(z, z) for z in ico_sizes],
                   append_images=[imgs[z] for z in ico_sizes if z != 256])
    imgs[1024].save(OUT / "app.icns", append_images=[imgs[z] for z in (16, 32, 64, 128, 256, 512)])
    print(f"wrote icons to {OUT}")


if __name__ == "__main__":
    main()
