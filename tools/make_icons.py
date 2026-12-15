"""Render the Talos logo (talos/web/logo.svg) to the Windows icon, PNGs and installer bitmaps.

The geometry mirrors logo.svg exactly (256-unit canvas): an anvil built from three memory
strata - VRAM (gold), RAM (amber), SSD (bronze) - with a forge spark, on a navy tile.

    python tools/make_icons.py          -> assets/talos.ico, assets/talos-*.png, assets/wizard-*.bmp
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"

NAVY_IN, NAVY_OUT = (0x23, 0x23, 0x3A), (0x0E, 0x0E, 0x18)
GOLD = [(0, (0xFF, 0xEE, 0x99)), (0.45, (0xFF, 0xD7, 0x00)), (1, (0xD9, 0xA8, 0x00))]
AMBER = [(0, (0xFF, 0xD8, 0x66)), (0.5, (0xFF, 0xBF, 0x00)), (1, (0xD4, 0x94, 0x00))]
BRONZE = [(0, (0xEB, 0xA8, 0x6A)), (0.5, (0xCD, 0x7F, 0x32)), (1, (0x9E, 0x5A, 0x24))]
CREAM = (0xFF, 0xF8, 0xDC)
BRONZE_LINE = (0xCD, 0x7F, 0x32)


# ------------------------------------------------------------------ geometry helpers
def cubic(p0, p1, p2, p3, n=40):
    return [((1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t * t * p2[0] + t ** 3 * p3[0],
             (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t * t * p2[1] + t ** 3 * p3[1])
            for t in (i / n for i in range(1, n + 1))]


def quad(p0, p1, p2, n=16):
    return [((1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
             (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1])
            for t in (i / n for i in range(1, n + 1))]


def anvil_face():
    # M36 78 C58 72 76 67 92 66 L212 66 Q221 66 221 75 L221 97 Q221 106 212 106 L108 106 C80 106 54 95 36 78 Z
    pts = [(36, 78)]
    pts += cubic((36, 78), (58, 72), (76, 67), (92, 66))
    pts += [(212, 66)]
    pts += quad((212, 66), (221, 66), (221, 75))
    pts += [(221, 97)]
    pts += quad((221, 97), (221, 106), (212, 106))
    pts += [(108, 106)]
    pts += cubic((108, 106), (80, 106), (54, 95), (36, 78))
    return pts


SPARK = [(188, 28), (192, 40), (204, 44), (192, 48), (188, 60), (184, 48), (172, 44), (184, 40)]


def vgrad(size, stops, y0, y1):
    """Vertical gradient image (RGB) spanning y0..y1 in pixel space."""
    w, h = size
    col = Image.new("RGB", (1, h))
    px = col.load()
    for y in range(h):
        t = 0 if y1 == y0 else min(1, max(0, (y - y0) / (y1 - y0)))
        for (a, ca), (b, cb) in zip(stops, stops[1:]):
            if t <= b:
                u = 0 if b == a else (t - a) / (b - a)
                px[0, y] = tuple(round(ca[i] + (cb[i] - ca[i]) * u) for i in range(3))
                break
    return col.resize((w, h))


def radial_bg(S):
    """Radial gradient: centre (50%, 38%), radius 70% of the tile."""
    small = 128
    img = Image.new("RGB", (small, small))
    px = img.load()
    cx, cy, r = small * 0.5, small * 0.38, small * 0.70
    for y in range(small):
        for x in range(small):
            t = min(1.0, math.hypot(x - cx, y - cy) / r)
            px[x, y] = tuple(round(NAVY_IN[i] + (NAVY_OUT[i] - NAVY_IN[i]) * t) for i in range(3))
    return img.resize((S, S), Image.BICUBIC)


# ------------------------------------------------------------------ renderer
def render(size: int, simple: bool = False) -> Image.Image:
    """Render the logo at `size` px. `simple` thickens the strata and drops the spark/rim
    so the 16-32 px icons stay legible."""
    SS = 4 if size >= 128 else 8                    # supersampling factor
    S = size * SS
    k = S / 256.0

    def P(pts, dx=0.0, dy=0.0, sx=1.0, sy=1.0, ox=128, oy=128):
        return [((ox + (x - ox) * sx + dx) * k, (oy + (y - oy) * sy + dy) * k) for x, y in pts]

    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # tile
    margin, radius = (8, 54) if not simple else (2, 44)
    tile_mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(tile_mask).rounded_rectangle(
        [margin * k, margin * k, (256 - margin) * k, (256 - margin) * k], radius=radius * k, fill=255)
    img.paste(radial_bg(S), (0, 0), tile_mask)
    if not simple:
        rim = Image.new("L", (S, S), 0)
        ImageDraw.Draw(rim).rounded_rectangle([11 * k, 11 * k, 245 * k, 245 * k], radius=51 * k,
                                              outline=140, width=max(1, round(4 * k)))
        img.paste(Image.new("RGB", (S, S), BRONZE_LINE), (0, 0), rim)

    # strata.  In simple mode everything is scaled up around the centre and the bars thickened.
    if simple:
        sx = sy = 1.18
        face = P(anvil_face(), dx=-8, dy=6, sx=sx, sy=1.35)
        waist = [116 - 12, 118 - 2, 196, 148 + 8]
        foot = [90 - 12, 164, 222 - 6, 192 + 16]
        def R(b): return [(128 + (b[0] - 128) * sx) * k, (128 + (b[1] - 128) * sy) * k,
                          (128 + (b[2] - 128) * sx) * k, (128 + (b[3] - 128) * sy) * k]
        waist, foot = R(waist), R(foot)
        rw, rf = 5 * k, 7 * k
    else:
        face = P(anvil_face())
        waist = [116 * k, 118 * k, 196 * k, 148 * k]
        foot = [90 * k, 160 * k, 222 * k, 192 * k]
        rw, rf = 6 * k, 8 * k

    def fill(shape_mask, stops, y0, y1):
        img.paste(vgrad((S, S), stops, y0, y1), (0, 0), shape_mask)

    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).polygon(face, fill=255)
    ys = [p[1] for p in face]
    fill(m, GOLD, min(ys), max(ys))

    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).rounded_rectangle(waist, radius=rw, fill=255)
    fill(m, AMBER, waist[1], waist[3])

    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).rounded_rectangle(foot, radius=rf, fill=255)
    fill(m, BRONZE, foot[1], foot[3])

    if not simple:
        # soft glow behind the spark, then the spark itself
        glow = Image.new("L", (S, S), 0)
        ImageDraw.Draw(glow).ellipse([(188 - 16) * k, (44 - 16) * k, (188 + 16) * k, (44 + 16) * k], fill=70)
        glow = glow.filter(ImageFilter.GaussianBlur(8 * k))
        img.paste(Image.new("RGB", (S, S), (0xFF, 0xD7, 0x00)), (0, 0), glow)
        m = Image.new("L", (S, S), 0)
        ImageDraw.Draw(m).polygon(P(SPARK), fill=255)
        img.paste(Image.new("RGB", (S, S), CREAM), (0, 0), m)

    # restore the tile's alpha (pastes above wrote opaque pixels only inside the tile)
    a = ImageChops.multiply(img.getchannel("A"), tile_mask)
    img.putalpha(a)
    return img.resize((size, size), Image.LANCZOS)


# ------------------------------------------------------------------ installer art
def font(px: int, bold=True):
    for name in (["consolab.ttf", "CascadiaMono.ttf", "lucon.ttf"] if bold else ["consola.ttf", "CascadiaMono.ttf"]):
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            continue
    return ImageFont.load_default()


def wizard_side(scale: int) -> Image.Image:
    """Left panel of the Welcome/Finish pages: 164x314 at 100% DPI."""
    W, H = 164 * scale, 314 * scale
    img = radial_bg(max(W, H)).crop((0, 0, W, H)).convert("RGB")
    d = ImageDraw.Draw(img)
    # faint strata bands at the bottom: VRAM / RAM / SSD
    for c, y, w in [((0xFF, 0xD7, 0x00), 0.80, 0.34), ((0xFF, 0xBF, 0x00), 0.835, 0.52), ((0xCD, 0x7F, 0x32), 0.87, 0.70)]:
        bw, bh = int(W * w), max(2, int(H * 0.012))
        d.rounded_rectangle([(W - bw) // 2, int(H * y), (W + bw) // 2, int(H * y) + bh], radius=bh // 2, fill=c)
    logo = render(112 * scale)
    img.paste(logo, ((W - logo.width) // 2, 38 * scale), logo)
    f = font(26 * scale)
    t = "TALOS"
    tw = d.textlength(t, font=f)
    d.text(((W - tw) / 2, 160 * scale), t, font=f, fill=(0xFF, 0xD7, 0x00))
    f2 = font(10 * scale, bold=False)
    for j, line in enumerate(["giant MoE models", "on the hardware", "you already have"]):
        lw = d.textlength(line, font=f2)
        d.text(((W - lw) / 2, (196 + j * 14) * scale), line, font=f2, fill=(0xDA, 0xA5, 0x20))
    d.rectangle([W - scale, 0, W, H], fill=BRONZE_LINE)
    return img


def wizard_small(scale: int) -> Image.Image:
    """Top-right image on inner pages: 55x55 at 100% DPI (white page background)."""
    S = 55 * scale
    img = Image.new("RGB", (S, S), (255, 255, 255))
    logo = render(S - 4 * scale)
    img.paste(logo, (2 * scale, 2 * scale), logo)
    return img


def main() -> int:
    OUT.mkdir(exist_ok=True)
    sizes = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256]
    frames = {s: render(s, simple=s <= 32) for s in sizes}
    frames[256].save(OUT / "talos.ico", format="ICO", sizes=[(s, s) for s in sizes],
                     append_images=[frames[s] for s in sizes if s != 256])
    for s in (32, 64, 256, 512, 1024):
        (frames.get(s) or render(s)).save(OUT / f"talos-{s}.png")
    render(256).save(ROOT / "talos" / "web" / "icon-256.png")   # tk fallback window + favicon
    render(64).save(ROOT / "talos" / "web" / "favicon.png")
    for sc in (1, 2):
        wizard_side(sc).save(OUT / f"wizard-side{'@2x' if sc == 2 else ''}.bmp")
        wizard_small(sc).save(OUT / f"wizard-small{'@2x' if sc == 2 else ''}.bmp")
    # contact sheet to eyeball every size at once
    sheet = Image.new("RGBA", (sum(sizes) + 12 * len(sizes) + 12, 280), (0x1a, 0x1a, 0x2e, 255))
    x = 12
    for s in sizes:
        sheet.paste(frames[s], (x, 268 - s), frames[s])
        x += s + 12
    sheet.save(OUT / "icon-sheet.png")
    print("wrote", sorted(p.name for p in OUT.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
