"""ASCII spiral galaxy for the terminal: the CLI's animated header.

Same model as the desktop window's background (web/app.js): stars on three log-spiral arms plus a
bulge and faint disk dust, turning as one, projected onto the character grid. The number of stars in a
cell picks the glyph; the distance from the core picks the colour (white-violet core, blue arms).
Terminal cells are about twice as tall as wide, so the maths runs in half-cell units vertically.
"""

from __future__ import annotations

import math
import random

RAMP = ".,:;-~=+*x%#@"
COLORS = ["#f5f3ff", "#ddd6fe", "#c4b5fd", "#a78bfa", "#818cf8", "#60a5fa", "#38bdf8"]
LEVELS = (0.42, 0.6, 0.8, 1.0)            # brightness steps (terminals have no alpha: darken instead)
TWINKLE = "...+*+.."
ARMS, TILT, FLAT, OMEGA = 3, -0.42, 0.42, 2 * math.pi / 150


def _shade(hex_color: str, k: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (round(r * k), round(g * k), round(b * k))


PALETTE = [[_shade(c, k) for k in LEVELS] for c in COLORS]


class Galaxy:
    def __init__(self, cols: int, rows: int, center: float = 0.5, seed: int = 7):
        rnd = random.Random(seed)

        def gauss() -> float:
            return (rnd.random() + rnd.random() + rnd.random() + rnd.random()) / 2 - 1

        self.stars: list[tuple[float, float, float]] = []
        for i in range(1500):
            r = rnd.random() ** 0.7
            self.stars.append((abs(r + gauss() * 0.03),
                               (i % ARMS) * 2 * math.pi / ARMS + r * 4.6 + gauss() * (0.1 + 0.16 * r),
                               0.6 + rnd.random() * 0.6))
        self.stars += [(abs(gauss()) * 0.16, rnd.random() * 2 * math.pi, 1.4) for _ in range(280)]
        self.stars += [(rnd.random() ** 0.6 * 0.95, rnd.random() * 2 * math.pi, 0.55) for _ in range(360)]
        self.cols, self.rows, self.center = cols, rows, center
        n = max(4, cols * rows // 55)
        self.field = [(rnd.randrange(cols), rnd.randrange(rows), rnd.random(), 0.12 + rnd.random() * 0.45,
                       rnd.randrange(len(COLORS))) for _ in range(n)]

    def grid(self, t: float, spin: float | None = None) -> list[list[tuple[str, str] | None]]:
        """Cells of (char, colour) or None for empty sky. t drives the twinkle, spin (default t) the rotation."""
        cols, rows = self.cols, self.rows
        cx, cy = cols * self.center, rows            # y in half-cell units: rows * 2 / 2
        R = min(cols * 0.46, rows * 2 * 0.95)
        dens = [0.0] * (cols * rows)
        rad = [0.0] * (cols * rows)
        rot, ct, st = (t if spin is None else spin) * OMEGA, math.cos(TILT), math.sin(TILT)
        for r0, th, w in self.stars:
            a, rr = th + rot, r0 * R
            x0, y0 = math.cos(a) * rr, math.sin(a) * rr * FLAT
            c, r = int(cx + x0 * ct - y0 * st), int((cy + x0 * st + y0 * ct) / 2)
            if 0 <= c < cols and 0 <= r < rows:
                k = r * cols + c
                dens[k] += w
                rad[k] += r0 * w
        out: list[list[tuple[str, str] | None]] = [[None] * cols for _ in range(rows)]
        for k, d in enumerate(dens):
            if d < 0.5:
                continue
            lvl = min(len(RAMP) - 1, int(math.log2(1 + d) * 2.2))
            col = min(len(COLORS) - 1, int(rad[k] / d * 7.5))
            out[k // cols][k % cols] = (RAMP[lvl], PALETTE[col][min(3, lvl >> 2)])
        for x, y, ph, sp, ci in self.field:
            if out[y][x] is None:
                ch = TWINKLE[int(((t * sp + ph) % 1) * len(TWINKLE))]
                out[y][x] = (ch, PALETTE[ci][3 if ch == "*" else 2 if ch == "+" else 0])
        return out


def render(g: Galaxy, t: float, overlay: list[str] | None = None, overlay_colors: list[str] | None = None,
           at: tuple[int, int] = (2, 2), spin: float | None = None):
    """A rich Text of the galaxy, with optional block text (the TALOS logo) drawn over a cleared box."""
    from rich.text import Text
    cells = g.grid(t, spin)
    if overlay:
        x0, y0 = at
        w = max(len(s) for s in overlay)
        for dy in range(-1, len(overlay) + 1):            # clear a margin round the logo
            for dx in range(-2, w + 2):
                y, x = y0 + dy, x0 + dx
                if 0 <= y < g.rows and 0 <= x < g.cols:
                    cells[y][x] = None
        for dy, line in enumerate(overlay):
            color = (overlay_colors or ["#c4b5fd"])[min(dy, len(overlay_colors or [1]) - 1)]
            for dx, ch in enumerate(line):
                y, x = y0 + dy, x0 + dx
                if ch != " " and 0 <= y < g.rows and 0 <= x < g.cols:
                    cells[y][x] = (ch, "bold " + color)
    text = Text(no_wrap=True, overflow="crop")
    for r, row in enumerate(cells):
        run, style = "", None
        for cell in row:
            ch, st = cell if cell else (" ", "")
            if st != style and run:
                text.append(run, style=style or None)
                run = ""
            run += ch
            style = st
        text.append(run, style=style or None)
        if r < len(cells) - 1:
            text.append("\n")
    return text
