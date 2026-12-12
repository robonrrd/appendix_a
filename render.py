"""
Draw the finished level in the style of AD&D 1st edition modules:
flat blue background, white rooms or caverns on a light-blue 10' grid, walls as blue
gaps between spaces, small outlined door squares, solid blue pillars, bold blue room
numbers.
"""

import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from engine import add, mul, unit, poly_area

# All colors sampled from a scan of an original AD&D 1e module.
BG = (68, 147, 190)
WHITE = (255, 255, 255)
GRID = (166, 208, 230)
INK = (68, 147, 190)
WATER = (190, 224, 242)
CHASM = (38, 103, 150)
GAS = (222, 238, 247)
# I believe the TSR house style was Helvetica, but this font is visually
# similar and freely available on all systems
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(px):
    try:
        return ImageFont.truetype(FONT_BOLD, max(8, int(px)))
    except OSError:
        return ImageFont.load_default()


def render(gen, path, ppf=4, ss=2, max_pixels=17_000_000, caption=True):
    # ---- extent ---------------------------------------------------------------
    pts = [p for a in gen.areas.values() for poly in a.polys for p in poly]
    pts += [m.pos for m in gen.markers] + [d.pos for d in gen.doors]
    minx = math.floor((min(p[0] for p in pts) - 25) / 10) * 10
    maxx = math.ceil((max(p[0] for p in pts) + 25) / 10) * 10
    miny = math.floor((min(p[1] for p in pts) - 35) / 10) * 10
    maxy = math.ceil((max(p[1] for p in pts) + 25) / 10) * 10
    wft, hft = maxx - minx, maxy - miny
    S = ppf * ss
    while wft * hft * S * S > max_pixels and S > ss * 1.5:
        S -= 0.5
    Wpx, Hpx = int(wft * S), int(hft * S)

    def P(p):
        return ((p[0] - minx) * S, (maxy - p[1]) * S)

    # ---- label raster ----------------------------------------------------------
    lab_img = Image.new("I", (Wpx, Hpx), 0)
    ld = ImageDraw.Draw(lab_img)
    for aid in sorted(gen.areas):
        for poly in gen.areas[aid].polys:
            ld.polygon([P(p) for p in poly], fill=aid)
    L = np.asarray(lab_img).astype(np.int32)
    del lab_img
    floor = L > 0

    # ---- walls: boundaries between two different spaces that are not open to each other
    K = 1 << 20
    open_codes = (
        np.array([a * K + b for a, b in gen.open_pairs], dtype=np.int64)
        if gen.open_pairs
        else np.zeros(0, dtype=np.int64)
    )
    wall_y, wall_x = [], []
    for A, B, dy, dx in ((L[:, :-1], L[:, 1:], 0, 1), (L[:-1, :], L[1:, :], 1, 0)):
        m = (A != B) & (A > 0) & (B > 0)
        ys, xs = np.nonzero(m)
        pa, pb = A[ys, xs].astype(np.int64), B[ys, xs].astype(np.int64)
        code = np.minimum(pa, pb) * K + np.maximum(pa, pb)
        keep = ~np.isin(code, open_codes)
        wall_y.append(ys[keep] + dy * 0.5)
        wall_x.append(xs[keep] + dx * 0.5)
    wy = np.concatenate(wall_y).astype(np.int64) if wall_y else np.zeros(0, np.int64)
    wx = np.concatenate(wall_x).astype(np.int64) if wall_x else np.zeros(0, np.int64)
    wallmask = np.zeros((Hpx, Wpx), dtype=bool)
    # Wall half-thickness in feet (full thickness 1.5').  A square kernel, not a round one, so that a wall that
    # stops (at a door, say) ends in a flat square end instead of a rounded cap.
    r = max(1, int(round(0.75 * S)))
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            yy, xx = wy + dy, wx + dx
            ok = (yy >= 0) & (yy < Hpx) & (xx >= 0) & (xx < Wpx)
            wallmask[yy[ok], xx[ok]] = True
    del L

    # ---- colour ----------------------------------------------------------------
    arr = np.empty((Hpx, Wpx, 3), dtype=np.uint8)
    arr[:] = BG
    arr[floor] = WHITE
    gw = max(1, int(round(0.45 * S)))
    colm = np.zeros(Wpx, dtype=bool)
    rowm = np.zeros(Hpx, dtype=bool)
    for gx in range(int(minx), int(maxx) + 1, 10):
        x0 = int((gx - minx) * S) - gw // 2
        colm[max(0, x0) : max(0, x0 + gw)] = True
    for gy in range(int(miny), int(maxy) + 1, 10):
        y0 = int((maxy - gy) * S) - gw // 2
        rowm[max(0, y0) : max(0, y0 + gw)] = True
    grid = floor & (colm[None, :] | rowm[:, None])
    arr[grid] = GRID
    arr[wallmask & floor] = BG
    del floor, grid, wallmask
    img = Image.fromarray(arr)
    del arr
    d = ImageDraw.Draw(img)
    lw = max(1, int(round(0.5 * S)))

    # ---- stairs ------------------------------------------------------------------
    for st in gen.stairs:
        u, n = unit(st["h"]), unit(st["h"] + 90)
        k = 0.0
        while k <= st["length"] + 1e-6:
            c = add(st["pos"], mul(u, k))
            a = add(c, mul(n, st["width"] / 2.0))
            b = add(c, mul(n, -st["width"] / 2.0))
            d.line([P(a), P(b)], fill=INK, width=max(1, lw // 2))
            k += 2.5
    # ---- water, chasms, gas -----------------------------------------------------
    for g in gen.gas:
        d.polygon([P(p) for p in g], fill=GAS)
    for wtr in gen.water:
        kind = wtr["kind"]
        d.polygon([P(p) for p in wtr["poly"]], fill=CHASM if kind == "chasm" else WATER)
        if kind in ("stream", "river", "pool", "lake"):
            xs = [p[0] for p in wtr["poly"]]
            ys = [p[1] for p in wtr["poly"]]
            if kind in ("pool", "lake"):
                cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
                for i, f in enumerate((0.35, 0.65)):
                    ww, hh = (max(xs) - min(xs)) * f / 2, (max(ys) - min(ys)) * f / 2
                    a0 = [
                        (cx + ww * math.cos(t) * 0.9, cy + hh * math.sin(t) * 0.9)
                        for t in np.linspace(0.3 + i, 2.2 + i, 12)
                    ]
                    d.line([P(p) for p in a0], fill=INK, width=max(1, lw // 2))
            else:
                u, n = unit(wtr["h"]), unit(wtr["h"] + 90)
                for lat in (-wtr["width"] / 4.0, wtr["width"] / 4.0):
                    line = []
                    for t in np.linspace(0, wtr["length"], 24):
                        c = add(
                            add(wtr["pos"], mul(u, t)),
                            mul(n, lat + 1.2 * math.sin(t * 0.9)),
                        )
                        line.append(P(c))
                    d.line(line, fill=INK, width=max(1, lw // 2))
        if wtr.get("bridge") in ("bridge", "jump", "boat"):
            u, n = unit(wtr["h"]), unit(wtr["h"] + 90)
            mid = add(wtr["pos"], mul(u, wtr["length"] / 2.0))
            if wtr["bridge"] == "bridge":
                bw = 5.0
                poly = [
                    add(add(mid, mul(u, wtr["length"] / 2.0 + 2)), mul(n, bw / 2)),
                    add(add(mid, mul(u, wtr["length"] / 2.0 + 2)), mul(n, -bw / 2)),
                    add(add(mid, mul(u, -wtr["length"] / 2.0 - 2)), mul(n, -bw / 2)),
                    add(add(mid, mul(u, -wtr["length"] / 2.0 - 2)), mul(n, bw / 2)),
                ]
                d.polygon(
                    [P(p) for p in poly], fill=WHITE, outline=INK, width=max(1, lw // 2)
                )
            elif wtr["bridge"] == "boat":
                c = P(add(mid, mul(n, wtr["width"] / 4.0)))
                d.ellipse(
                    [c[0] - 4 * S, c[1] - 2 * S, c[0] + 4 * S, c[1] + 2 * S],
                    fill=WHITE,
                    outline=INK,
                    width=lw // 2 or 1,
                )
            else:
                for sgn in (-1, 1):
                    c = P(add(mid, mul(u, sgn * 0)))
                d.line(
                    [
                        P(add(mid, mul(n, wtr["width"] / 2.0))),
                        P(add(mid, mul(n, -wtr["width"] / 2.0))),
                    ],
                    fill=WHITE,
                    width=lw,
                )
    # ---- pillars ----------------------------------------------------------------
    pr = 2.5 * S

    def pillar(p):
        c = P(p)
        d.ellipse([c[0] - pr, c[1] - pr, c[0] + pr, c[1] + pr], fill=INK)

    for a in gen.areas.values():
        for sg in a.segments:
            if not sg["style"]:
                continue
            length = math.dist(sg["p0"], sg["p1"])
            u, n = unit(sg["h"]), unit(sg["h"] + 90)
            k = 5.0
            while k < length:
                c = add(sg["p0"], mul(u, k))
                if sg["style"] == "col_center":
                    pillar(c)
                elif sg["style"] == "col_double":
                    pillar(add(c, mul(n, sg["width"] / 4.0)))
                    pillar(add(c, mul(n, -sg["width"] / 4.0)))
                elif sg["style"] == "gallery":
                    pillar(add(c, mul(n, sg["width"] / 2.0 - 10)))
                    pillar(add(c, mul(n, -(sg["width"] / 2.0 - 10))))
                k += 10.0
    for kind, x, y, rr in gen.extras:
        c = P((x, y))
        rad = 2.5 * S
        if kind == "well":
            d.ellipse(
                [c[0] - rad, c[1] - rad, c[0] + rad, c[1] + rad],
                fill=WHITE,
                outline=INK,
                width=lw,
            )
        else:
            d.rectangle([c[0] - rad, c[1] - rad, c[0] + rad, c[1] + rad], fill=INK)
    # ---- doors ------------------------------------------------------------------
    for dr in gen.doors:
        u, n = unit(dr.heading), unit(dr.heading + 90)
        if dr.kind == "secret":
            # A gap in the wall holding an "S" with a line through it.  The S is turned so that its long
            # (top-to-bottom) axis runs along the wall, i.e. along the long side of an ordinary door, and the line
            # runs the same way through the middle of the S.
            long_ft, thick_ft = 7.0, 5.0
            gap = [
                add(add(dr.pos, mul(u, thick_ft / 2)), mul(n, long_ft / 2)),
                add(add(dr.pos, mul(u, thick_ft / 2)), mul(n, -long_ft / 2)),
                add(add(dr.pos, mul(u, -thick_ft / 2)), mul(n, -long_ft / 2)),
                add(add(dr.pos, mul(u, -thick_ft / 2)), mul(n, long_ft / 2)),
            ]
            d.polygon([P(p) for p in gap], fill=WHITE)
            fpx = int(6.5 * S)
            tile = Image.new("RGBA", (fpx * 3, fpx * 3), (0, 0, 0, 0))
            ImageDraw.Draw(tile).text(
                (fpx * 1.5, fpx * 1.5),
                "S",
                fill=INK + (255,),
                font=font(fpx),
                anchor="mm",
            )
            # glyph "up" is world north (90 degrees); we want it along n (heading + 90): turn it by `heading`
            tile = tile.rotate(dr.heading, resample=Image.BICUBIC)
            cx, cy = P(dr.pos)
            img.paste(tile, (int(cx - tile.width / 2), int(cy - tile.height / 2)), tile)
            d.line(
                [
                    P(add(dr.pos, mul(n, long_ft / 2))),
                    P(add(dr.pos, mul(n, -long_ft / 2))),
                ],
                fill=INK,
                width=max(1, lw // 2 * 2),
            )
            continue
        quad = [
            add(add(dr.pos, mul(u, 2.4)), mul(n, 3.2)),
            add(add(dr.pos, mul(u, 2.4)), mul(n, -3.2)),
            add(add(dr.pos, mul(u, -2.4)), mul(n, -3.2)),
            add(add(dr.pos, mul(u, -2.4)), mul(n, 3.2)),
        ]
        d.polygon([P(p) for p in quad], fill=WHITE, outline=INK, width=lw)
        if dr.kind == "oneway":
            tri = [
                add(dr.pos, mul(u, 1.6)),
                add(add(dr.pos, mul(u, -1.2)), mul(n, 1.6)),
                add(add(dr.pos, mul(u, -1.2)), mul(n, -1.6)),
            ]
            d.polygon([P(p) for p in tri], fill=INK)
        elif dr.kind == "illusion":
            d.text(P(dr.pos), "I", fill=INK, font=font(4.5 * S), anchor="mm")
    # ---- room numbers -----------------------------------------------------------
    for a in gen.areas.values():
        if not a.label:
            continue
        poly = max(a.polys, key=poly_area)
        A = poly_area(poly)
        cx = cy = 0.0
        for i in range(len(poly)):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % len(poly)]
            cr = x1 * y2 - x2 * y1
            cx += (x1 + x2) * cr
            cy += (y1 + y2) * cr
        signed = (
            sum(
                poly[i][0] * poly[(i + 1) % len(poly)][1]
                - poly[(i + 1) % len(poly)][0] * poly[i][1]
                for i in range(len(poly))
            )
            / 2.0
        )
        c = (cx / (6 * signed), cy / (6 * signed)) if abs(signed) > 1e-9 else poly[0]
        size = 8 if A >= 150 else 6
        d.text(P(c), str(a.label), fill=INK, font=font(size * S), anchor="mm")
    # ---- trap / monster / stair markers ------------------------------------------
    for m in gen.markers:
        c = P(m.pos)
        rad = 4.2 * S
        d.ellipse(
            [c[0] - rad, c[1] - rad, c[0] + rad, c[1] + rad],
            fill=WHITE,
            outline=INK,
            width=lw,
        )
        if m.glyph == "S":
            t = m.text.lower()
            g = "\u2193" if "down" in t else "\u2191" if "up" in t else "S"
        else:
            g = f"{m.glyph}{m.num}" if m.glyph in "TW" else m.glyph
        d.text(
            c, g, fill=INK, font=font(3.6 * S if len(g) > 1 else 4.4 * S), anchor="mm"
        )
    if caption:
        d.text(
            (8 * S, Hpx - 14 * S),
            f"RANDOM DUNGEON  -  seed {gen.seed}  -  1 square = 10 ft",
            fill=WHITE,
            font=font(5 * S),
            anchor="lm",
        )
    if S != ppf:
        img = img.resize((int(Wpx * ppf / S), int(Hpx * ppf / S)), Image.LANCZOS)
    img.save(path)
    return img.size
