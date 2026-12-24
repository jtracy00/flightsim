"""Paint the vehicles' map: glass, lamps, shut lines, trim and wheels, drawn from spec.py's curves so they lie on the mesh.
  tools/.venv/bin/python -I tools/blender/vehicles/atlas.py      -> public/assets/vehicles/vehicles.png (one 512 square a kind, stacked)
Channels are shares of a texel, so its smaller copies stay right: r car paint, g glass, b bright (lamps, bare metal, white), a red
lamp; what is left of 1 is black trim, rubber and shut lines. All drawn here: no photo, no badge."""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spec import CARS, HEAVY, KINDS, SIZE, VIEWS, pchip, uv
from boats import BOATS, paint
KINDS = KINDS + list(BOATS)
S = 4
PAINT, GLASS, BRIGHT, RED, BLACK = range(5)

class Page:
    def __init__(s, kind):
        s.k = kind; s.m = [Image.new("L", (512 * S, 512 * S), 255 if c == PAINT else 0) for c in range(4)]; s.d = [ImageDraw.Draw(i) for i in s.m]
    def px(s, view, pts):
        """pts in the view's own metres: side (y, z), top (x, y), front / rear (x, z)"""
        P = np.array(pts, float); q = np.zeros((len(P), 3))
        if view == "side": q[:, 1], q[:, 2] = P[:, 0], P[:, 1]
        elif view == "top": q[:, 0], q[:, 1] = P[:, 0], P[:, 1]
        else: q[:, 0], q[:, 2] = P[:, 0], P[:, 1]
        return [tuple(v) for v in uv(s.k, view, q) * 512 * S]
    def put(s, f, c):
        for i, d in enumerate(s.d): f(d, 255 if i == c else 0)
    def poly(s, view, pts, c):
        p = s.px(view, pts); s.put(lambda d, v: d.polygon(p, fill=v), c)
    def line(s, view, pts, w, c=BLACK):
        p = s.px(view, pts); L = SIZE[s.k][0] if view in ("side", "top") else SIZE[s.k][1]
        px = max(2, w / L * (VIEWS[view][2] - VIEWS[view][0]) * S); s.put(lambda d, v: d.line(p, fill=v, width=int(round(px)), joint="curve"), c)
    def rect(s, view, a, b, c): s.poly(view, [a, (b[0], a[1]), b, (a[0], b[1])], c)
    def disc(s, view, at, r, c):
        a = np.linspace(0, 2 * np.pi, 48); s.poly(view, np.stack([at[0] + np.cos(a) * r, at[1] + np.sin(a) * r], 1), c)
    def wheel(s, dual=False):
        x0, y0, x1, y1 = [v * S for v in VIEWS["wheel"]]; cx, cy, R = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2 - 2 * S
        a = lambda r, c: s.put(lambda d, v: d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=v), c)
        s.put(lambda d, v: d.rectangle([x0, y0, x1, y1], fill=v), BLACK)
        a(R * .70, BRIGHT); a(R * .64, BLACK)
        n = 10 if dual else 5
        for k in range(n):
            t = k / n * 2 * np.pi; w = .085 if dual else .15
            p = [(cx + np.cos(t + q) * r * R, cy + np.sin(t + q) * r * R) for q, r in ((-w * 2.2, .14), (-w, .66), (w, .66), (w * 2.2, .14))]
            s.put(lambda d, v: d.polygon(p, fill=v), BRIGHT)
        a(R * .20, BRIGHT); a(R * .07, BLACK)
    def solid(s):
        x0, y0, x1, y1 = [v * S for v in VIEWS["solid"]]; s.put(lambda d, v: d.rectangle([x0, y0, x1, y1], fill=v), BLACK)
        s.put(lambda d, v: d.rectangle([x0 + 54 * S, y0, x1, y1], fill=v), BRIGHT)           # right half: bare metal
    def out(s): return np.stack([np.asarray(i.resize((512, 512), Image.BOX)) for i in s.m], -1)

def car(kind):
    c = CARS[kind]; g = Page(kind); L, W, H = SIZE[kind]
    top = lambda y: pchip(c["top"], y); belt = lambda y: pchip(c["belt"], y); under = lambda y: pchip(c["under"], y)
    ys = np.linspace(L / 2, -L / 2, 200)
    # ---- side
    if c.get("clad"): g.poly("side", [(y, 0) for y in ys] + [(y, under(y) + c["clad"]) for y in ys[::-1]], BLACK)
    g.poly("side", [(y, 0) for y in ys] + [(y, under(y) + .05) for y in ys[::-1]], BLACK)
    yf, yr = c["side"]; w = np.linspace(yf, yr, 90)
    lo = belt(w) + .025; hi = np.maximum(top(w) - (.105 if H < 1.6 else .125), lo)
    # the frame round the glass, then the panes between the pillars
    ring = [(a, b) for a, b in zip(w, lo - .022)] + [(a, b) for a, b in zip(w[::-1], hi[::-1] + .020)]
    g.poly("side", ring, BLACK); g.poly("side", [(a, b) for a, b in zip(w, lo)] + [(a, b) for a, b in zip(w[::-1], hi[::-1])], GLASS)
    for y, pw in c["pillars"]: g.poly("side", [(y - pw / 2, belt(y)), (y + pw / 2, belt(y)), (y + pw / 2 - .05, top(y) - .09), (y - pw / 2 - .05, top(y) - .09)], BLACK)
    for k, y in enumerate(c["doors"]):
        z0, z1 = under(y) + .10, belt(y)
        g.line("side", [(y, z1), (y + .015, z0 + .16), (y - .02, z0)], .014)
        if k: g.rect("side", (y + .10, belt(y) - .115), (y + .26, belt(y) - .085), BLACK)
    g.line("side", [(y, under(y) + .10) for y in np.linspace(c["doors"][0], c["doors"][-1], 20)], .012)
    # arches and the wheels in them (what far versions show; the near one has them cut out)
    r, tw = c["tyre"]
    for a in c["axles"]:
        g.disc("side", (a, r), r + .055, BLACK); g.disc("side", (a, r), r * .70, BRIGHT); g.disc("side", (a, r), r * .60, BLACK)
        for k in range(5):
            t = k / 5 * 2 * np.pi; g.line("side", [(a, r), (a + np.cos(t) * r * .62, r + np.sin(t) * r * .62)], .06, BRIGHT)
    f, b = L / 2, -L / 2
    zl = belt(f - .14)
    g.poly("side", [(f, zl - .02), (f, zl + .10), (f - .16, zl + .13), (f - .42, zl + .115), (f - .20, zl + .01)], BRIGHT)
    zt = belt(b + .14)
    g.poly("side", [(b, zt - .10), (b, zt + .09), (b + .16, zt + .08), (b + .30, zt + .03), (b + .12, zt - .10)], RED)
    if "bed" in c: g.line("side", [(c["bed"][0] + .13, under(-1) + .1), (c["bed"][0] + .13, belt(-.9))], .022)
    # ---- from above: screen, rear glass, shut lines of the bonnet and boot
    pl = lambda y: pchip(c["plan"], y); rf = lambda y: pchip(c["roof"], y)
    for (y0, y1), t in ((c["screen"], .05), (c["back"], .05)):
        q = np.linspace(y0 - np.sign(y0 - y1) * .02, y1 + np.sign(y0 - y1) * .01, 30)
        for grow, col in ((.0, BLACK), (-.035, GLASS)):
            q2 = q if grow == 0 else q[1:-1]
            hw = np.minimum(rf(q2) + .0, pl(q2)) - .055 + grow
            g.poly("top", [(x, y) for x, y in zip(hw, q2)] + [(-x, y) for x, y in zip(hw[::-1], q2[::-1])], col)
    y0 = c["screen"][0]
    bon = np.linspace(L / 2 - .20, y0 + .02, 40); hw = np.minimum(pl(bon), rf(bon) + .02) - .035
    for s in (1, -1): g.line("top", [(s * x, y) for x, y in zip(hw, bon)], .012)
    g.poly("top", [(-.62 * W / 1.84, y0 + .10), (.62 * W / 1.84, y0 + .10), (.62 * W / 1.84, y0 + .015), (-.62 * W / 1.84, y0 + .015)], BLACK)
    if kind == "sedan": g.line("top", [(.62, -1.86), (.60, -2.30), (-.60, -2.30), (-.62, -1.86)], .012)
    if kind in ("suv", "van"):          # rails along the roof
        for s in (1, -1): g.line("top", [(s * (rf(0) - .05), .0), (s * (rf(0) - .05), c["back"][0] + .1)], .035)
    if kind in ("sedan", "suv"): g.poly("top", [(-.40, -.02), (.40, -.02), (.40, -.55), (-.40, -.55)], BLACK if kind == "suv" else PAINT)
    if "bed" in c:                       # the load bed's floor and the gap behind the cab
        a, e = c["bed"]; g.rect("top", (-W / 2 + .14, a), (W / 2 - .14, e), BLACK)
        g.rect("top", (-W / 2, c["back"][1] - .02), (W / 2, a + .03), BLACK)
    # ---- ends: grille, lamps, bumper, plate
    zb = belt(f - .10); hw = pl(f - .06); u = under(f)
    g.rect("front", (-W, 0), (W, u + .05), BLACK)
    big = kind in ("suv", "pickup")
    gz = (zb - (.26 if big else .13), zb + (.03 if big else -.01)); gw = hw * (.62 if big else .55)
    g.poly("front", [(-gw, gz[1]), (gw, gz[1]), (gw * .92, gz[0]), (-gw * .92, gz[0])], BLACK)
    if big: g.line("front", [(-gw, (gz[0] + gz[1]) / 2), (gw, (gz[0] + gz[1]) / 2)], .03, BRIGHT)
    g.poly("front", [(-hw * .80, u + .07), (hw * .80, u + .07), (hw * .72, u + .20), (-hw * .72, u + .20)], BLACK)
    for s in (1, -1):
        lh = .16 if big else .12
        g.poly("front", [(s * gw * 1.03, zb - lh * .5), (s * gw * 1.03, zb + lh * .45), (s * W / 2, zb + lh * .75), (s * W / 2, zb - lh * .1)], BLACK)
        g.poly("front", [(s * gw * 1.07, zb - lh * .36), (s * gw * 1.07, zb + lh * .34), (s * W / 2, zb + lh * .62), (s * W / 2, zb + .0)], BRIGHT)
        g.rect("front", (s * hw * .74, u + .10), (s * hw * .92, u + .17), BRIGHT)
    g.rect("front", (-.15, u + .21), (.15, u + .32), BRIGHT)
    # (upright screens and rear windows are seen from the ends as well)
    for view, (y0, y1), sc in (("front", c["screen"], 1), ("rear", c["back"], 1)):
        q = np.linspace(y0, y1, 24); z = top(q) - .015; x = np.minimum(rf(q), pl(q)) - .075
        z0 = z.min() + .03
        if view == "rear" and kind == "pickup": z0 = 1.40
        k = z >= z0
        if k.sum() > 2: g.poly(view, [(a, b) for a, b in zip(x[k], z[k])] + [(-a, b) for a, b in zip(x[k][::-1], z[k][::-1])], GLASS)
    zb = belt(b + .12); hw = pl(b + .06); u = under(b)
    g.rect("rear", (-W, 0), (W, u + .07), BLACK)
    tall = kind in ("suv", "van", "hatch", "pickup")
    for s in (1, -1):
        if tall: g.poly("rear", [(s * W / 2, zb - .20), (s * W / 2, zb + .16), (s * (hw - .10), zb + .16), (s * (hw - .16), zb - .18)], RED)
        else: g.poly("rear", [(s * W / 2, zb - .10), (s * W / 2, zb + .09), (s * hw * .48, zb + .07), (s * hw * .52, zb - .07)], RED)
        g.rect("rear", (s * (hw - .22), zb - (.17 if tall else .05)), (s * (hw - .14), zb - (.11 if tall else 0)), BRIGHT)
    g.rect("rear", (-.17, zb - .26), (.17, zb - .13), BRIGHT)
    g.line("rear", [(-hw, u + .26), (hw, u + .26)], .016)
    g.wheel(); g.solid()
    return g.out()

def heavy(kind):
    c = HEAVY[kind]; g = Page(kind); L, W, H = SIZE[kind]; f, b = L / 2, -L / 2
    if kind == "bus":
        g.rect("side", (f, 0), (b, .42), BLACK); g.line("side", [(f, .95), (b, .95)], .05); g.line("side", [(f, 1.35), (b, 1.35)], .04)
        g.rect("side", (f - .30, 1.50), (b + .35, 2.38), BLACK)
        n = 11
        for k in range(n):
            y0 = f - .45 - k * (L - .95) / n; g.rect("side", (y0, 1.56), (y0 - (L - .95) / n + .09, 2.32), GLASS)
        for v, z0 in (("front", 1.25), ("rear", 1.55)):
            g.rect(v, (-W / 2 + .12, z0 - .05), (W / 2 - .12, 2.62), BLACK); g.rect(v, (-W / 2 + .17, z0), (W / 2 - .17, 2.42), GLASS); g.rect(v, (-W, 0), (W, .50), BLACK)
        g.line("front", [(0, 1.2), (0, 2.45)], .05); g.rect("front", (-.55, .62), (.55, 1.02), BLACK)
        for s in (1, -1):
            g.disc("front", (s * .92, .80), .12, BRIGHT); g.disc("rear", (s * 1.02, 1.12), .11, RED); g.disc("rear", (s * 1.02, .82), .09, RED); g.disc("rear", (s * .80, 2.78), .07, RED)
        g.rect("top", (-.35, 2.0), (.35, 1.3), BLACK); g.rect("top", (-.35, -2.4), (.35, -3.1), BLACK)
    else:
        # the cab at the front, a plain body behind: panel seams, doors, lamps
        cab = f - (2.05 if kind == "boxtruck" else 3.0); zw = (1.55, 2.12) if kind == "boxtruck" else (1.95, 2.60)
        g.rect("side", (f, 0), (b, .62 if kind == "boxtruck" else .95), BLACK)
        g.poly("side", [(cab + 1.05, zw[0]), (cab + .16, zw[0]), (cab + .16, zw[1]), (cab + .78, zw[1])], BLACK); g.poly("side", [(cab + .98, zw[0] + .05), (cab + .21, zw[0] + .05), (cab + .21, zw[1] - .05), (cab + .73, zw[1] - .05)], GLASS)
        g.line("side", [(cab + 1.10, .7), (cab + 1.10, zw[0]), (cab + .80, zw[1] + .05)], .02); g.line("side", [(cab + .10, .7), (cab + .10, zw[1])], .02)
        g.rect("side", (cab - .02, 0), (cab - (.16 if kind == "boxtruck" else 1.15), H), BLACK)
        y0 = cab - (.16 if kind == "boxtruck" else 1.15)
        g.rect("side", (y0 - .02, .92 if kind == "boxtruck" else 1.10), (b, 1.02 if kind == "boxtruck" else 1.18), BRIGHT)
        for y in np.arange(y0 - 1.2, b + .3, -1.2): g.line("side", [(y, 1.1), (y, H)], .012)
        for y in np.arange(y0 - .5, b + .2, -1.4): g.rect("side", (y, 1.12), (y - .25, 1.17), RED)
        wx = .82 if kind == "boxtruck" else .92
        g.rect("front", (-wx, zw[0] - .02), (wx, zw[1] + .02), BLACK); g.rect("front", (-wx + .06, zw[0] + .04), (wx - .06, zw[1] - .03), GLASS)
        g.rect("top", (-wx, f), (wx, cab + .6), PAINT); g.rect("top", (-W, cab), (W, y0), BLACK)
        g.rect("front", (-W, 0), (W, .48), BLACK); g.rect("front", (-.62, .72), (.62, 1.22 if kind == "boxtruck" else 1.55), BLACK)
        for z in np.arange(.80, 1.18 if kind == "boxtruck" else 1.5, .11): g.line("front", [(-.58, z), (.58, z)], .022, BRIGHT)
        for s in (1, -1): g.rect("front", (s * .68, .80), (s * .95, 1.02), BRIGHT); g.rect("rear", (s * (W / 2 - .30), .62), (s * (W / 2 - .06), .78), RED); g.rect("rear", (s * (W / 2 - .10), H - .12), (s * (W / 2 - .28), H - .06), RED)
        g.rect("rear", (-W, 0), (W, .58), BLACK); g.line("rear", [(0, .9), (0, H - .12)], .025)
        for s in (1, -1): g.line("rear", [(s * .45, .9), (s * .45, H - .12)], .035, BRIGHT)
        g.line("rear", [(-W / 2 + .05, .88), (W / 2 - .05, .88)], .06, BRIGHT)
    r = c["tyre"][0]
    for i, a in enumerate(c["axles"]):
        for q in ([a + .62, a - .62] if kind == "semi" and i else [a]): g.disc("side", (q, r), r + .05, BLACK); g.disc("side", (q, r), r * .62, BRIGHT); g.disc("side", (q, r), r * .30, BLACK)
    g.wheel(True); g.solid()
    return g.out()

def boat(kind):
    g = Page(kind); paint(kind, g); g.wheel(); g.solid(); return g.out()

if __name__ == "__main__":
    out = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../public/assets/vehicles")); os.makedirs(out, exist_ok=True)
    a = np.concatenate([car(k) if k in CARS else heavy(k) if k in HEAVY else boat(k) for k in KINDS])
    # alpha is stored upside down: a page can only be read back where it is opaque, and nearly all of it has no red lamp
    Image.fromarray(np.concatenate([a[..., :3], 255 - a[..., 3:]], -1), "RGBA").save(os.path.join(out, "vehicles.png"), optimize=True)
    # a picture to look at: shares as colours
    v = a / 255.0; rest = 1 - v.sum(-1, keepdims=True).clip(0, 1)
    rgb = v[..., :1] * [.45, .55, .70] + v[..., 1:2] * [.10, .25, .35] + v[..., 2:3] * [.95, .95, .92] + v[..., 3:4] * [.8, .08, .05] + rest * .06
    im = Image.fromarray((rgb.clip(0, 1) * 255).astype("uint8")); n = len(KINDS)
    sh = Image.new("RGB", (512 * 4, 512 * ((n + 3) // 4)))
    for i in range(n): sh.paste(im.crop((0, 512 * i, 512, 512 * i + 512)), (512 * (i % 4), 512 * (i // 4)))
    if len(sys.argv) > 1: sh.save(sys.argv[1])
    print(a.shape, os.path.getsize(os.path.join(out, "vehicles.png")) // 1024, "KB")
