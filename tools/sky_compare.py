"""Real sky photos beside the sim's skies, with numbers (WORKPLAN Phase 16).

usage: sky_compare.py pairs.json out.jpg     pairs: [{"photo": path, "sim": path, "box": [x0,y0,x1,y1] of the photo's sky (0-1), "sbox": same for the sim}]

Numbers, photo / sim, over the sky box: brightness percentiles 5 50 95 (0-255), colourfulness of the darkest and brightest fifths
(CIELAB a, b), and detail: standard deviation of the brightness left in bands of 2-4, 4-8, 8-16, 16-32 and 32-64 px at 960 px wide.
"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

W = 960
def load(p):
    im = Image.open(p).convert("RGB")
    return im.resize((W, round(im.height * W / im.width)), Image.LANCZOS)
def lab(a):
    c = a / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]) / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def stats(im, box):
    a = np.asarray(im, float); h, w = a.shape[:2]
    x0, y0, x1, y1 = box or [0, 0, 1, 1]
    a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    y = a @ np.array([0.2126, 0.7152, 0.0722]); L = lab(a)
    lo, hi = np.percentile(y, [20, 80])
    g = [y] + [gaussian_filter(y, s) for s in (1, 2, 4, 8, 16)]
    return dict(p=np.percentile(y, [5, 50, 95]).round().astype(int).tolist(),
                dark=L[y <= lo].mean(0)[1:].round(0).astype(int).tolist(), bright=L[y >= hi].mean(0)[1:].round(0).astype(int).tolist(),
                detail=[round(float((g[k] - g[k + 1]).std()), 1) for k in range(5)])

if __name__ == "__main__":
    P = json.load(open(sys.argv[1])); rows = []
    for q in P:
        a, b = load(q["photo"]), load(q["sim"])
        sa, sb = stats(a, q.get("box")), stats(b, q.get("sbox", q.get("box")))
        h = 540; r = Image.new("RGB", (W * 2, h + 44), "black")
        for k, (im, s) in enumerate(((a, sa), (b, sb))):
            t = im.crop((0, max(0, (im.height - h) // 2), W, max(0, (im.height - h) // 2) + h)); r.paste(t, (k * W, 44))
            ImageDraw.Draw(r).text((k * W + 8, 6), f"{'PHOTO' if k == 0 else 'SIM'} {q.get('name', '')}\nbright {s['p']}  dark ab {s['dark']}  light ab {s['bright']}  detail {s['detail']}", fill="white")
        rows.append(r)
        print(q.get("name", ""), "\n  photo", sa, "\n  sim  ", sb)
    out = Image.new("RGB", (W * 2, sum(r.height for r in rows))); y = 0
    for r in rows: out.paste(r, (0, y)); y += r.height
    out.save(sys.argv[2], quality=88)
