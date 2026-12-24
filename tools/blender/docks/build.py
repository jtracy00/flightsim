"""Timber pier parts (WORKPLAN 19.8): one bay of deck and one piling, three versions each by distance.
  blender -b --factory-startup -P tools/blender/docks/build.py
-> public/assets/docks/docks.bin (20 bytes a vertex, then 16-bit indices) and docks.json
The sim lays bays end to end to the length, width and height of each pier found in the photo (tools/rb/docks.py), so a vertex says
what it holds on to instead of being scaled: position (3 floats; x from the side it belongs to, y 0..1 along the bay, z from the
deck's top or from the water), normal (3 signed bytes) + side (-1 left edge, 0 middle, 1 right edge), then 4 signed bytes: from
water (0) or deck (1), the plank's own shade, what it is (0 plank, 1 beam, 2 piling, 3 cut end), how much sky it sees.
Sizes, common US marina practice (Chesapeake timber piers): 2 x 6 in deck planks (38 x 140 mm) laid across with a 6 mm gap, 2 x 10 in
stringers and edge boards, 12 in round pilings about 10 ft apart, standing 0.6-1.2 m over the deck. No maker's product."""
import json, math, os
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../..")); OUT = os.path.join(ROOT, "public/assets/docks")
BAY, PLANK, GAP, T = 3.05, .140, .006, .038
rng = np.random.default_rng(19)
WATER, DECK = 0, 1

def box(x, y, z, side, lean=(0, 0), bevel=0.0, faces="xXyYzZ"):
    """corners as (x offset, side) pairs for the two ends; y in metres of a full bay"""
    V = [(x[i] , y[j], z[k] + (lean[i] if k else 0)) for i in (0, 1) for j in (0, 1) for k in (0, 1)]; S = [side[i] for i in (0, 1) for _ in range(4)]
    F = dict(x=(0, 1, 3, 2), X=(4, 6, 7, 5), y=(0, 4, 5, 1), Y=(2, 3, 7, 6), z=(0, 2, 6, 4), Z=(1, 5, 7, 3))
    return V, S, [F[f] for f in faces]
class Part:
    def __init__(s): s.P, s.N, s.S, s.E = [], [], [], []
    def tri(s, p, n, sd, e):
        # wound to face its normal when the bay is 2 m wide
        q = [np.array([a[0] + b, a[1], a[2]]) for a, b in zip(p, sd)]
        if np.dot(np.cross(q[1] - q[0], q[2] - q[0]), np.mean(n, 0)) < 0: p, n, sd = p[::-1], n[::-1], sd[::-1]
        s.P += p; s.N += n; s.S += sd; s.E += [e(a) if callable(e) else e for a in p]
    def add(s, b, e):
        V, S, F = b; V = [np.array(v, float) for v in V]
        for f in F:
            q = [V[i] + np.array([S[i], 0, 0]) for i in f]; n = np.cross(q[1] - q[0], q[2] - q[0]); n /= np.linalg.norm(n)
            c = np.mean(q, 0) - np.mean([v + np.array([t, 0, 0]) for v, t in zip(V, S)], 0)
            if n @ c < 0: n = -n
            for t in ((0, 1, 2), (0, 2, 3)): s.tri([V[f[i]] for i in t], [n] * 3, [S[f[i]] for i in t], e)
def deck(lod):
    p = Part()
    if lod == 0:
        n = round(BAY / (PLANK + GAP)); w = BAY / n
        for k in range(n):                        # each plank a little off its neighbours: height, ends, twist, shade
            h, tw, a, b, tone = rng.normal(0, .0016), rng.normal(0, .0015), rng.normal(0, .007), rng.normal(0, .007), rng.uniform(-1, 1)
            y0, y1 = k * w + GAP / 2, (k + 1) * w - GAP / 2
            p.add(box((-.03 + a, .03 + b), (y0, y1), (h - T, h), (-1, 1), (tw, -tw), faces="xXyYZ"), (DECK, tone, 0, 1))
        p.add(box((0, 0), (0, BAY), (-T - .02, -T - .008), (-1, 1), faces="Z"), (DECK, -1, 1, .12))        # what shows between the planks: dark
    else:
        p.add(box((-.03, .03), (0, BAY), (-T, 0), (-1, 1), faces="xXZ" + ("yY" if lod == 2 else "")), (DECK, 0, 0, 1))
    if lod < 2:
        zz = (-T - .235, -T)
        for sd, x in ((-1, (0, .045)), (1, (-.045, 0))): p.add(box(x, (0, BAY), zz, (sd, sd), faces="xXz"), (DECK, .2, 1, .55))      # edge boards
        if lod == 0:
            p.add(box((-.022, .022), (0, BAY), zz, (0, 0), faces="xXz"), (DECK, -.2, 1, .2))
            for y in (0.0, BAY / 2): p.add(box((-.02, .02), (y - .075, y + .075), (-T - .43, -T - .235), (-1, 1), faces="xXyYz"), (DECK, 0, 1, .35))       # caps the stringers lie on
        else: p.add(box((0, 0), (0, BAY), (-T - .235, -T - .234), (-1, 1), faces="z"), (DECK, 0, 1, .2))
    else: p.add(box((0, 0), (0, BAY), (-.26, -T), (-1, 1), faces="xXyYz"), (DECK, 0, 1, .4))
    p.P = [np.array([a[0], a[1] / BAY, a[2]]) for a in p.P]
    return p
def piling(lod):
    n = (12, 7, 4)[lod]; p = Part(); R = .15
    # (radius, height, from): a slight taper, a worn edge, the sawn top
    prof = [(.158, -.9, WATER), (.156, .0, WATER), (.154, .55, WATER), (.146, -.03, DECK), (.128, 0, DECK)] if lod == 0 else [(.158, -.9, WATER), (.146, 0, DECK)]
    wob = rng.normal(0, .004, n) if lod == 0 else np.zeros(n)
    t = np.arange(n) / n * 2 * math.pi
    for (r0, z0, a0), (r1, z1, a1) in zip(prof, prof[1:]):
        for k in range(n):
            j = (k + 1) % n; q = [((r0 + wob[k]) * math.cos(t[k]), (r0 + wob[k]) * math.sin(t[k]), z0, a0), ((r0 + wob[j]) * math.cos(t[j]), (r0 + wob[j]) * math.sin(t[j]), z0, a0),
                                  ((r1 + wob[j]) * math.cos(t[j]), (r1 + wob[j]) * math.sin(t[j]), z1, a1), ((r1 + wob[k]) * math.cos(t[k]), (r1 + wob[k]) * math.sin(t[k]), z1, a1)]
            nn = [np.array([math.cos(t[i]), math.sin(t[i]), 1.0 if a1 == a0 == DECK else 0.0]) for i in (k, j, j, k)]; nn = [v / np.linalg.norm(v) for v in nn]
            for i in ((0, 1, 2), (0, 2, 3)):
                p.P += [np.array(q[c][:3]) for c in i]; p.N += [nn[c] for c in i]; p.S += [0] * 3; p.E += [(q[c][3], 0, 2, 1 if q[c][3] else .7) for c in i]
    r = prof[-1][0]
    for k in range(1, n - 1):
        for c in (0, k, k + 1): p.P.append(np.array([(r + wob[c]) * math.cos(t[c]), (r + wob[c]) * math.sin(t[c]), 0.0])); p.N.append(np.array([0, 0, 1.0])); p.S.append(0); p.E.append((DECK, 0, 3, 1))
    return p
def pack(p):
    v = np.zeros(len(p.P), dtype=[("p", "<f4", 3), ("n", "i1", 4), ("e", "i1", 4)]); E = np.array(p.E, float); E[:, 2] = E[:, 2] / 3
    v["p"] = np.round(np.array(p.P), 4); v["n"][:, :3] = np.round(np.array(p.N) * 127); v["n"][:, 3] = np.array(p.S) * 127; v["e"] = np.round(np.clip(E, -1, 1) * 127)
    q, inv = np.unique(v.view("V20").ravel(), return_inverse=True); return q.tobytes(), inv.astype("<u2"), len(q)
if __name__ == "__main__":
    vb, ib, meta, vo, io = b"", [], {}, 0, 0
    for k, fn in dict(deck=deck, piling=piling).items():
        meta[k] = dict(lods=[])
        for lod in range(3): q, i, n = pack(fn(lod)); vb += q; ib.append(i); meta[k]["lods"].append([io, len(i), vo]); io += len(i); vo += n
        print("KIND", k, [l[1] // 3 for l in meta[k]["lods"]], flush=True)
    I = np.concatenate(ib); os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, "docks.bin"), "wb").write(vb + I.tobytes() + b"\0" * (len(I) % 2 * 2))
    json.dump(dict(vertices=vo, indices=io, stride=20, bay=BAY, kinds=meta), open(os.path.join(OUT, "docks.json"), "w"), indent=1); print("docks.bin", (len(vb) + 2 * len(I)) / 1024, "KB")
