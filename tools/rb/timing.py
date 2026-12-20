"""Per-stage timing for the region build (WORKPLAN 11.0).

Each stage records, in cache/builds/<slug>/state.json under "timing":
    wall_s       wall-clock seconds
    cpu_s        CPU seconds of the build process and every child it waited for (Pool workers, PDAL, tools)
    cores        cpu_s / wall_s: 1.0 = one core busy all the time; the M1 has 8 (4 fast)
    http_mb      bytes the build's own HTTP client received (tools/rb/net.py), by host
    net_mb       bytes the whole machine received meanwhile (catches PDAL/S3 reads; includes anything else
                 running, and overlaps between stages that run side by side)
    disk_w_mb    bytes the machine wrote meanwhile
    bound        a verdict from the numbers: cpu (cores near the core count), cpu-1 (one core: serial Python),
                 network (data arriving, CPU mostly idle), wait (neither: latency, a slow server, disk)
    budget_s     the stage's budget for this region's area (BUDGETS), and over: true when wall_s exceeds it

The build prints a table at the end (and `region.py timings <slug>` prints it again).
"""
from __future__ import annotations

import math
import os
import resource
import threading
import time

try:
    import psutil
except ImportError:                       # optional: without it there are no machine-wide net/disk numbers
    psutil = None

NCPU = os.cpu_count() or 8
# Half the line speed measured on the reference machine's connection (2026-12-19: 11.8 MB/s from S3 with 24
# connections, WORKPLAN 11.0). A stage receiving faster than this is network-bound. FS_LINE_MB_S overrides.
NET_SAT_MB_S = float(os.environ.get("FS_LINE_MB_S", 11.8)) / 2

# Stage budgets in seconds for a 10 sq mi and a 100 sq mi region (the circle's area, as Phase 11's targets).
# Sum for 10 sq mi ~ 3 min; for 100 sq mi ~ 15 min with lidar running beside the imagery bake.
# Between and outside the two, budgets follow a power law through both points.
BUDGETS = {
    "plan": (10, 15),
    "fetch": (40, 210),                   # fetch_elevation + fetch_imagery + fetch_surroundings, side by side
    "fetch_elevation": (40, 210), "fetch_imagery": (40, 210), "fetch_surroundings": (40, 210),
    "fetch_far": (200, 200),              # the 40 m ring, in the background: a fixed size, server-bound
    "bake_terrain": (25, 120),
    "bake_surroundings": (25, 25),        # the surroundings' colour tiles: a fixed area
    "bake_imagery": (30, 150),
    "lidar": (40, 180),
    "veg": (3, 15),
    "buildings": (10, 60),
    "airfields": (2, 2),
    "roads": (3, 5),
    "forest_type": (5, 15),
    "trees": (15, 90),
    "finalize": (3, 15),
}


def budget(stage: str, area_sqmi: float) -> float | None:
    b = BUDGETS.get(stage)
    if not b:
        return None
    a10, a100 = b
    p = math.log(a100 / a10) / math.log(10)
    return round(a10 * (max(area_sqmi, 0.5) / 10) ** p, 1)


# ------------------------------------------------------------------ HTTP byte counter (net.py feeds it)
_lock = threading.Lock()
HTTP: dict[str, list] = {}                # host -> [bytes, requests, seconds in requests]


def count_http(host: str, nbytes: int, seconds: float) -> None:
    with _lock:
        h = HTTP.setdefault(host, [0, 0, 0.0])
        h[0] += nbytes
        h[1] += 1
        h[2] += seconds


def _http_snapshot() -> dict:
    with _lock:
        return {k: list(v) for k, v in HTTP.items()}


# ------------------------------------------------------------------ snapshots
_net = {"total": 0, "last": None}
_net_lock = threading.Lock()


def _net_bytes() -> int:
    """Bytes received by the machine since the first call, unwrapped: macOS keeps the interface counters in 32
    bits (they wrap every 4.3 GB; luke10's lidar read ~7 GB and showed 1 GB). A sampler thread reads them every
    2 s, so no wrap is missed below ~2 GB/s."""
    with _net_lock:
        v = psutil.net_io_counters().bytes_recv
        if _net["last"] is not None:
            _net["total"] += (v - _net["last"]) % 2 ** 32 if v < _net["last"] else v - _net["last"]
        _net["last"] = v
        return _net["total"]


def _sampler() -> None:
    while True:
        _net_bytes()
        time.sleep(2)


if psutil:
    threading.Thread(target=_sampler, daemon=True, name="net-sampler").start()


def snapshot() -> dict:
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    out = {"t": time.time(), "cpu": s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime, "http": _http_snapshot()}
    if psutil:
        n, d = psutil.net_io_counters(), psutil.disk_io_counters()
        out.update(net=_net_bytes(), disk_w=d.write_bytes if d else 0, disk_r=d.read_bytes if d else 0)
    return out


def delta(a: dict, b: dict, stage: str, area_sqmi: float) -> dict:
    wall = max(b["t"] - a["t"], 1e-3)
    cpu = b["cpu"] - a["cpu"]
    hosts = {}
    for h, (nb, nr, ns) in b["http"].items():
        pa = a["http"].get(h, [0, 0, 0.0])
        if nb - pa[0] > 0 or nr - pa[1] > 0:
            hosts[h] = {"mb": round((nb - pa[0]) / 1e6, 2), "requests": nr - pa[1], "req_s": round(ns - pa[2], 1)}
    http_mb = sum(v["mb"] for v in hosts.values())
    out = {"wall_s": round(wall, 1), "cpu_s": round(cpu, 1), "cores": round(cpu / wall, 2),
           "http_mb": round(http_mb, 1), "hosts": hosts}
    if "net" in a and "net" in b:
        out["net_mb"] = round((b["net"] - a["net"]) / 1e6, 1)   # unwrapped (_net_bytes)
        out["disk_w_mb"] = round((b["disk_w"] - a["disk_w"]) / 1e6, 1)
    net_mb = max(out.get("net_mb", 0.0), http_mb)
    rate = net_mb / wall
    if rate >= NET_SAT_MB_S:              # the line is (nearly) full, whatever the CPU does meanwhile
        bound = "network"
    elif out["cores"] > 0.6 * NCPU:
        bound = "cpu"
    elif out["cores"] > 1.6:
        bound = f"cpu-{round(out['cores'])}"
    elif out["cores"] > 0.7 and rate < 2:
        bound = "cpu-1"
    elif rate >= 0.5 or http_mb > 5:
        bound = "network"
    else:
        bound = "wait"
    out["bound"] = bound
    out["net_mb_s"] = round(rate, 2)
    bud = budget(stage, area_sqmi)
    if bud is not None:
        out["budget_s"] = bud
        out["over"] = wall > bud
    return out


def table(st: dict, area_sqmi: float, stages: list[str]) -> str:
    """The per-stage table from a build state (stages in build order)."""
    rows = [("stage", "wall s", "budget", "cpu s", "cores", "net MB", "MB/s", "disk MB", "bound")]
    tw = 0.0
    for name in stages:
        s = st.get(name, {})
        t = s.get("timing")
        if not t:
            if s.get("done"):
                rows.append((name, f"{s.get('seconds', '?')}", "", "", "", "", "", "", "(no timing)"))
            continue
        tw += t["wall_s"]
        over = " OVER" if t.get("over") else ""
        rows.append((name, f"{t['wall_s']:.0f}", f"{t.get('budget_s', '')}", f"{t['cpu_s']:.0f}", f"{t['cores']:.1f}",
                     f"{max(t.get('net_mb', 0), t['http_mb']):.0f}", f"{t['net_mb_s']:.1f}", f"{t.get('disk_w_mb', 0):.0f}",
                     t["bound"] + over))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[i]) if i in (0, 8) else c.rjust(w[i]) for i, c in enumerate(r)) for r in rows]
    lines.insert(1, "-" * len(lines[0]))
    lines.append(f"sum of stage wall times {tw / 60:.1f} min (fetches run side by side, so the build is shorter)")
    lines.append("net MB of a stage that ran beside others (the fetches) counts the whole machine; per host:")
    hosts: dict = {}
    for name in stages:
        if name == "fetch":
            continue
        for h, v in ((st.get(name, {}).get("timing") or {}).get("hosts") or {}).items():
            if st.get(name, {}).get("group"):
                continue
            a = hosts.setdefault(h, [0.0, 0, 0.0])
            a[0] += v["mb"]; a[1] += v["requests"]; a[2] += v["req_s"]
    # stages of the parallel group share the counters: take the group's own row for them
    g = (st.get("fetch", {}).get("timing") or {}).get("hosts") or {}
    for h, v in g.items():
        a = hosts.setdefault(h, [0.0, 0, 0.0])
        a[0] = max(a[0], v["mb"]); a[1] = max(a[1], v["requests"]); a[2] = max(a[2], v["req_s"])
    for h, (mb, n, rs) in sorted(hosts.items(), key=lambda x: -x[1][0]):
        lines.append(f"  {h:45s} {mb:8.1f} MB  {n:5d} requests  {mb / max(rs, 1e-3):6.2f} MB/s per request")
    return "\n".join(lines)
