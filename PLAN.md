> **Superseded for planning by WORKPLAN.md** (2026-12-14). Kept for the platform rationale.

# FlightSim: web-native F/A-18 sim over real terrain
> **Read GOALS.md first**: generic pipeline, fast iteration on small look-dev sites, honest comparison to real photos.

*Drafted 2026-12-04. Builds on `~/Documents/UE` (terrapipe pipeline, Lexington Park / Guntersville AOIs). Nothing here is decided until Jay signs off.*

## 0. The short answer

**Yes, drop Unreal.** On this M1 / 8 GB machine Unreal was already running in its SM5 fallback (no Nanite, no hardware Lumen) while swapping 8–9 GB, so we were paying for an engine we couldn't use. Almost everything that makes the UE renders look good lives in **terrapipe**, not in Unreal: lidar terrain, NAIP colour, lidar-placed trees with species forms, procedural facades, fitted road ribbons, FAA lights and NVG weights. That pipeline is engine-agnostic Python and ports straight across.

A custom renderer built *only* for a flight sim (view from 100 ft to 50,000 ft, moving at 150–1,000 kt) can beat general-purpose UE on this machine, because it can make choices UE can't: terrain and imagery streamed in a quadtree, trees as impostors beyond ~300 m, one sun, no editor in memory.

Where we will **not** match a big-GPU Unreal: ground-level close-ups with full dynamic global illumination, and photoreal clutter at eye height. For a jet that's rarely the shot that matters, except on the ramp and the runway, which we'll hand-tune.

---

## 1. Platform

| Option | Verdict |
|---|---|
| **TypeScript + WebGPU (custom WGSL)** in the system browser, plus a small native **helper** (decided 2026-12-15, see below) | **Chosen.** Fast to iterate (hot reload, in-browser captures and metrics), Chrome, Edge and Safari all ship WebGPU. The helper adds what a browser can't do (UDP, disk writes) for a few MB. |
| Electron | Gives UDP and disk access, but bundles a second Chromium (~100 MB download, 200+ MB installed). Rejected: the app must stay as light as possible. |
| Tauri | ~5–10 MB using the system web view, but no WebGPU in Linux's WebKitGTK, and two engines to test (WebKit, Chromium). Optional later as a window around the helper on macOS/Windows, not needed. |
| Rust + wgpu native | Leaner and faster, slower to iterate. Kept as the escape hatch (triggers below); WGSL shaders carry over nearly unchanged. |
| Swift + Metal | Best on Apple hardware, Mac-only forever. No. |
| Godot / Bevy | Engine overhead again, and terrain/atmosphere would still be custom. No. |

### Runtime shape: browser + helper (decision 2026-12-15)
One small Rust program, `simhost`, prebuilt per OS (a few MB, no runtime dependencies), is the only thing
a machine runs besides a WebGPU browser:
1. **Serves** the built app (`dist/`), `regions/` and `public/assets/` straight from disk on localhost.
   Node and Vite stay development tools (hot reload); a user never needs them.
2. **Disk writes** the page asks for (settings, caches, saved flights, region builds) through a small
   local HTTP API limited to the project's own folders.
3. **UDP bridge:** listens for pose packets from other sims or the physics process and forwards them to
   the page over a WebSocket (the visuals/physics split, WORKPLAN Phase 9). Outgoing UDP too, if needed.
4. **Launches** Chrome or Edge in app mode (`--app=http://localhost:<port>`: own window, no tabs or
   address bar), falling back to the default browser (Safari on macOS 26+).

Requirements on a machine: a current Chrome or Edge (any OS) or Safari (macOS 26+); on Linux, Chrome.
"Clone and run": clone, fetch the region data (zip, LFS or `region.py import`), run `simhost`.
Memory: same as running the sim in Chrome; no second browser engine.

Revisit going fully native (Rust + wgpu, reusing WGSL, region format and tools) only if one of these shows
up in measurements or requirements:
- frame time limited by JavaScript CPU work even after moving it into workers;
- devices a browser can't reach even with the helper's help (TrackIR, full HOTAS beyond WebHID,
  multi-monitor views);
- frame-timing control the visuals-only app needs.
To keep that cheap: `src/sim` stays free of DOM and rendering code, shaders stay plain WGSL, the region
format stays versioned and runtime-neutral.

Architecture:
```
FlightSim/
  pipeline/      terrapipe (moved or symlinked from ~/Documents/UE/pipeline) + new `webtiles` export step
  data/          tile pyramids (gitignored, regenerable)
  sim/           FDM, systems, FCS: pure TypeScript, no rendering; runs in a Web Worker at fixed rate; also runs headless in Node for tests
  render/        WebGPU renderer: terrain, atmosphere, clouds, trees, buildings, water, aircraft, effects
  cockpit/       3D cockpit, HUD + display page renderers, clickable switches
  app/           input (keyboard, gamepad, HOTAS), camera, audio, UI
  simhost/       Rust helper: static server, disk-write API, UDP<->WebSocket bridge, browser launcher
  aircraft/      F/A-18 aero tables, mass/geometry, engine decks, model files
  tests/         flight-test cards checked against published performance
```

Key engineering choices
- **Float64 world, float32 GPU:** physics in ECEF/local-tangent doubles; rendering camera-relative (floating origin) so there's no jitter 100 km from the start point.
- **Sim/render split:** FDM at 240 Hz in a Worker (RK4), renderer interpolates. Deterministic, replayable, testable without a GPU.
- **Memory budget (8 GB machine):** ~2 GB total for the app; all textures **KTX2 / Basis (ASTC on M1)**, meshes **meshopt**-compressed; strict LRU tile cache.
- **Target:** 60 fps at ~1440×900 with dynamic resolution; 30 fps floor in heavy scenes.

---

## 2. Terrain and world

### Coverage: the jet changes the scale
At 450 kt the existing 2 km tile goes by in 9 seconds. We need a world of ~**150 × 150 km** with detail graded by distance from a hero area. Happily, the Lexington Park tile is next to **NAS Patuxent River (KNHK)**, the Navy's flight-test base for the Hornet family. That's the hero airfield.

| Ring | Area | Terrain | Ground colour | 3D content |
|---|---|---|---|---|
| Hero | ~20 × 20 km around KNHK | 3DEP lidar DEM 1 m | NAIP 0.3–0.6 m | every lidar tree, every building, fitted roads, airfield lighting, water |
| Mid | ~60 × 60 km | 3DEP 1–3 m | NAIP downsampled to 1–2 m | trees from lidar/canopy density as impostors, buildings as simple extrusions |
| Far | ~150 × 150 km | 3DEP 10 m | NAIP 8–16 m + colour grade | canopy as a textured heightfield offset only |
| Horizon | beyond | 3DEP 30 m / SRTM | low-res | curvature + atmosphere |

Disk: roughly 20–40 GB of tiles (140 GB free). Fetch time: a few hours unattended, cached.

### Pipeline changes (terrapipe)
- New step **`webtiles`**: writes a quadtree pyramid per layer: heights as 16-bit tiles with skirts, imagery as KTX2, trees as binary instance buffers (pos, height, crown, form, hue), buildings and roads as per-tile glb + meshopt, lights as binary buffers.
- AOI config grows a `rings:` block so one config builds the graded world.
- Batch fetching per tile so 60 × 60 km runs without loading everything into RAM.
- Keep every existing step and rule (public-domain federal data only, no OSM).

### Renderer features (in build order)
1. **CDLOD terrain** with geomorphing (no popping), normals from height, NAIP drape with colour grade + detail textures up close by land-cover class (the "data as instructions" idea from TERRAIN_PLAN.md).
2. **Physically based sky and aerial perspective** (Hillaire-style LUTs): correct haze with altitude, sunsets, a real horizon line from 40,000 ft.
3. **Shadows:** cascaded shadow maps for near terrain/trees/buildings, plus baked terrain horizon shadowing for low sun.
4. **Trees:** port `make_trees.py` output. Full meshes < ~150 m, **octahedral impostors** (baked offline from the same procedural trees, so they match) to the tile edge, canopy-coloured terrain beyond. This is how 32k trees per km² becomes cheap.
5. **Buildings:** reuse `buildings.glb` + the `M_Building4` facade logic rewritten as a WGSL shader.
6. **Roads:** reuse the fitted ribbons and `ROAD_HLSL` box-filtered line logic.
7. **Water:** Chesapeake Bay and the Patuxent: wave normal maps, Fresnel, sun glint, planar/SSR reflections. (Big visual win; the bay is half the scenery.)
8. **Volumetric clouds:** raymarched at quarter resolution with temporal reprojection; weather presets.
9. **Night/NVG:** port `lights.csv` + `night_ground.png` + the NVG phosphor post-process. All the hard tuning work is already done.
10. **Post:** auto-exposure, bloom, filmic tone map, TAA, heat haze behind nozzles.

**Acceptance test for this section:** render the same camera presets as `capture.py` (approach, lowpass, heli, town) and put them side by side with the UE renders. Ship nothing until those comparisons hold up.

---

## 3. The aircraft: what public data exists

### Honest constraint
There is **no public, high-fidelity aerodynamic dataset for the F/A-18E/F Super Hornet.** Its NATOPS manual is distribution-restricted (we won't use leaked copies), and its wind-tunnel database is Boeing/Navy property. What *is* public domain is unusually good for the **legacy F/A-18 Hornet** (A/B/C/D), thanks to NASA:

| Source | What it gives us |
|---|---|
| NASA HARV simulation model (NASA TM-110216, 1996, *"Simulation Model of the F/A-18 High Angle-of-Attack Research Vehicle…"*) | Full nonlinear aero database to very high AoA, F404 engine model, actuator models, baseline control laws, mass properties |
| NASA TM-107601 (1992, *"Simulation Model of a Twin-Tail, High Performance Airplane"*) | Earlier F/A-18 aero/engine/FCS model, used widely in academic control papers |
| NASA / Navy papers on the E/F **abrupt wing stall** program, NASA Dryden/Armstrong F/A-18 flight reports | E/F-specific aero behaviour at high AoA, wing-drop data, some wind-tunnel results |
| Public specs (Navy fact files, GE F404 public data, GAO/CRS reports) | Geometry, weights, fuel, thrust, speeds, ceiling, approach speed and AoA |
| DVIDS / Navy photos and video (U.S. government works, public domain) | Exterior and cockpit references for modelling; engine and cockpit audio |

*Exact document numbers and contents get verified when Phase 2 starts.*

### The approach (decided 2026-12-04: legacy Hornet)
**Fly the legacy F/A-18C (A–D family)**, where the NASA HARV and TM-107601 data apply directly with no rescaling: the aero tables, F404 engine decks, actuator models, control laws and mass properties are the real airframe's. Then **tune and verify against published numbers** (approach on-speed AoA ~8.1°, approach speed at landing weight, max Mach ~1.8, ceiling, g and roll-rate limits) with the automated test cards. The coefficients are measured, not derived, which is the point of choosing this jet.

### Flight dynamics (what "lifelike" means here)
- 6-DOF rigid body, quaternions, RK4 at 240 Hz; fuel burn moves CG and inertia.
- Aero: table lookups in α, β, Mach, altitude, surface deflections, rates; LEF/TEF scheduled with AoA and Mach as the real FCS does; ground effect; stores drag.
- **Fly-by-wire FCS** (Hornet-style CAS): g/pitch-rate command blended to AoA command at low speed, roll-rate command, rudder-aileron interconnect, AoA and g limiters, power-approach mode with gear down, stall/departure behaviour when you defeat it. This is what makes it *feel* like a Hornet rather than a generic jet.
- Engines: two independent F404 models: spool-up lag, idle/mil/AB staging, fuel flow, nozzle area, failure modes, asymmetric thrust.
- Atmosphere: ISA + temperature offsets, winds aloft, Dryden turbulence (MIL-F-8785C, public), wake/gusts near the ground.
- Landing gear: oleo spring-dampers, tyre friction and side-slip, nosewheel steering (low/high gain), brakes with anti-skid, tailhook; touchdown loads.
- Carrier ops later: catapult, arresting wires, a moving deck in the bay.
- **Automated flight-test cards** (`tests/`): headless Node runs that trim the jet and check climb rate, turn rate, stall AoA, roll rate, approach AoA, top speed, against the published numbers. Every aero change re-runs them. This is how we keep "realistic" honest.

---

## 4. 3D model: exterior

**Decided 2026-12-04: we generate it ourselves; nothing is bought.** No public-domain replica-quality legacy Hornet model exists, so the exterior is built **procedurally in code**: lofted cross-sections and planforms from public-domain 3-views and published dimensions (DVIDS photos for checking), each control surface a separate part with its real hinge line, exported to glb by a script and loaded like the trees. Blender isn't required (it's optional, only for previews or hand-touching a part later). PrusaSlicer is a 3D-printing slicer, not a modelling tool, though it can preview an STL export of the jet.

**Articulation driven directly by FDM state:** leading-edge flaps, trailing-edge flaps, ailerons, twin stabilators, twin rudders (including toe-in on takeoff), LEX spoilers, speed-brake mode, variable nozzles, nose and main gear (main gear twists as it retracts), nosewheel steering, launch bar, tailhook, wing fold, canopy, refuelling probe, boarding ladder, oleo compression, wheel spin.

Effects: afterburner cones and shock diamonds, LEX vortices and wing vapour at high AoA in humid air, heat haze, nav/formation/strobe lights, tyre smoke, landing light.

---

## 5. Cockpit

Target: **Block II** front cockpit (the most documented in public photos), with Block III's large display as a later option.

- **3D pit:** modelled from DVIDS cockpit photos; ejection seat, stick, throttles, panels. Clickable/draggable switches via raycast; mouse and keyboard bindings; later HOTAS mapping.
- **Displays as live render targets**, each with its own page renderer:
  - **HUD:** velocity vector, pitch ladder, AoA bracket on approach, airspeed/altitude boxes, heading tape, g, Mach, waterline, bank scale; collimated (stays fixed at infinity as your head moves).
  - **DDIs and MPCD** with the core pages: ADI, HSI with a **moving map made from our own terrain tiles**, engine, fuel, **FCS page** (shows real surface positions from the FDM), checklist, BIT, stores page.
  - **UFCD** keypad/touch, standby instruments (airspeed, altimeter, attitude), caution/warning lights, voice alerts ("Bitchin' Betty"-style, re-recorded).
- Navigation: TACAN/ILS/VOR from the **FAA NASR** data the pipeline already downloads; waypoints.
- Later depth: air-to-ground radar map rendered from our DEM, basic A/A radar against AI traffic. Tactical systems are where public information is thinnest; we stay at publicly documented behaviour only.

Systems behind it (phased): electrical, hydraulic (two systems, surfaces slow when one fails), fuel (tanks, transfer, external tanks, refuelling), APU, **cold-and-dark start sequence**, failures.

---

## 6. Everything else
- **Input:** keyboard + mouse; Gamepad API (works with many HID joysticks in Chrome); WebHID for full HOTAS later. Chrome is the better browser for controllers.
- **Views:** cockpit with head movement (TrackIR-like via webcam face tracking later), chase, tower, fly-by, external free cam.
- **Audio:** Web Audio, engine sound built in layers (intake whine, core, AB roar) driven by N2 and nozzle; public-domain DVIDS recordings as source material; Doppler for external views; wind noise with airspeed.
- **Replays and telemetry:** deterministic sim, so a replay is just the input stream. Plot α, g, airspeed against time after a flight (great for tuning).
- **VR:** WebXR exists, but no practical headset path on this Mac. Out of scope for now.

---

## 7. Phases

Each phase ends with something flyable or viewable and a check against references.

| # | Phase | Done when |
|---|---|---|
| **0** | **Vertical slice of the terrain renderer.** Vite + TS + WebGPU; load the *existing* Lexington Park build output (terrain.glb, NAIP, trees.csv, buildings.glb, roads.glb) unchanged; sky/atmosphere; free-fly camera. | Side-by-side with the UE `approach`/`lowpass`/`heli` renders and it holds up at 60 fps on this Mac. **Go/no-go gate for the whole plan.** |
| 1 | **World streaming.** `webtiles` step, CDLOD, KTX2, impostor trees, rings out to ~150 km around KNHK, water, clouds. | Fly a fast camera from KNHK across the bay with no hitches and no void at the horizon. |
| 2 | **Flight model core.** Data collection and digitising, 6-DOF, aero, engines, FCS, gear, test cards. Placeholder jet mesh. | Takeoff from KNHK, fly, land; test cards pass against published numbers. |
| 3 | **Exterior aircraft.** Model (per section 4 decision), rigging, PBR, effects, external views. | Every moving part animates from FDM state; close-up stills look right next to DVIDS photos. |
| 4 | **Cockpit.** 3D pit, HUD, DDIs/MPCD/UFCD core pages, switches, audio. | A full flight flown from the pit using only the HUD and displays. |
| 5 | **Systems depth.** Cold start, fuel/electric/hydraulic, failures, nav, night/NVG port, weather. | Cold-and-dark to shutdown checklist flight; night NVG approach to KNHK. |
| 6 | **Polish.** `simhost` app packaging, settings, replays, more AOIs, carrier ops, AI traffic. | A desktop app you'd show someone. |

Rough size: phases 0–2 are the foundation (expect weeks of steady sessions, not days). Phases 3–5 are where the "whole nine yards" lives and are open-ended; the cockpit and the 3D model are the biggest single time sinks, more than the terrain or the physics.

---

## 8. Decisions
1. **Jet:** legacy F/A-18C, NASA data used directly. *(decided 2026-12-04)*
2. **Exterior model:** generated in code from public 3-views; no purchase. *(decided 2026-12-04)*
3. **Hero area:** NAS Pax River / Lexington Park (recommended) or Guntersville? Phase 0 ran on Guntersville because its UE renders exist for side-by-side checks. *(open)*
4. **Bring over the Gemini prototype** (copy the folder here) to harvest anything it does well. *(open)*
5. **Pipeline location:** Phase 0 reads `~/Documents/UE/data/build` through `tools/prep_web.py`; moving `pipeline/` here can wait. *(open)*

## 9. Risks
- **Aero beyond the NASA envelope** (stores, damage, carrier wake) is our extrapolation. Mitigated by the test cards and by being explicit about it.
- **The 3D model and cockpit art** are the long poles; code can't fully replace modelling work.
- **8 GB RAM:** strict texture/mesh budgets from day one; Safari and Chrome both reclaim GPU memory aggressively, so the tile cache has to tolerate eviction.
- **WebGPU differences between Safari and Chrome:** develop in Chrome, test in Safari each phase.
- **Data hosts** (USGS TNM 502s, the lidar bot check) slow down big fetches; the existing retries and caches help.
- **Legal:** stay public-domain for data; don't use restricted manuals; no Boeing/Navy branding if anything is ever published.
