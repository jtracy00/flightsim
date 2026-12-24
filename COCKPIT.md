# Cockpit (F/A-18C, legacy Hornet) — working notes and handoff

Started 2026-12-05. **If a session ends mid-work, the "Status" section at the bottom is the truth.**

**2026-12-23: the jet and cockpit are now made in the f18 repo (`~/Documents/f18`)** and copied here. Read its
`tools/blender/cockpit/README.md` (how the layout was measured from photos) and `PHOTOS.md` (which references are Super Hornets) first.
- Same files in both repos, edit in f18 and copy: `src/aircraft/{geometry,details,markings,panels}.ts`, all of `src/cockpit/` except
  `cockpit.ts`, and `public/aircraft/f18.jet`. Only here: `cockpit.ts`, `cockpit.wgsl` (materials 41-49 mirror `FLAT` in f18's cockpit.py),
  `sim/f18.ts` (newer than f18's).
- Don't run this repo's `tools/blender/skin/build.sh`: its master is the older jet and it would overwrite the new `f18.jet`.
- Eye (`EYE`): s 4.84, z 1.355, from the HUD photo usn_hud_on_cat, the headrest and the sill. HUD layout and text sizes are measured on
  that photo; the glass is the size the photos give, so data must stay within about 6 degrees either side.
- Positions fixed by hand when parts move: the AIM-9 nose station in `aircraft.wgsl` (material 8) and `LAMPS` in `aircraft.ts`.
- Mesh 292k vertices / 423k triangles, 270 controls. Older notes below describe the earlier cockpit where they differ.

## How to see it
`npm run dev` (or the `flightsim` launch config), open `/?world=knhk&fly=runway`, press **C** until the
camera is in the cockpit. Drag to look around, **click** controls (buttons, keypad, gear handle, switches).
Hover shows the control name. `sim.flight.pit` in the console is the Cockpit object (`.state`, `.controls`, `.pick(cam,x,y)`);
`sim.flight.setLook(yaw, pitch)` aims the head (radians; -0.62 frames the whole panel). `?pit=0` disables it.

## Files
| File | What |
|---|---|
| `src/cockpit/mesh.ts` | Procedural mesh builder (boxes, bevelled boxes, cylinders, lofts) → jet vertex format (STRIDE 14) so `bakeAO` is reused. |
| `src/cockpit/geometry.ts` | All layout numbers + builds the pit (panels are Frames; items placed in panel metres also draw their legends, so art can't drift from switches): tub, consoles, main instrument panel, glareshield, HUD, seat, stick, throttles, pedals, standby instruments, every button/switch. |
| `src/cockpit/art.ts` | Canvas2D panel-face atlas: legends, Dzus fasteners, screws, bezel numbers, knob skirts (drawn once at load). |
| `src/cockpit/displays.ts` | Live pages: L/R DDI (green monochrome), MPCD (colour), UFC scratchpad/option windows, IFEI, standby instruments, collimated HUD. Drawn with Canvas2D into one display texture each frame. |
| `src/cockpit/state.ts` | Cockpit state and what every control does (`press()`), DDI page/PB-label logic, UFC logic, cautions. |
| `src/cockpit/displays_layout.ts` | Pixel regions of each display in the display canvas, HUD angular span. |
| `src/cockpit/cockpit.ts` | The renderer Drawable (pipelines, per-frame upload, own-shadow pass hook). |
| `src/shaders/cockpit.wgsl` | Shading (appended to aircraft.wgsl so it shares own-shadow, sky/ground env, BRDF helpers). |

## References
Now saved in the repo: `reference/cockpit_images/` (ledger.csv with licence per photo, README.md with per-area
coverage and the photos that would help most). Older notes below.

### Earlier reference notes
Wikimedia Commons, category "Cockpit of F/A-18 Hornet":
- `F18 Cockpit.JPG` (public domain): 3/4 view of the whole front pit, seat cushion, right console, stick.
- `F-18D Front Cokpit.JPG` (CC BY-SA 3.0): straight-on main instrument panel: UFC, DDIs, MPCD, standby
  instruments, IFEI ("FUEL", "TIME"), HUD video record panel, stick grip. **Primary layout reference.**
- `284326main ED08-0252-06` (NASA, public domain): daylight panel colours (camera exposed for the sky).
- `F-18 IMG 6184.jpg` (CC BY-SA 2.0 fr): near pilot-eye view: canopy bow, HUD combiner posts above UFC.
- `F-18 IMG 6187.jpg`: SJU-5/6 seat, olive mesh back, harness, headbox, light-grey sills.

Measured (NASA photo, sRGB, sky-exposed so absolute levels are low; ratios matter):
- lower instrument panel (light grey) 95,98,104; display/UFC faces 35–45 (≈ 0.4× the panel);
  UFC housing / glareshield ~12–20 (near black); DDI bezel 44,50,67 (slightly blue-black).
- Panel paint is Dark Gull Gray-ish on the lower panel/consoles; display bezels, UFC, glareshield black.

Layout facts used (from the straight-on photo; checked against the 3/4 view):
- Upper row: L DDI | UFC | R DDI, each DDI with 20 pushbuttons (5 per side) and BRT/CONT knobs at the top
  corners, DDIs toed in toward the pilot. UFC: green scratchpad on top, 3×4 keypad (1–9, CLR 0 ENT) left,
  five option windows with option-select buttons right, function row A/P IFF TCN ILS D/L BCN ON/OFF below,
  COMM 1 / COMM 2 channel knobs under that.
- Lower row: IFEI (left, "FUEL"/"TIME"), MPCD (centre-left, 20 buttons), standby attitude + speaker grille
  (top right of MPCD), three small standby dials (airspeed, altimeter, VSI) below them.
- Black curved glareshield hood with HUD on top; two HUD combiner frame posts visible from the seat.
- Yellow/black striped ejection handle between the knees, olive seat cushion and harness.

## Honest-gap list (keep updated)
See Status.

## Status (2026-12-05, end of second session)
Works (verified in the browser at `/?world=knhk&fly=runway`, cockpit camera):
- Full front pit renders: tub, consoles with ~12 titled panels (toggles, knobs, legends, Dzus), upper housing,
  L/R DDI, UFC, MPCD, IFEI, standby attitude/ASI/alt/VSI dials, master arm + fire/caution lamps, gear handle
  + gear/flap lights, hook handle, glareshield with a brow over each DDI, HUD body + combiner, throttles, stick,
  pedals, SJU-5/6 seat, pilot legs/boots (suit + boot materials), filler bulkheads behind the side panels.
- Live pages: DDI ENG / FCS (real surface positions) / FUEL / ADI / HSI / SMS / BIT / CHKLST / MENU (TAC/SUPT);
  MPCD HSI with TACAN bearing/range, course deviation, **ILS** (UFC ILS → OSB1, or HSI PB) driving the CDI,
  and a **heading-up shaded-relief moving map** (MAP / SCL PBs; built from `displays.heightAt`, ±60 km);
  UFC scratchpad, option windows, comm channels; IFEI engine/fuel/clock.
- Collimated HUD: VV, ladder, airspeed/alt boxes, α/M/G, heading tape, bank, E-bracket, **TACAN steering caret
  + range**, **ILS needles** (loc full scale 2.5°, GS 0.7°).
- Input, verified with real mouse clicks in the pane: LDDI PB18 → MENU page, MASTER ARM toggles, FLAP switch
  steps, UFC keypad; hover tooltip shows name + switch position. Pointer lock is off in flight
  (`cam.lockPointer = false`), so the cursor stays visible for clicking. Note: PB hit boxes are ~15 px wide in the
  full-panel view — usable, could be padded.
- Exterior fixes for the pit: fuselage "lid" over the opening is cut out; bow moved to **s 4.30** (TP-3478 Fig. 2);
  windscreen side bars removed (none in the pilot-eye photo); three rear-view mirrors on the bow (MAT.mirror 17).
- Canopy from inside: glass is skipped in the main pass (it would write depth over the sky) and drawn as an
  additive inner layer (`fsGlassIn`: Fresnel reflection of pit/sky + sun haze/scratches) in the emissive pass.
- Night lighting tuned to real ratios (all luminances in nits, NIT = 9.6e-6 scene units / cd/m²):
  DDI/MPCD NIGHT 20 × knob, HUD NIGHT 30 × SYM, UFC 1200 × BRT², IFEI 900 day / 8+20·INST when instrument
  lights are on, legends 12 × INST/CONSOLE, standby dials 0.6 × legend level, flood a dim wash (3 × FLOOD × albedo).
  Checked with sun at −12° and exposure 2000 (a night-adapted eye; day is 6).
- Perf: the cockpit costs no measurable GPU time (scene pass equal with it drawn or skipped; chase view is the
  same order). Absolute numbers from the pane were taken while it was hidden (background page) — re-measure with
  the pane visible. ~67k verts / 97k tris / 170 controls; build ~33 ms, AO bake ~123 ms at load.

Tools: `sim.pitSheet(tag)` renders six views (eye, panel, ufc_ddi, lower, left, right) to `renders/pit_<tag>.png`
(latest `pit_v3.png`); `sim.flight.setCamera("cockpit")`, `sim.flight.setLook(yaw, pitch)`,
`sim.settings.sunDir / exposure` for night checks; `sim.renderer.gpuTimes`.

Honest gaps (what still does not look or work like the real jet):
1. No auto-exposure: night needs `exposure` set by hand (≈2000). The renderer should adapt.
2. Throttle grips are bevelled boxes with switch stubs — not the real sculpted grips. Stick grip is simplified too.
3. Mirrors read as flat grey/white (reflect sky); scale looks large from the eye — check against a bow photo.
4. Console panels are flat-art legends; switch guards, wire bundles, the canopy sill details and the left/right
   wall clutter (oxygen hose, map case) are missing. No pilot torso/arms/helmet (only legs).
5. Flood lights are a uniform wash, not placed lamps with falloff; NVG mode (LT.MODE) has no effect yet.
6. DDI pages beyond those listed (RDR, FLIR, A/A WPN etc.) are not drawn; SMS shows a static loadout.
7. Moving map is shaded relief from the height function, not imagery tiles (PLAN.md wants tiles).
Nothing is committed (the repo has no commits yet).

## Status (2026-12-13, representative-panel pass)
Main instrument panel re-laid out from the photos in `reference/cockpit_images/` (render: `renders/pit_refit2.png`):
- UFC: real column layout (I/P, ADF 1/OFF/2, COMM 1 VOL | BRT, EMCON, COMM 2 VOL), channel knobs flanking the
  function row; HUD control panel moved from the HUD body to **under the UFC** (REJ, BRT, DAY/NIGHT, BLK LVL,
  W/B-VID-OFF, BAL / AOA, ALT BARO-RDR, ATT INS-AUTO-STBY). HUD body aft face now has GO/NOGO + BIT.
- DDIs: NIGHT/OFF/DAY knob on top bezel, BRT bottom-left, CONT bottom-right. MPCD: HDG / CRS knobs outside its top
  corners (CRS drives the HSI course).
- Outboard columns: lamp grids under the hood corners (LEFT FIRE, MASTER CAUTION, LOCK, SHOOT / RIGHT FIRE, APU
  FIRE; other lamps unlabelled because unreadable), master arm panel (FIRE EXTGH, READY/DISCH, A/A, A/G, MASTER
  ARM), round EMERG JETT button, canopy jettison handle; right: IR COOL, guarded SPIN RCVY.
- Lower panel: JETT STATION SELECT, IFEI with its button column, VIDEO RECORD, MPCD, SAI + RWR azimuth scope over
  ASI/ALT/VSI; ECM JETT / dispenser / ECM XMIT / cabin altimeter on the pedestal.
- Knee panels: left now gear lamps + handle, LAUNCH BAR, FLAP, SELECT JETT + JETT, LDG/TAXI, ANTI SKID, HOOK BYPASS,
  EMERG/PARK BRK handle; right: HOOK handle (grey), WING FOLD, brake and clock gauges, PROBE.
- Console panels are black (they were grey). Their order/content is still the old guess (low confidence).
New item kinds in geometry.ts: `gauge` (unlit face drawn into the panel art: dial / clock / RWR scope) and
`guard: true` (yellow/black guard plate). HUD.MODE is now a 2-position DAY/NIGHT toggle (`hud.mode` 1 = night).

Next (by visible mismatch): left/right console panel order and throttle grips (need top-down photos), combiner
frame shape (tall hexagonal frames in usmc_flying_leatherneck / hd_front_2), knee-panel angle (they face the pilot
more in rama_6182), lamp-grid legends.

### Consoles pass (2026-12-13, later)
From full-resolution crops of rama_6177/6180/6183/6186 (render: `renders/pit_con2.png`, inspection `pit_con3.png`):
- Left console re-ordered fwd→aft: GND PWR (four A ON/AUTO/B ON + EXT PWR) with FIRE TEST knob; throttle quadrant
  moved forward to s 4.74–5.06 so the grips sit beside the seat front; APU (with READY lamp) / ENG CRANK / EXT TANKS /
  PROBE / DUMP / INTR WING; EXT LT; FCS; COMM aft with the oxygen hose. PROBE moved off the right knee panel
  (PROBE2 id dropped). Red DISP button on the forward left sill.
- Right console: ELEC gets the BATT volts gauge; ECS gets MODE (AUTO/MAN/OFF-RAM) and PITOT anti-ice; FLIR is ON/STBY/OFF.
  Right knee panel gets the HYD PRESS gauge.
- Throttle grips: rounded heads with domed caps (left taller), finger switches on the inboard face.
- Walls above the consoles are now black (only the sill cap stays light grey).
Still guessed: EXT LT / FCS positions on the left console, aft right console panels, exact grip sculpting.

### HUD combiner pass (2026-12-13, later)
Matched to usmc_flying_leatherneck (pilot eye) and hd_front_2 (side): the combiner glass is a tall pane with
chamfered top corners standing ~6 cm above the posts (outline in `COMBINER` in geometry.ts, thin dark edge line
along its top); the side frames are fore/aft plates (aft post, fore rail, foot, top link, brace) that read as
thin posts with pointed clips from the seat; the old top bar is gone. HUD body top: finned block, L DDI/HUD/R DDI
selector, MAN/AUTO/OFF, GO/NO-GO, BIT. Compare: `renders/hud_compare.jpg`.

### Knee panel angles (2026-12-13, later)
From nasa_e95-43155-7 (camera above the seat) and rama_6182: both knee panels face mostly aft, turned in toward
the pilot (left 30 deg, right 38 deg, was 50) and tilted back 8 deg (was 14). Angles live in `KNEE` in
geometry.ts; the grey leg-well wall now follows the panel plane out to the side wall, so it no longer hides the
panels. Compare: `renders/knee_compare.jpg` (NASA photo is an early-build jet; used for angles only).

### Colour and legend pass (2026-12-13, later)
Colours sampled from hd_front_2 / rama_6180 (sRGB under hangar light) and matched:
- DDI / MPCD pushbuttons: light grey caps (~150-170) with a dark embossed bar (vertical on the top and bottom
  rows, horizontal on the sides); were dark rubber.
- Rotary knobs: light grey knurled bodies with a dark index bar and white line on the cap, black skirt; were black.
  HDG / CRS set knobs red.
- UFC scratchpad / option / comm windows: dark green glass when unlit (new CMAT.ufcglass); option-select buttons
  round black caps in a light ring.
- IFEI keys: light grey caps with dark legends. IFEI now visible (a black backing plate had been covering the
  whole display); FUEL / TIME printed on black window frames across the glass.
- Main panel surround: light blue-grey (128,132,137), was dark gull grey; standby instruments and the RWR
  indicator sit in black square cases.
- VIDEO RECORD toggles: red rings.
- All panel legends 20% larger (photo cap heights ~3.5-4.5 mm).
Compare: `renders/colour_compare.jpg`. Display page contents (DDI / MPCD / HUD formats) are still generic.

### Display bezels (2026-12-13, later)
From hd_front_2 / rama_6180: DDI bezels are square with the top corners cut at 45 deg up to a raised top edge
carrying the NIGHT / OFF / DAY knob over the middle top button (legends NIGHT, OFF left, DAY right); glass is
a rounded square (r ~11 mm); button pitch 22.5 mm (was 24.5). MPCD: top corners cut at 45 deg with the mode
rockers on the cuts (OFF / NGT left, DAY / AUT right), vertical BRT rocker bottom-left, glass chamfered to follow;
it sits on a black surround that also carries HDG / CRS. Rockers are static caps (clicks cycle the mode).
Compare: `renders/bezel_compare.jpg`.

### Display pages (2026-12-13, later)
HUD matched to the NPS 1989 thesis figures (public release) and usn_hud_on_cat: three-digit heading tape just
above the airspeed / altitude boxes (~3.4 deg over the waterline; it was 7.5 and clipped by the glass top), open
caret heading pointer, horizon line with turned-down ends. DDI / MPCD page formats: no legible cleared source
exists (see reference/cockpit_images/README.md), so they remain simplified placeholders; nothing was taken from
NATOPS or sim material. Compare: `renders/hud_format_compare.jpg`.

### Stick grip and panel gaps (2026-12-13, later)
- See-through gaps: the slot between the upper display housing and the lower panel, and the gaps beside the lower
  panel, looked straight through the (back-face culled) exterior skin. A black closure box now fills the space
  forward of the panels above the leg well (s 4.02-4.25, z 0.62-1.00).
- Stick grip rebuilt from nasa_e95-43155-7 / rama_6182: small two-lobed head plate facing the pilot with a slender
  guard hoop standing over its top edge, black shaft, red weapon-release button left, castle hat centre, trim wheel in a light ring right, small
  button between; thick handle under the head, trigger in a guard on the forward face, ridged paddle low left.
Compare: `renders/stick_gap_compare.jpg`.
- Gap sweep (27 directions around the pilot, plus rear and straight-down views): the outside now shows only
  through the canopy.
- Grip v3: handle and head are one lofted surface (superelliptic sections that flare and tip back into a domed,
  two-lobed head) instead of a tube plus a flat plate. New `grip` material (id 40): satin black paint with a
  fine stipple (noise normal perturbation), polished brownish-grey wear patches and faint scratches. The castle
  hat has its four nibs, and the trim wheel is knurled. Compare: `renders/stick_compare.jpg`.
- Grip v4 (traced): the head outline is traced from nasa_e95-43155-7 (top-down, face-on) on a grid, scaled so
  the head is about 0.09 m wide. The handle position is from hd_front_2, the forward curve from hd_front_1.
  - The head overhangs LEFT of the handle; its right edge runs straight down into the handle's right side.
  - The raised lip on the left and top edge is part of the head (the v3 hoop stood off it, which was wrong).
  - A thick black stick housing with a collar replaces the thin shaft.
  - `pitSheet` views take an optional `head` offset (aft, right, up; flight.ts and world_main.ts, which are not
    in git) so the stick can be rendered from the photo camera positions.
  Compare: `renders/grip_compare.jpg` (photo / render pairs).
- Grip v5 (rebuilt from scratch): every part placed and sized from the photos.
  - Parts: housing and ribbed collar with a data plate; handle (45 x 54 mm) rising straight, then curving
    forward; head on the right of the neck.
  - The head faces the pilot: tipped back 48 deg, turned 20 deg right and rolled 12 deg (left lobe lower), as
    hd_front_1/2 show it nearly face-on. It is taller than the top-down trace, which was foreshortened.
  - On the head: a solid raised lip; red weapon release on a boss; a 4-way castle switch; the trim hat in an
    engraved ring; two small buttons.
  - Trigger in a guard on the forward face.
  - Thumb pod on the upper left of the handle with the ridged fore-aft switch, and the curved paddle lever
    under it.
  Compare: `renders/grip_compare.jpg`.
