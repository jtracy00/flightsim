# F/A-18C cockpit references

Photos used to lay out the cockpit in `src/cockpit/geometry.ts`. Every file, its source page, licence and what
it was used for is in [`ledger.csv`](ledger.csv). Photos are resized to ≤ 2400 px; the source page has the original.

- `photos/`: public-domain (US Navy / USMC / NASA) and CC BY-SA photos from Wikimedia Commons.
- `user_supplied/`: the two layout posters from the user. They are commercial / unclear-licence artwork, so they
  are kept for **cross-checking layout only**. Nothing is traced or copied from them.

## Variant caveat

The two sharpest panel close-ups (`hd_front_1_fa18d`, `hd_front_2_fa18d`) are the **front** cockpit of a Swiss
F/A-18D. The D front cockpit has the same main-panel layout as the single-seat C. It was cross-checked against the
Swiss single-seat photos (`rama_*`, `jamcib_sion1997`), which show the same UFC, HUD panel, IFEI, MPCD and
standby group. Some items in the D photos are late Swiss-fleet upgrades (an `HMD` knob beside the R DDI, a `MAP GAIN`
knob in the NASA photo). They were left out. `nasa_e95-43155-7` is an older A/B panel (round engine instruments in
place of the IFEI), so it was used only for the panel outline, the lamp grids and the knee panels.

## Coverage by area

| Area | Usable refs | Best angle | Confidence | Notes |
|---|---|---|---|---|
| UFC | 4 | near straight-on (hd_front_2) | high | all legends readable |
| HUD control panel (under UFC) | 3 | hd_front_2 | high | all legends readable |
| DDIs / MPCD bezels, knobs | 6 | hd_front_1/2 | high | knob positions readable |
| Outboard lamp grids (above master arm / SPIN) | 2 | nasa_e95-43155-7 | low | lamp legends **[UNREADABLE]**; only FIRE / MASTER CAUTION / LOCK / SHOOT labelled because the sim drives them |
| Master arm column (left) | 3 | rama_6186 | medium | FIRE EXTGH, A/A, A/G, MASTER ARM, EMERG JETT readable; READY/DISCH lamp text small |
| IR COOL / SPIN column (right) | 3 | hd_front_1 | high | |
| Lower panel: JETT STATION SELECT, IFEI, VIDEO RECORD | 3 | rama_6182, hd_front_2 | medium | IFEI button legends readable; station lamp order from the NASA photo |
| Lower panel: SAI, RWR scope, ASI/ALT/VSI | 4 | hd_front_1 | high | |
| ECM / dispenser panel under MPCD | 3 | hd_front_1, rama_6182 | medium | small legends partly unreadable; simplified |
| Left knee panel (gear, flaps, select jett, brakes) | 3 | rama_6182 | medium | legends readable, exact spacing estimated |
| Right knee panel (hook, wing fold, gauges) | 3 | rama_6186 (full res), jamcib_sion1997 | medium | HYD PRESS gauge readable; gauge faces generic |
| Glareshield / combiner | 4 | usmc_flying_leatherneck | medium–high | combiner outline matched to the pilot-eye photo; side-frame lattice from oblique views only |
| Left console | 3 (oblique, full-res crops) | rama_6186, rama_6183, rama_6177 | low–medium | order confirmed: GND PWR + FIRE TEST, throttle beside seat front, APU/ENG CRANK/fuel/PROBE, COMM aft with O2 hose. EXT LT and FCS positions not visible: placed between APU/fuel and COMM (guess) |
| Right console | 3 (oblique, full-res crops) | rama_6180, rama_6183, rama_6186 | medium | ELEC (BATT gauge) → ECS (MODE, PITOT) → INTR LT (CONSOLES, LT TEST) → SNSR (FLIR, RADAR) confirmed; aft panels (KY-58, CANOPY) unconfirmed |
| Throttles | 2 (oblique) | rama_6183, rama_6186 | low–medium | position beside seat front confirmed; grips are rounded heads with finger switches, not sculpted |
| Stick grip | 4 | hd_front_1 | medium | simplified |
| SJU-5/6 seat | 3 | rama_6187 (D rear seat) | medium | |

## Photos that would help most

1. Straight-down shot of the **left console** aft of the throttle (EXT LT / FCS positions) and of the throttle grips.
2. Straight-down shot of the **aft right console** (behind SNSR).
3. Close-up of the **outboard lamp grids** under the glareshield corners (legends).
4. Straight-on shots of each **knee panel** (left: gear/flap/select jett; right: hook/wing fold).
5. Side view of the **throttle grips** and the **stick grip**.

Museum F/A-18Cs with open cockpits (e.g. on a visit) are the easiest source. Your own photos are commercial-safe.

## Attribution (CC BY-SA)

- `hd_front_1_fa18d`, `hd_front_2_fa18d`: "F-18D Front Cokpit.JPG", "F-18D vorderes Cockpit.jpg" by Hornet Driver, CC BY-SA 3.0, Wikimedia Commons.
- `rama_6177` … `rama_6188`: "F-18 IMG 61xx.jpg" by Rama, CC BY-SA 2.0 fr, Wikimedia Commons.
- `swiss_lossiemouth_baxter`: by Walter Baxter, CC BY-SA 2.0, geograph.org.uk via Wikimedia Commons.
- `museu_tam_simulator`: by Marco Aurélio Esparza, CC BY-SA 3.0, Panoramio via Wikimedia Commons.

All other photos are US Government works (US Navy, USMC, NASA) in the public domain. `jamcib_sion1997` is
released into the public domain by its author (Jamcib).

## Display pages (2026-12-13)
- **HUD**: well covered. `docs/nps1989_roust_fig2_hud.png` and `docs/nps1989_roust_fig12_13_ladder.png` come from a 1989
  Naval Postgraduate School thesis marked *Approved for public release; distribution is unlimited*. Together with
  `photos/usn_hud_on_cat.jpg` they fix the HUD layout.
- **DDI / MPCD pages**: almost no cleared source. The only lit DDI in a public-domain photo is
  `photos/usn_040406_lit_ddi.jpg`, about 140 px wide, so its legends are [UNREADABLE]. The detailed page formats
  live in NATOPS and in sim manuals, which are excluded, so our DDI/MPCD pages stay simplified placeholders.
  Most wanted: your own close-up photo of a powered-up DDI and MPCD (museum open cockpit days, airshows).
