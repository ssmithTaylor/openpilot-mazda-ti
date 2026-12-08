# Comma 3X Display Ergonomics & UI Design Standard

Mandatory physical, optical, and human-factors constraints for every UI change targeting the owner's **Comma 3X** on StarPilot (`mazda-ti-port`).

## 1. Hardware & Viewing Parameters

| Parameter | Value | Notes |
|---|---|---|
| Device display | **6.0-inch 2:1 OLED** | Comma 3 / 3X (`Profile.LARGE`) |
| Native resolution | **2160 × 1080 px** | Diagonal = 2415 px |
| Active physical area | **136.3 mm × 68.15 mm** | 5.37 in × 2.68 in |
| Pixel density | **402.5 PPI** (`15.85 px/mm`) | `1 native px = 0.0631 mm` |
| Driver viewing distance | **~3 feet (36 in / 914 mm)** | Windshield mount to driver's eyes |
| Angular scale @ 3 ft | **1 arcmin = 0.266 mm = 4.22 px** | `914.4 × tan(1/60°)` |
| Driver visual acuity | **Sub-20/20** (design for **20/35–20/40**) | Plus road vibration, glare, and < 1.5 s driving glance budget |

## 2. Raylib / StarPilot Font Rendering Physics

- In openpilot/StarPilot's Raylib UI (`openpilot/system/ui/lib/application.py`), `rl.draw_text_ex` and `measure_text_cached` both apply `FONT_SCALE = 1.16` (or `1.242` when `BIG_UI=1`). Do **not** multiply by `FONT_SCALE` a second time when calling `rl.draw_text_ex`.
- For **Inter** rendered via Raylib (`stb_truetype` `ScaleForPixelHeight`), visible glyph ink is much smaller than the nominal `font_size`:
  - **Capital letter height (cap-height)** $\approx 0.70 \times \text{nominal\_px}$
  - **Lowercase x-height** $\approx 0.51 \times \text{nominal\_px}$
- Consequence: a `24 px` nominal label has a cap-height of only **1.06 mm (4.0 arcmin @ 3 ft)** — literally *below* the 5 arcmin 20/20 Snellen threshold! Even `30–34 px` (5.0–5.6 arcmin) is unreadable at a glance while driving for a sub-20/20 driver.

## 3. Mandatory Typography Tiers (Hard Floors)

| Tier | Nominal `font_size` | Visible Cap-Height | Visual Angle @ 3 ft | Where to Use |
|---|---:|---:|---:|---|
| **Hero / Driving Status** | **92 – 124 px** | 4.1 – 5.5 mm | 15.3 – 20.6 arcmin | Primary driving status (`A/B RUNNING: A`), huge `STOP`, speed-band target mph (`45`), live arm letter (`A`/`B`) |
| **Secondary Status / Primary Action** | **60 – 80 px** | 2.6 – 3.5 mm | 10.0 – 13.3 arcmin | Second status line (`2:05 left`), `START` button, page titles, big test ON/OFF state, Cruise/Button results |
| **Driving Controls / Progress Readout** | **46 – 56 px** | 2.0 – 2.5 mm | 7.6 – 9.3 arcmin | Nav buttons, `LOCK PAGE`, `ENGAGED` pill, A/B progress totals, speed-window labels & bar readouts, Run-All matrix cells |
| **Parked Detail Floor (HARD MINIMUM)** | **40 – 44 px** | 1.77 – 1.94 mm | 6.6 – 7.3 arcmin | Parked-only plan details, gate warnings, button subtitles, detail lines. **Never go below `40 px` anywhere.** |
| **Forbidden** | **< 40 px** | < 1.75 mm | < 6.5 arcmin | **Banned** on Comma 3X custom UIs (unreadable at 3 ft). |

## 4. Touch Target & Glance-Layout Rules

1. **No crowded multi-tab headers on driving screens.** A `2160 × 1080` screen is only `68 mm` tall: dedicate the canvas to large, sparse cards rather than tiny 96 px multi-button nav bars.
2. **Physical touch target minimums** (`10 mm = 159 px`):
   - Driving navigation & toggle buttons: **≥ 140–180 px tall** (9–11.5 mm).
   - Primary actions (`START`, `STOP`, `ON/OFF`): **≥ 210–270 px tall** (13–17 mm), with **≥ 24–40 px** clear gap around `STOP` / `ALL TESTS OFF` so bumpy roads never cause mis-taps.
   - Sidebar cards (`240 px` wide): **at most 2 bold lines** at **`≥ 40 px`** (never 3 cramped lines in the `24–31 px` range).
3. **Concise copy over small fonts.** If a sentence does not fit at `≥ 40 px` (parked) or `≥ 46 px` (driving), **shorten the wording or move secondary info to a dedicated subpage** — never shrink the font to squeeze prose in.
4. **High contrast & color discipline.** Pure bright text (`#F2F6FC` / `#FFFFFF`) on deep obsidian (`#0A0B10` / `#12131A`); pure black text on bright amber/orange fills; semantic tone bar + dot + words always agree.
5. **Automated floor enforcement.** Custom Mazda TI UI modules (`ui_panel.py`, `sidebar.py`) must keep explicit named typography constants (`>= 40 px`) and include a headless unit test asserting no rendered text size drops below the `40 px` floor.
