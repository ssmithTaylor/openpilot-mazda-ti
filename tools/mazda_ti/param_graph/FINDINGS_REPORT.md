# Mazda CX-5 Gen1 TI — Parameter Relationship Graph, Sim-to-Real Parity & Wet-Road Hydroplaning Findings

**Date:** 2026-12-06  
**Scope:** StarPilot `mazda-ti-port` (`F:/repos/starpilot`) + `tools/mazda_ti/param_graph` (`F:/repos/openpilot-mazda-ti`)  
**Evidence discipline:** Closed-loop `VirtualCX5World` findings, fixed-motion replay checks, and real on-road `rlog.zst` observations are kept strictly separate below. Strictly privacy-safe (no GPS coordinates, LAN IPs, dongle IDs, VINs, or credentials).

---

## 1. Executive Summary

We built and self-audited a full-capability **Parameter Relationship Graph, Multi-Regime Sensitivity Sweeper, and Sim-to-Real Differential Validator** for the Mazda CX-5 Gen1 Torque Interceptor (TI) StarPilot stack:

- **Graph architecture:** **71 nodes** and **83 typed edges** anchored directly to StarPilot production source via Python AST inspection (`audit_code_sync`):
  - **6 Coupling Hubs:** `hub_angle_floor_la` (straight deadzone), `hub_turnin_phase` (turn-in & unwind phase), `hub_torque_budget` (TI torque sum & rate limiters), `hub_speed_authority` (curve slowing & `<45/52 kph` LKAS_BLOCK cliff), `hub_rack_stiction_physics` (Stribeck EPS rack physics), and **Hub #6 `hub_tire_traction_slip`** (tire friction $\mu$, standing-water hydroplaning, asymmetric puddle drag, and 3-stage `TractionGuard`).
  - **3 Closed-Loop Autotuner Feedback Loops:** `auto_online_friction`, `auto_online_floor`, `auto_online_alpha` (swept both **Active** and **Frozen** to quantify autotuner pushback).
  - **33 Standardized 100 Hz Outcome Metrics** computed identically on both `VirtualCX5World` tick streams and real `rlog.zst` streams (verified `<1e-5` exact numerical equivalence, including 0–2 tick async `controlsd -> card` IPC alignment and raw CAN `WHEEL_SPEEDS` fallback for pre-`c4461b50` logs).
- **Self-Audit & Verification Status:**
  - `run_all_graph_audits()`: **`AUDIT PASSED: True, ISSUES: 0`** (AST code-sync, Kahn's DAG acyclicity on non-feedback edges, sign hygiene, sweep mathematical invariants, evidence boundaries, privacy gate).
  - `test_param_graph.py`: **9/9 passed** (including planted-bug canaries and real `VirtualCX5World` `TiSteerMax` + `wet_hydroplane` canaries).
  - StarPilot suites: `test_traction_guard.py` + `test_mazda_ti_latcontrol.py` (**24/24 passed**), `test_preflight_world.py` (**15/15 passed, 8 subtests passed**), and full preflight prior to the simulator-only wet-physics additions (**270 passed, 138 subtests passed**).
- **Interactive Artifacts (local temp):** `C:/Temp/param_graph/workbench.html` and `C:/Temp/param_graph/bundle.json`.

---

## 2. Real Bugs Found & Fixed Along the Way

Building the graph and its self-audits immediately caught real bugs in both the simulator and our own initial spec:

1. **`TiSteerMax` dead-knob bug in `VirtualCX5World` (`world_runner.py`):** `VirtualCX5World` previously left `latcontrol.plant_ti_steer_max` and `car.plant.ti_steer_max` hardcoded at `600` even when `TiSteerMax` was overridden. Fixed via `_sync_ti_limits()` and permanently guarded by `test_08_real_sim_tisteermax_is_not_dead_knob`.
2. **Async `controlsd -> card` IPC lag inflating `rate_limited_pct`:** Naive same-timestamp comparison read `80.1%` real rate-limiting on `rlogs-fof223`; aligning `0..2` ticks (`<=30 ms`) dropped it to **`2.70%`**, matching exact `apply_ti_steer_torque_limits` replay (`2.52%`) and guarded by a 1-frame IPC canary in `test_03`.
3. **Stiction & curvature-noise calibration bias (`world_physics.py`):** Debiased + transport-delay-shifted `fit_plant_from_rlog()` now recovers consistent physical parameters across independent drives (`rack_stiction_counts = 62.2` dry vs. `62.0` wet; `rack_tau_s = 0.70 s` and `steer_delay_s = 0.12 s` on both; `curv_noise_std = 5.05e-5` dry vs. `6.67e-5` wet rain/spray).
4. **Graph-spec defects caught by AST self-audit & canaries:** `audit_code_sync` caught 3 stale defaults/scopes (`rack_stiction_counts`, `PLANT_KI`, `FF_SMOOTH_SECONDS`) before any sweep was trusted, and a DFS bug in sign composition was replaced with explicit physically unambiguous `EXPECTED_KNOB_METRIC_SIGNS`.

---

## 3. Dry-Road Coupling & Sim-to-Real Baseline Parity

### Baseline Digital-Twin Parity (Real On-Road vs. `VirtualCX5World`)
- **Contiguous dry rural route (`dry_fof223_seg11_13`):** **`70.0%` good-or-moderate parity** (`16 good / 5 moderate / 9 divergent` across 30 scored metrics; improved from `30.4%` prior to our plant-fitting, 50 ms `lkas_effective` lag, static-stiction angle freeze, and Mazda CAN SAS quantization fixes).
- **Remaining genuine sim-to-real gaps:**
  - `straight_chatter_rev_s` and `curve_min_clearance_m`: neural `modelV2` (`fof223`) exhibits micro-jumps and subtle lane wander compared to `RealisticVisionSensor`'s smooth linear MPC.
  - `breaker_active_pct`: lower sim straight chatter allows `online_angle_floor_deg` to tighten further in sim than on-car.
  - `wet_0026_seg38_40` baseline twin (`36.4%`): `validate_baseline_twin` fits dry road geometry without inferring unseen puddle locations along the road, honestly flagging the gap where real standing water occurred.

### Key Dry-Road 2D Interaction Surfaces (`commute_twisty_55`)
| Pair | Metric | `S1_a` | `S1_b` | `S_int` (Pure 2D Coupling) | Span | Takeaway |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `TiSteerDeltaUp × CURVE_ENTRY_LEAD_S` | `straight_steer_rate_rms` | 0.42 | 0.28 | **0.30** | 0.079 deg/s | Tighter `TiSteerDeltaUp` clips `CURVE_ENTRY_LEAD_S` impulses (`rate_limited_pct` span `4.77%`). |
| `TiSteerMax × FRICTION_TORQUE` | `breaker_active_pct` | 0.43 | 0.28 | **0.29** | 1.56% | Because friction relay scales with `u_max = TiSteerMax`, both jointly govern whether the stiction breaker needs to fire. |
| `SteerKP × FRICTION_TORQUE` | `breaker_active_pct` | 0.58 | 0.27 | **0.15** | 0.67% | Higher `SteerKP` and higher `FRICTION_TORQUE` substitute for the stiction breaker on breakaways, while `SteerKP` dominates `curve_min_clearance_m` (`S1_a = 0.81`). |
| `PLANT_ANGLE_FLOOR_DEG × rack_stiction_counts` | `breaker_active_pct` | 0.01 | 0.97 | 0.02 | 7.17% | With online autotuners active, `auto_online_floor` adapts away the initial `PLANT_ANGLE_FLOOR_DEG` prior; physical `rack_stiction_counts` dominates. |

### Next Unconfounded Real-World Validation (Ready on Car)
Cross-commit historical rlog pairs are honestly gated as `confounded_unqualified` (`git_commit_changed`). To obtain the first clean, unconfounded $\Delta_{\text{sim}}$ vs. $\Delta_{\text{real}}$ score, the Mazda TI Test Panel on `origin/mazda-ti-port` (`49a664f33b`) is now configured with an active **`SteerKP` A/B alternation experiment (`0.50` stored vs. `0.65`, 4-min balanced blocks, `35–64 mph`)**, paired with `python3 -m tools.mazda_ti.param_graph.cli validate-ab`.

---

## 4. Wet-Road & Hydroplaning Analysis (Real Drive `00000026--8e367d3c56`)

### Empirical Breakdown of All 62 Wet Segments
Decoding raw CAN `WHEEL_SPEEDS` (`0x215`) and `TRACTION` (`0x415`) across all `270,384` active frames of `00000026--8e367d3c56` (recorded on `f613cdaa1044` prior to `TractionGuard` deployment) identified **38 distinct wet puddle/slip events across 15 segments** split into two physically distinct phenomena:

1. **Full Dynamic Hydroplaning Float — Segment 39 (`t = 2391.94–2392.35 s`, `0.77 s` total envelope at `44.1–44.6 mph`):**
   - Entering a gentle left bend (`desLA ≈ -0.65 m/s²`, `ang = +6.0°`, `tq = +0.67` LEFT), the front-right drive wheel (`FR`) spun up to **`21.63 m/s` (`+2.29 m/s` / `+5.1 mph` above `FL/RL/RR ≈ 19.35 m/s`)**.
   - As `FR` floated on standing water, front self-aligning torque collapsed; the pre-loaded `+0.67` (`~400` TI counts) steering torque whipped the rack LEFT at **`+31.8 → +48.2 → +79.0 → +94.2 → +98.2 deg/s`**, cranking steering angle from `+6.4° → +19.4°` in `0.20 s`.
   - Simultaneously, true chassis `imuLA` stayed `+0.19 to +0.37 m/s²` RIGHT (`yaw_err = 1.57 m/s²`, `lat_err = 0.71–0.85 m`) until `FR` suddenly re-gripped at `2392.32 s`, snapping `imuLA` from `+0.19 → -0.81 m/s²` in `0.16 s`.
   - **Replay through current StarPilot `TractionGuard`:** Stage-1 `early_slip` fires at `2391.94 s` (**160 ms before rack whip exceeds `15 deg/s`**), Stage-2 activates coast-only `-8 mph` slowdown and holds for `12.30 s` (`1,230` ticks across segs 39–40), with **zero false Stage-3 disengages** across the entire 62-minute drive.
2. **Smaller Asymmetric Puddle-Drag Pulls — 32 Sub-Threshold Hits (22 wheel-drag `dv < -0.25 m/s` + 10 mild wheelspin `dv > +0.25 m/s` across segs 21, 34, 35, 37, 39, 44, 45, 46, 47, 48, 58):**
   - Representative hits: **seg 47** (`RL -0.78 m/s`, `minA = -0.86 m/s²`, `yaw_err = 0.54–0.60 m/s²`, `sr = 34.2 deg/s`, `lat_err = 0.40 m`), **seg 46** (`RL -0.46 m/s`, `yaw_err = 0.74 m/s²`, `sr = 45.5 deg/s`, `minA = -0.82 m/s²`), **seg 44** (`RL -0.74 m/s`, `minA = -1.16 m/s²`), **seg 21** (`yaw_err = 1.18 m/s²`, `sr = 50.0 deg/s`, `0.19 s`), **seg 39 secondary** (`RR -0.88 m/s`, `minA = -1.71 m/s²`, `0.08 s`).
   - **Why `TractionGuard` bypassed 35/38 of these:** They sit just below `EARLY_ONE_THRESH = 0.85 m/s` / `EARLY_LR_THRESH = 0.55 m/s` and last `0.03–0.19 s` (shorter than Stage-2's `0.20 s` / `0.25 s` pothole-rejection hold). Consequently, these brief asymmetric puddle yanks are governed directly by the base lateral controller and vehicle speed rather than `TractionGuard`.

---

## 5. Wet-Road Parameter Coupling Findings (`wet_hydroplane_48` Closed-Loop Sim)

Calibrating `VirtualCX5World` (`world_physics.py` + `world_runner.py`) with $v^2$-scaled puddle hydroplaning, 40 ms EPS fast-path + column inertia during front-tire lightening, asymmetric puddle-drag yaw impulses, and live 100 Hz `TractionGuard` revealed **four actionable couplings**:

### Finding 1 (Highest-Impact Discovery): `TiSteerDeltaDown` Bottlenecks `SLIP_WHIP_DAMP_MAX`
2D Sobol surface on `SLIP_WHIP_DAMP_MAX ∈ [0.0, 0.425, 0.85]` × `TiSteerDeltaDown ∈ [10, 25, 40]`:

- **`slip_whip_active_pct`** (`S1_a = 0.51`, `S1_b = 0.25`, **`S_int = 0.24`**):
  - At `TiSteerDeltaDown = 10`: `[0.518%, 0.506%, 0.518%]` — `SLIP_WHIP_DAMP_MAX` is **completely choked** because `CarController` rate-limits torque release (`~260` counts takes `173 ms` at default `TiSteerDeltaDown = 15`, outlasting the initial whip burst).
  - At `TiSteerDeltaDown = 25`: `[0.553%, 0.353%, 0.341%]` — unbottlenecking torque release unlocks a **35–38% reduction in rack-whip duration**.
- **`slip_peak_lat_err_m` & `curve_min_clearance_m`** (`S1_a = 0.28`, `S1_b = 0.23`, **`S_int = 0.49`**):
  - At `(SLIP_WHIP_DAMP_MAX = 0.425, TiSteerDeltaDown = 25..40)`: `slip_peak_lat_err_m = 0.305 m`, `curve_min_clearance_m = +0.374 m`.
  - At `(SLIP_WHIP_DAMP_MAX = 0.85, TiSteerDeltaDown = 40)`: `slip_peak_lat_err_m` jumps to **`0.450 m`** and `curve_min_clearance_m` drops to **`+0.230 m`** — dumping 85% of torque at 40 counts/tick starves dry-side holding torque mid-curve right as the tire re-grips.
- **Predicted sweet spot (closed-loop sim):** **`SLIP_WHIP_DAMP_MAX ≈ 0.50–0.65`** paired with **`TiSteerDeltaDown ≈ 25–30`** (well inside `TI_LIMIT_BOUNDS["TI_STEER_DELTA_DOWN"] = (10, 100)`).

### Finding 2: `SteerKP` Directly Drives Wet Rack-Whip Severity Inside `slip_inhibit`
2D Sobol surface on `SteerKP ∈ [0.35, 0.575, 0.80]` × `SLIP_WHIP_DAMP_MAX ∈ [0.0, 0.425, 0.85]`:
- `slip_inhibit` disables `ADAPTIVE_KP_HI`, `CURVE_ENTRY_LEAD_S`, and the stiction breaker, and freezes/bleeds `PLANT_KI`, **but base `SteerKP` remains active**.
- Higher `SteerKP` monotonically raises `slip_max_wheel_rate_deg_s` (`71.25 → 78.75 → 82.5 deg/s`, `S1_a = 0.82`) and `slip_peak_lat_err_m` (`0.296 → 0.312 → 0.325 m`, `S1_a = 1.00`), and partially fights `SLIP_WHIP_DAMP_MAX` (`S_int = 0.21` on `slip_whip_active_pct`: `0.388%` at `SteerKP=0.575` vs. `0.482%` at `SteerKP=0.80`).
- **Implication for upcoming `SteerKP 0.50 ↔ 0.65` A/B:** `0.50` remains slightly calmer on wet/puddle roads; `0.65` trades modest extra wet whip sensitivity for tighter dry-curve authority.

### Finding 3: Cold-Weather EPS Stribeck Stiction Amplifies Hydroplane Whip
- In the `wet_hydroplane_48` Morris sweep (Active Autotuners), `rack_stiction_counts` was the **#1 controller/plant amplifier of `slip_max_wheel_rate_deg_s` (`+87.2 deg/s`)** and **#2 driver of `slip_max_yaw_err_ms2` (`+0.70 m/s²`)**.
- Physically, high static EPS stiction stores extra breakaway torque in the column prior to a puddle; when front tire aligning torque collapses, that stored torque releases abruptly into a faster rack whip.

### Finding 4: `FRICTION_TORQUE` Is Not Gated by `slip_inhibit`
- In `latcontrol_torque.py`, the breakaway friction relay (`self.friction_torque * u_max`) remains active during `slip_inhibit`.
- In the 2D `FRICTION_TORQUE × SLIP_WHIP_DAMP_MAX` grid (`S_int = 0.19` on `slip_whip_active_pct`, `S_int = 0.38` on `slip_max_wheel_rate_deg_s`), raising `FRICTION_TORQUE` (`0.04 → 0.14`) increases `slip_peak_lat_err_m` (`0.300 → 0.314 m`) and partially offsets `SLIP_WHIP_DAMP_MAX` (`0.388% → 0.435%`).

---

## 6. Recommended Next Steps (Evidence-Scoped)

1. **Run the ready `SteerKP` (`0.50 ↔ 0.65`) on-car A/B test** on your next dry commute and score it with `cli.py validate-ab` to calibrate $\Delta_{\text{sim}}$ vs. $\Delta_{\text{real}}$ without commit or weather confounders.
2. **Evaluate raising `TiSteerDeltaDown` from `15 → 25–30`** (live-adjustable via the Mazda TI Test Panel or as a future A/B) to unbottleneck `SLIP_WHIP_DAMP_MAX = 0.65` on wet roads and speed up S-curve unwind without crossing the `(0.85, 40)` over-damped curve cliff.
3. **Optional `LatControlTorque` / `TractionGuard` follow-ups (sim-first, then preflight-gated):**
   - Test attenuating or gating `friction_torque` relay during `slip_inhibit` in `VirtualCX5World` (checking both wet puddles and dry-side holding).
   - Evaluate whether a **corroborated Stage-1 rule** (e.g., medium wheel drag `0.45–0.75 m/s` *simultaneously* with `yaw_err >= 0.55 m/s²` — matching segs 46/47 without false-triggering on dry potholes) improves asymmetric puddle-pull recovery without hurting dry false-positive margin.

---

## 7. Addendum: Live Code Sync (`28f45e8209`) & Dual-Review Hardening (`2026-12-07`)

Following independent read-only audits by Codex Astra (`gpt-6.2-astra`) and Claude Fable (`fable`), the parameter graph and simulator calibration hooks were hardened and re-swept against live StarPilot (`28f45e8209` + `551c2625e9` + Track A physics fixes):

- **Findings 1 & 4 resolved in production StarPilot (`28f45e8209`):**
  - `LatControlTorque` now gates the breakaway friction relay off during `slip_inhibit`, and `CarController` applies slip-only `TI_STEER_SLIP_DELTA_DOWN = 25` counts/tick when `_slip_fast_release_active` fires while keeping dry `TI_STEER_DELTA_DOWN = 15`.
  - Re-sweeping the 2D `SLIP_WHIP_DAMP_MAX × TiSteerDeltaDown` surface on live code confirms the bottleneck is **eliminated**: `slip_whip_active_pct` interaction dropped from **`S_int = 0.24` → `0.004`** (`S1_a = 0.994` on `SLIP_WHIP_DAMP_MAX`, `S1_b = 0.002` on dry `TiSteerDeltaDown`), cutting whip duration `0.577% → 0.377–0.400%` cleanly even at dry `TiSteerDeltaDown = 15`.
  - Note: `TiSteerDeltaDown` is explicitly excluded from `ti_ab.py` on-car A/B alternation; keep dry `TiSteerDeltaDown = 15` and rely on `TI_STEER_SLIP_DELTA_DOWN = 25` during slip.
- **First on-car `SteerKP` (`0.50 ↔ 0.65`) A/B (`rlogs-0028`):**
  - Enforcing strict committed-block (`reason == "done"`) accounting in `split_ab_metrics_from_event_stream` revealed `rlogs-0028` contained **only 1 completed A block + 1 completed B block** alongside **6 voided blocks**. A future dry highway/commute drive with **`>= 3` completed A/B block pairs** is needed for statistically powered `block_stats` bootstrap CIs and `verified` eligibility.
- **Twin plausibility & paired Morris hardening:**
  - `wet_0026_seg38_40` is now honestly flagged **`twin_invalid`** (`excessive_lane_crossings`, `road_load_mismatch`, `unphysical_min_clearance`, plus `clip_pinned_fields` from `fit_plant_from_rlog`).
  - `dry_fof223_seg11_13` scores **`73.3%`** (`status=scored`) with LSB-corrected `sas_noise_deg = 0.0486°` and properly applied `rack_kinetic_frac`.
  - Pairing frozen vs. active Morris trajectories (`n=4`, common random numbers) and routing anomalies through `metric_noise_floor` reduced `autotuner_pushback` flags from **`235` → `21`**.
  - All CLI output paths (`sweep`, `attach`, `validate-*`, `query --format json|md`, `render`) now enforce a hard pre-publication privacy gate and record StarPilot commit + source-file provenance.

---

## 8. Addendum: Phase 1–2b Deploy (`1ee84d7bed`), 95-Min `vfof223` A/B Drive, & Generalization Roadmap (`2026-12-08`)

### Deployed & Verified (`cec2addd80` → `291edd3c0e` → `1ee84d7bed`)
- **Phase 1 (`cec2addd80`):** Refined `LatControlTorque` constants (`PLANT_KP_DEFAULT = 0.45`, `PLANT_KI = 0.23`, `FF_SMOOTH_SECONDS = 0.066`, `PLANT_PID_DELAY_MAX_S = 0.17`, `UNWIND_I_BLEED_TAU = OPPOSITE_I_BLEED_TAU = 0.14`, `FRICTION_VEL_FADE = 3.5/12.0`, `ADAPTIVE_KP_HI = 0.90`) and switched Comma 3X to `vfof223`.
- **Phase 2 (`291edd3c0e`, clean revert checkpoint):** Separate `alpha_ti_left` / `alpha_ti_right` in `lateral_plant.py` + atomic cross-drive persistence (`plant_persist.py`, zero hot-path flash I/O) + 20 Hz zero-allocation FF-only curve-entry horizon preview (`HORIZON_PREVIEW_S = 0.40`, `HORIZON_FF_GAIN = 0.50`, winning 3-for-3 on real-ONNX `vfof223`, `fof223`, and `tsf`).
- **Phase 2b (`1ee84d7bed`, live on Comma 3X, `282 passed, 138 subtests passed`):**
  - Fixed `35.9%` false `steer_limited_by_safety` freeze (1-frame aligned `prev_cc` vs `CO`, `> 0.03` tolerance in `controlsd.py` & mirrored in `world_runner.py`; always allow `pid.i` unwind/opposite bleed toward zero).
  - Fixed mount-roll-tilted bank gate in `update_online_alpha` (`abs(roll + lat_accel_offset / 9.81) <= 0.04`) and lowered `ONLINE_ALPHA_MIN` from `0.88 → 0.82` to match measured cold-weather CX-5 high-torque gain (`0.79–0.86`).
  - Added unwind-gated speed-scheduled `base_kp` (`SteerKP = 0.45` calm `>=65 mph` straight floor, `1.25x` [`0.5625`] below `55 mph` and during curve turn-in/holding, returning to `1.0x` on curve unwinds) based on the 95-min `vfof223` `SteerKP` (`0.45 ↔ 0.60`) A/B speed crossover at `~58 mph`.
- **Confirmed Rejects (Do Not Re-Test):** `HighwaySmoothingLevel = 7/8` on `vfof223`, curve-exit unwind lead, lowering `unwinding_curve` `|ff_rate|` threshold, curve-gated `TI_STEER_DELTA_UP = 13/14`, raising dry `TI_STEER_DELTA_DOWN` above `15`, replacing `torqued` `latAccelOffsetFiltered` (within `0.008 m/s²` of true straight residual `-0.263 m/s²`), coupling horizon preview time to `0.72 * lat_delay` (`lagd` settled at `0.345 s`), and `UNWIND_RATE_KD` (`0.015` slowed clean curve exits in `test_20`).

### Standing Roadmap — Do Not Forget to Circle Back
1. **Step 1 — Verify `1ee84d7bed` on Next Real Drive:**
   - Confirm `steer_limited_by_safety` drops from `35.9%` → `<2%`.
   - Verify `plant_alpha_learned.json` converges and persists cleanly across ignition cycles (`alpha_ti_left` / `alpha_ti_right` capturing uniform `~3–4%` L/R asymmetry + seasonal gain).
   - Verify speed-scheduled `Kp` delivers crisp `<58 mph` corners and rock-solid `65+ mph` interstate straights, and measure remaining straight-road stiction (`straightStuck`) now that `pid.i` and `onlineFriction` are no longer frozen 36% of the drive.
2. **Step 2 — Weather, Wet-Road, & Tire Generalization (Preserving CX-5 Hypertune):**
   - Freeze `alpha_ti_L/R` whenever `TractionGuard.caution_active` or `paramsd.stiffnessFactor < 0.85` (in addition to `slip_inhibit`).
   - While `TractionGuard.caution_active` or `stiffnessFactor < 0.85`, reduce curve-slowing lateral accel target by `~20–25%` and soften `HORIZON_FF_GAIN` (`0.50 → 0.25`) + `KP_LOW_SPEED_BOOST` (`1.25 → 1.0`).
   - Scale `ti_curve_demand` effective curve capacity by bounded learned `alpha_ti_L/R` so corner speeds track tire wear, cold/warm grip, and vehicle strength automatically.
   - Check Mazda CAN DBC for wiper / ambient-temperature (`<= 2°C`) signals for light proactive `~10%` wet/freezing curve-speed margin before first slip.
3. **Step 3 — Multi-Mazda TI & Multi-Model Generalization:**
   - Keep current CX-5 `Q_BP`/`GS_BP` untouched as the `MAZDA_CX5` prior; add mass/ratio-scaled priors keyed by `CP.carFingerprint` (`MAZDA_3`, `MAZDA_6`, `MAZDA_CX9`) and per-fingerprint track width in `traction_guard.py`.
   - Split `alpha_stock` (`120–280` counts) vs `alpha_ti_L/R` (`320–560` counts) with wider `[0.75, 1.25]` bounds persisted per `carFingerprint`, plus slow straight-road zero-tracking for `STEER_RELATED.STEER_TORQUE` (`BREAKAWAY_TORQUE`).
   - Extend `OnlineFcRatioLearner` (`ti_curve_plannerd.py`, 5 Hz off control core) to also self-calibrate the short `+0.40 s` horizon preview ratio per driving model (bounded `[0.7, 1.2]`).
   - Keep the 3-model real-ONNX GPU benchmark (`vfof223` v9, `fof223` v9, `tsf` v16) as a standing regression gate for all future lateral changes.
