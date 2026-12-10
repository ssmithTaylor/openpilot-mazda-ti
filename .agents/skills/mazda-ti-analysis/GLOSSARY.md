# Mazda CX-5 TI Technical Dictionary & Gotchas

Quick-lookup technical reference across sessions and compaction. For domain terms and preferred phrasing, see [CONTEXT.md](../../../CONTEXT.md).

## 1. Repositories, Branches & Paths

| Location | Role | Branch / Remote |
|---|---|---|
| `F:\repos\starpilot` | **Active production StarPilot fork** (all car code, preflight sim, tests) | `mazda-ti-port` → `origin/mazda-ti-port` (base: `stable` = StarPilot 7.0.3) |
| `/data/openpilot` (Comma 3X) | Live on-device checkout (fast-forward from `origin/mazda-ti-port`) | `mazda-ti-port` |
| `F:\repos\openpilot-mazda-ti` | Historical FrogPilot/MoreTore fork, `tools/mazda_ti` replay/analysis tools, skills, `CONTEXT.md` | Analysis & skills workspace |
| `/data/media/0/realdata/` (Comma 3X) | Live StarPilot drive logs (`rlog.zst`, `qlog.zst`) — **not** `_konik` | Pull throttled (`~10 MB/s`) |
| `/data/ti_curve/` (Comma 3X) | Persistent curve & plant data: `pruned_control.flag` (`=1`), `plant_alpha_learned.json` (preserve across deploys!), `curve_memory_v1.npz`, `ingested_routes.json`, `fc_ratio_learned.json` | Private — never commit |
| `E:\openpilot-mazda-ti-data\` | Local PC archive of pulled rlogs/qlogs (disposable bulky scratch on `C:` temp) | Never commit |

## 2. Sign Conventions (Zero-Tolerance Check)

| Signal / Variable | Positive Direction | Where |
|---|---|---|
| `desired_curvature`, `RoadTrack.curvature` | **RIGHT (+)** | `modelV2`, `controlsd`, `world_physics.py` |
| `modelV2.orientationRate.z` | **RIGHT (+)** | `modelV2` (negated by `MODEL_K_SIGN = -1.0` in `ti_curve_plan.py`) |
| `LatControlTorque` internal `setpoint`, `measurement`, `error`, `command`, `ff`, `pid.i` | **RIGHT (+)** | `latcontrol_torque.py` (`_update_with_plant`) |
| `MazdaPhysicalCar.y_err`, `heading_err`, `act_la`, `liveParameters.roll` | **RIGHT (+)** | `world_physics.py`, `liveParameters` |
| `CarState.steeringAngleDeg`, `steeringRateDeg` | **LEFT (+)** | `carState`, `MazdaPhysicalCar` |
| `CarControl.actuators.torque` (`LatControlTorque.update()` return) | **LEFT (+)** (`-output_torque`) | `controlsd` → `carcontroller.py` |
| `TiLateralPlant.u_prev`, `update_online_alpha(-command, ...)` | **LEFT (+)** | `lateral_plant.py` |
| `ti_curve_memory.kap` / `kap_med`, `ti_curve_plan.yaw_k` | **LEFT (+)** | `ti_curve_memory.py`, `ti_curve_plan.py`, `ti_curve_plannerd.py` |
| CAN `0x075` bytes 4–5 yaw rate (`yaw_from_can`) | **LEFT (+)** (after negation) | `ti_curve_plannerd.py` |

## 3. Production Modules & Telemetry Fields

### Lateral Control (`mazda_ti_pruned_control.py`, `latcontrol_torque.py`, `lateral_plant.py`)
- **Active production controller:** `MazdaTiPrunedController` (`openpilot/selfdrive/controls/lib/mazda_ti_pruned_control.py`), enabled via `/data/ti_curve/pruned_control.flag = 1` (`spatial_preview.flag` absent).
- **B4 3×3 RLS & `PlantCapacitySnapshot` (`opendbc_repo/opendbc/car/mazda/lateral_plant.py`):** Identifies `y = alpha_stock * x_s + alpha_ti * x_t - c_off + b_off` per turn side (`ONLINE_RLS_TRACK_TAU = 10.0 s`, first-curve collinear Branch 4 `ONLINE_ALPHA_TAU = 12.0 s`), persists to `/data/ti_curve/plant_alpha_learned.json`, and broadcasts live at `0.2 Hz` via `TiLivePlant` tmpfs (`PlantCapacitySnapshot`, peak-capacity correction `c_off / 2.15`).
- **Unified Coulomb preload:** `TiLateralPlant.coulomb_counts()` derives `f_c` (~`32.6 cnt` CX-5 prior, clamped `[15, 55]`) using `force_stock_ti=True` so low-speed `LKAS_BLOCK` never causes a `55 cnt` cliff.
- **Guarded `HORIZON_FF`:** Active for curve turn-in (`+2.2 cm` clearance / `-2.3 cm` exit bounce), strictly zeroed (`ff_hor = 0.0`) on `unwind_active`, `des_la_rate * desired_la < -0.05`, `ff_hor * p_right < 0`, `slip_inhibit`, or `lane_change_active` (enforced: `ff_opposing_p_on_unwind_ticks == 0`).
- **Straight-gated `d_hat` freeze:** Stuck-rack disturbance-observer freeze gated to `(sr_abs < 0.75) and (abs(meas_f) < 0.25)`.
- **`SteerKP` semantics (`values.py` canonical clamp):** Scales speed-scheduled `Kp(v)` around `0.45` default (`[0.225, 0.90]` effective clamp; UI `[0.25, 0.90]`).
- **Legacy path note:** Legacy `latcontrol_torque._update_with_plant` (`pruned_control=0`) and its `FRICTION_TORQUE=0.08`, `PLANT_ANGLE_FLOOR_DEG`, `onlineFriction`, and `onlineAngleFloor` knobs are **inactive in production** — do not tune them for active drives.
- **Runtime rule:** **100 Hz, strictly zero-allocation scalar math, zero flash disk I/O.**

### Hydroplane & Traction Guard (`openpilot/starpilot/mazda_ti/traction_guard.py`)
- 100 Hz 3-stage traction guard (`TractionGuard`, `early_slip_detected`) fusing `CS.espActive`, 4-wheel CAN `WHEEL_SPEEDS` (`FL/FR/RL/RR`), and steered-vs-IMU yaw mismatch (`|curv*v² - yaw_imu*v|`).
- Stage 1 (`early_slip` / `slip_inhibit`): freezes & bleeds `pid.i`, blocks `ADAPTIVE_KP_HI` / stiction breaker / `CURVE_ENTRY_LEAD_S`, pauses all 3 online learners, and arms `SLIP_WHIP` damping.
- Stage 2 (`caution_active` / `TiTractionCap` in tmpfs): stays engaged and publishes a coast-only MRCC cap (`-8 mph` initial drop, `2.0 mph` coast gap, `1.0 s/mph` tap cadence, `12 s` hold).
- Stage 3 (`disengage`): sustained severe slip/yaw loss -> `IMMEDIATE_DISABLE` (`2.0 s` cooldown).

### Parameter Relationship Graph & Workbench (`tools/mazda_ti/param_graph/`)
- AST-verified 71-node / 83-edge DAG (6 coupling hubs, 3 autotuner loops, 33 unified 100 Hz metrics, 5 regimes including `wet_hydroplane_48`).
- Query natively without Docker via `python -m tools.mazda_ti.param_graph.cli {summary|explain|paths|rank|what-if|interactions|sim-real}`. Offline HTML workbench: `C:\Temp\param_graph\workbench.html` (`C:\Temp\param_graph\bundle.json`). See [PARAM_GRAPH.md](PARAM_GRAPH.md).

### Curve Planner Daemon (`openpilot/starpilot/mazda_ti/ti_curve_plannerd.py`)
- Runs at **5 Hz** on cores 0–3 (`keep_off_control_core`), `gc.freeze()` after memory load.
- `SUBMASTER_BASE_SERVICES`: `carState`, `modelV2`, `can`, `carOutput`, `deviceMotion`, `mapdOut`, `mapdExtendedOut`, `slcState` (+ `GPS_SERVICES`).
- **Gotcha:** Never subscribe to `"modelIdentity"` in `SubMaster` — it is a recorder-only service (not a field on `cereal.log.Event`) and crashes `SubMaster.__init__` with `KjException`. Read active model via `openpilot.starpilot.models.manager.preferences()` (`small` / `big`).
- `OnlineFcRatioLearner`: compares delayed `modelV2` curvature predictions (`2/4/5/6 s`) against realized `yaw_k` at target odometer (`|yaw_k| * v² >= 0.65 m/s²`), updates bounded EMA (`[0.45, 1.15]`), and atomically saves `/data/ti_curve/fc_ratio_learned.json` keyed by model name at most every `60 s`.
- `ti_curve_memory_updater.py`: offroad daemon ingesting `qlog.zst` (15× faster than `rlog.zst`), rejecting turn-offs/blinker/low-speed/high-yaw outliers to prevent straight-road curvature poisoning, and mirroring new two-lane roads.

### Software Cruise (`openpilot/starpilot/software_cruise/engine.py`, `openpilot/starpilot/car/mazda/redneck_cruise.py`)
- `select_target_speed(...)`: arbitrates `driver_ceiling_ms`, `slc_cap_ms`, `curve_cap_ms` (`TiCurvePlan` is authoritative over StarPilot `CurveHost` when fresh), `nav_cap_ms`, and E2E/lead slowdown.
- **Standstill & MRCC floor:** `SET-`/`SET+` are gated at/below MRCC's `20 mph` floor behind stopping leads and on `cs.standstill or cs.cruiseState.standstill`; Mazda `carcontroller.py` applies a `0.25 s` (`resume_counter >= 25`) standstill `0x09D RES` debounce.
- `E2E_DECEL_ACTIVATION_MS2 = -0.25`: active E2E braking threshold. Between `-0.25` and `0.0` on an open road (`not lead_present and not should_stop`), `e2e_open_road_recovering` prevents tiny coast ripples from freezing post-curve speed recovery.
- `CRZ_BTNS` (`0x09D`) tap cadence: `0.20 s` fast cycle with fallback; Mazda MRCC cluster floor `20 mph`.

### Driving Models (Comfort Finalists on Comma 3X)
- **`vfof223`** (active Comma 3X default), **`fof223`**, **`tsf`** — all 3 are gated together in the 3-model GPU-parallel ONNX regression-diff gate (`COLD` & `WARM`); `wmi923`, `wmi1123` also supported.
- Known static `FC_RATIO_BY_MODEL`: `north-dakota` (default prior), `dark-souls`. All other models automatically calibrate online via `OnlineFcRatioLearner`.

## 4. Non-Negotiable Operational Rules
- **Privacy:** Never print or commit raw GPS lat/lon (even rounded), LAN IPs, dongle IDs, VINs, SSH keys, or tokens.
- **Deploy Gate:** Before deploying any change to the Comma 3X, run full Docker preflight (`run_preflight.py`, including `test_preflight_daemons.py`). After fast-forwarding `/data/openpilot`, run a live on-device smoke check verifying real `SubMaster`, active model lookup, `OnlineFcRatioLearner`, `LatControlTorque`, and `select_target_speed`.
- **No Unapproved Panda Safety Edits:** Preserve `TI ±600` / `Stock EPS ±308` vehicle envelope unless explicitly authorized.
