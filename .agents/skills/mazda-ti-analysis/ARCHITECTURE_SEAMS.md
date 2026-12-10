# Mazda CX-5 TI Architecture, IPC Map & Enforced Seams

Read this before modifying any cross-process signal, tuning limit, curve/cruise authority rule, or simulator seam.

## 1. Process, Cadence & IPC Transport Map

```mermaid
flowchart LR
  subgraph RT100["100 Hz Real-Time Control Core (Zero Allocation, Zero Flash I/O)"]
    CTRL["controlsd.py\nLatControlTorque / MazdaTiPrunedController\nTiLateralPlant (B4 3x3 RLS)"]
    CARD["card / carcontroller.py\nMazdaTiControllerHooks\nMazdaRedneckCruise"]
  end

  subgraph CORE03["Cores 0-3 (Off Control Core)"]
    PLAN["ti_curve_plannerd.py (5 Hz)\nPlanner + WetWeatherMargin\nOnlineFcRatioLearner"]
    SD["selfdrived / alerts.py\nTractionGuard + MazdaTiAlerts"]
    UI["ui_panel.py / ui_curve_view.py\nA/B & Tuning UI"]
    MCP["ti_mcp_server.py\nRead-Only Telemetry"]
  end

  subgraph STORES["State & IPC Transports"]
    TMPFS["/dev/shm/ti_curve_ipc (TmpfsStore)\nTiLivePlant, TiCurvePlan, TiCurveView,\nTiCurveDeliver, TiSetSpeedLeft,\nTiTractionCap, TiAbStatus, MazdaTiCardCmdRecord"]
    FLASH["/data/params (C++ Params)\nparams_keys.h persistent defaults\nSteerKP, TiSteer*, TiCurveOn, SLCWheelOverride"]
    DATA["/data/ti_curve/\npruned_control.flag (=1), plant_alpha_learned.json,\ncurve_memory_v1.npz, fc_ratio_learned.json"]
  end

  CTRL -- "cereal carControl + 0.2 Hz TiLivePlant" --> TMPFS
  CTRL -- "async off-thread save" --> DATA
  CARD -- "cereal carState/carOutput + MazdaTiCardCmdRecord" --> TMPFS
  PLAN -- "5 Hz TiCurvePlan / TiCurveView" --> TMPFS
  TMPFS -- "TiLivePlant, TiTractionCap, TiCurveStatus" --> PLAN
  TMPFS -- "TiCurvePlan, TiTestPause" --> CARD
  TMPFS -- "TiCurveDeliver, TiSetSpeedLeft, TiTractionCap" --> SD
  FLASH --> UI
  FLASH -- "1 Hz throttled cache" --> CTRL
  FLASH -- "1 Hz throttled cache" --> CARD
  TMPFS --> UI
  TMPFS --> MCP
```

### Critical Transport Rules
- **`TmpfsStore` (`/dev/shm/ti_curve_ipc`)** is the ONLY store allowed for high-rate (`0.2–100 Hz`) or transient IPC keys (`TiLivePlant`, `TiCurvePlan`, `TiCurveDeliver`, `TiSetSpeedLeft`, `TiCurveStatus`, `TiTractionCap`, `TiTestHold`, `TiTestPause`, `TiAbStatus`, `MazdaTiCardCmdRecord`).
- **Flash `Params()`** (`params_keys.h`) is for persistent user settings read at startup or throttled `<= 1 Hz` — NEVER written in 100 Hz loops.
- **Yaw source split (real car & sim):** `TractionGuard` (`selfdrived`) uses **100 Hz CAN `0x075`**; `LatControlTorque` & `SlipInhibitTracker` (`controlsd`) currently use **20 Hz `deviceMotion`**. Never silently feed 100 Hz CAN yaw into sim `latcontrol` unless production `controlsd` also does.

## 2. Single-Source-of-Truth Contract Owners

Never duplicate a derivation, clamp, or JSON schema in a second file — import or delegate to the canonical owner:

| Contract | Canonical Owner | Consumers |
|---|---|---|
| TI torque limits, `SteerKP` clamp `[0.225, 0.90]` (default `0.45`), CAN `0x075` yaw scale/zero | `opendbc_repo/opendbc/car/mazda/values.py` | `controlsd`, `latcontrol_torque`, `mazda_ti_pruned_control`, `ti_curve_plannerd`, `ti_curve_demand`, `ui_panel`, `test_17` |
| Live plant capacity (`alpha_ti/stock_L/R`, `c_off_L/R`, `dead_stock`, `c_off / 2.15` formula) | `opendbc_repo/opendbc/car/mazda/lateral_plant.py` (`PlantCapacitySnapshot`, `compute_effective_capacity_scales`) | `controlsd` (`TiLivePlant`), `ti_curve_plannerd`, `world_runner` |
| C++ persistent param defaults & types | `openpilot/common/params_keys.h` | Compiled `libparams_c.so`, `ui_panel` (enforced by `test_17`), `redneck_cruise`, `world_runner` |
| A/B scored/committed seconds schema (`TiAbStatus`, `TiAbProgress`) | `openpilot/starpilot/mazda_ti/ti_ab.py` (`parse_scored_seconds`) | `ti_panel_logic`, `ui_panel`, `vehicle_large` |
| Curve speed ceiling arbitration (`TiCurvePlan` authoritative over `CurveHost` when fresh) | `openpilot/starpilot/car/mazda/redneck_cruise.py` + `software_cruise/engine.py` | `card`, `car_hooks` (`DeliveryMonitor`), `alerts.py` |

## 3. Enforced Cross-Process Seams (`parity_enforcement.py`)

Before editing any cross-cutting area, query its exact tagged touchpoints; before committing, run `--diff-check HEAD` on host Python (where `git` is available):

```powershell
python -c "import sys; sys.path.insert(0, r'F:\repos\starpilot'); from openpilot.starpilot.mazda_ti.preflight import parity_enforcement as pe; raise SystemExit(pe.main(['--seam', 'all']))"
python -c "import sys; sys.path.insert(0, r'F:\repos\starpilot'); from openpilot.starpilot.mazda_ti.preflight import parity_enforcement as pe; raise SystemExit(pe.main(['--diff-check', 'HEAD']))"
```

Controlled `@seam:` vocabulary (enforced by `test_15` alongside `# LINT.IfChange` / `# LINT.ThenChange`):
- `plant-capacity` — `lateral_plant.py` ↔ `controlsd.py` ↔ `ti_curve_plannerd.py` ↔ `world_runner.py`
- `curve-speed-authority` — `ti_curve_plannerd.py` ↔ `redneck_cruise.py` ↔ `car_hooks.py` ↔ `alerts.py`
- `standstill-mrcc` — `carcontroller.py` ↔ `software_cruise/engine.py` ↔ `world_physics.py`
- `lateral-ff-guard` — `mazda_ti_pruned_control.py` ↔ `latcontrol_torque.py`
- `wet-low-grip` — `ti_curve_plannerd.py` (`WetWeatherMargin`) ↔ `latcontrol_torque.py` (`LOW_GRIP_STIFFNESS_THRESH`)
- `lane-change` — `latcontrol_torque.py` ↔ `mazda_ti_pruned_control.py`
- `ui-params` — `values.py` ↔ `params_keys.h` ↔ `ui_panel.py`
- `speed-limit-slc` — `params_keys.h` ↔ `redneck_cruise.py` ↔ `world_runner.py`
- `ab-test-exclusion` — `controlsd.py` ↔ `ti_ab.py` ↔ `ti_panel_logic.py` ↔ `car_hooks.py`

## 4. Measurable Comfort ("Pro-Chauffeur") Targets

Evaluate every lateral/longitudinal change against both hard safety invariants and comfort metrics:
- **Hard invariants:** `0` lane crossings, `100%` road completion, `0` off-road events, `0.00 s` sustained torque saturation, `0` `ff_opposing_p_on_unwind_ticks`, `0` MRCC hold-jump violations, `0` driver SET fights.
- **Comfort metrics:** maximize `min_clearance_m` & `mean_clearance_m`, minimize `exit_bounce_max_m` (strict target `<= 0.55 m`), `straight_y_sd_m` (lane wander), `straight_hwy_steer_rate_rms`, and `lat_jerk_rms` across all 3 ONNX models (`vfof223`, `fof223`, `tsf`) in both `COLD` and `WARM` starts.
