"""Canonical equation-derived parameter dependency graph for the Mazda CX-5 Gen1 TI StarPilot stack.

Every node and structural edge is anchored directly to a production file and symbol so `graph_audit.py`
can verify code-truth parity via AST inspection and catch stale or hallucinated relationships.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from .common_metrics import METRIC_SPECS


@dataclass(frozen=True)
class NodeSpec:
  id: str
  label: str
  kind: str  # knob_param | knob_const | plant_state | hub | autotuner_state | metric
  domain: str  # lateral | ti_actuation | curve_long | plant | outcome
  module_path: str = ""          # relative to starpilot root
  symbol: str = ""               # Python symbol or Param key
  override_target: str = ""      # param:<Key> | const:<module>:<ATTR> | world:<kwarg> | ""
  default_value: float | None = None
  sweep_low: float | None = None
  sweep_high: float | None = None
  unit: str = ""
  sign_convention: str = "scalar"  # RIGHT+ | LEFT+ | scalar
  description: str = ""


@dataclass(frozen=True)
class EdgeSpec:
  src: str
  dst: str
  kind: str  # direct_math | gating | limiter | feedback_loop | regime_modulator
  expected_sign: int  # +1 | -1 | 0 (ambiguous / non-monotonic)
  mechanism: str
  code_ref: str = ""             # relative_file:function_or_symbol
  ast_symbols: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# 1. Tunable Knobs, Plant States, Coupling Hubs, Autotuners & Outcome Metrics
# ---------------------------------------------------------------------------

KNOB_AND_PLANT_NODES: tuple[NodeSpec, ...] = (
  # --- User Params (StarPilot Params) ---
  NodeSpec(
    id="SteerKP", label="SteerKP (Base Kp)", kind="knob_param", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="PLANT_KP_DEFAULT", override_target="param:SteerKP",
    default_value=0.45, sweep_low=0.35, sweep_high=0.80, unit="m/s^2 per m/s^2",
    sign_convention="scalar",
    description="Proportional lateral error gain on straights and low-error bends before adaptive Kp ramps.",
  ),
  NodeSpec(
    id="TiSteerMax", label="TiSteerMax", kind="knob_param", domain="ti_actuation",
    module_path="opendbc_repo/opendbc/car/mazda/values.py",
    symbol="TI_STEER_MAX", override_target="param:TiSteerMax",
    default_value=600.0, sweep_low=450.0, sweep_high=600.0, unit="counts",
    sign_convention="scalar",
    description="TI torque envelope ceiling (clamped at 600-count hardware ceiling); also scales normalized friction relay, breaker, and _stock_scale.",
  ),
  NodeSpec(
    id="TiSteerDeltaUp", label="TiSteerDeltaUp", kind="knob_param", domain="ti_actuation",
    module_path="opendbc_repo/opendbc/car/mazda/values.py",
    symbol="TI_STEER_DELTA_UP", override_target="param:TiSteerDeltaUp",
    default_value=10.0, sweep_low=5.0, sweep_high=15.0, unit="counts/tick",
    sign_convention="scalar",
    description="Max TI torque climb per 10 ms tick (capped <=15 by Panda 400-count/250ms RT window).",
  ),
  NodeSpec(
    id="TiSteerDeltaDown", label="TiSteerDeltaDown", kind="knob_param", domain="ti_actuation",
    module_path="opendbc_repo/opendbc/car/mazda/values.py",
    symbol="TI_STEER_DELTA_DOWN", override_target="param:TiSteerDeltaDown",
    default_value=15.0, sweep_low=10.0, sweep_high=40.0, unit="counts/tick",
    sign_convention="scalar",
    description="Max TI torque release rate per 10 ms tick on curve unwind and reversals.",
  ),

  # --- Lateral Controller Constants (latcontrol_torque.py) ---
  NodeSpec(
    id="PLANT_KI", label="PLANT_KI (Integrator Gain)", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="PLANT_KI", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:PLANT_KI",
    default_value=0.23, sweep_low=0.08, sweep_high=0.35, unit="1/s",
    sign_convention="scalar",
    description="Steady-state lateral error integrator gain; trims persistent bank/stiction error but can hang on exit.",
  ),
  NodeSpec(
    id="ADAPTIVE_KP_HI", label="Adaptive Kp Ceiling", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="ADAPTIVE_KP_HI", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:ADAPTIVE_KP_HI",
    default_value=0.90, sweep_low=0.60, sweep_high=1.15, unit="gain",
    sign_convention="scalar",
    description="Upper proportional gain blended in once |error_lsf| exceeds eff_kp_lo..eff_kp_hi.",
  ),
  NodeSpec(
    id="FRICTION_TORQUE", label="Initial Friction Relay", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="FRICTION_TORQUE", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:FRICTION_TORQUE",
    default_value=0.08, sweep_low=0.04, sweep_high=0.14, unit="norm of u_max",
    sign_convention="scalar",
    description="Breakaway friction relay torque prior (adapted online within [0.06, 0.135] unless frozen).",
  ),
  NodeSpec(
    id="PLANT_ANGLE_FLOOR_DEG", label="Straight Angle Floor", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="PLANT_ANGLE_FLOOR_DEG", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:PLANT_ANGLE_FLOOR_DEG",
    default_value=0.35, sweep_low=0.20, sweep_high=0.55, unit="deg",
    sign_convention="scalar",
    description="Rural straight-road steering-angle deadzone prior (adapted online in [0.24, 0.45]).",
  ),
  NodeSpec(
    id="PLANT_HWY_ANGLE_FLOOR_DEG", label="Highway Angle Floor", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="PLANT_HWY_ANGLE_FLOOR_DEG", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:PLANT_HWY_ANGLE_FLOOR_DEG",
    default_value=0.50, sweep_low=0.30, sweep_high=0.70, unit="deg",
    sign_convention="scalar",
    description="Interstate (>=70 mph) deadzone floor blended in from 50->70 mph to suppress high-speed wobble.",
  ),
  NodeSpec(
    id="CURVE_ENTRY_LEAD_S", label="Curve Entry Lead", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="CURVE_ENTRY_LEAD_S", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:CURVE_ENTRY_LEAD_S",
    default_value=0.35, sweep_low=0.0, sweep_high=0.50, unit="s",
    sign_convention="scalar",
    description="Curve-entry-only feedforward derivative lead canceling EPS first-order lag on turn-in.",
  ),
  NodeSpec(
    id="FF_SMOOTH_SECONDS", label="FF Request Smoothing", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="FF_SMOOTH_SECONDS", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:FF_SMOOTH_SECONDS",
    default_value=0.066, sweep_low=0.02, sweep_high=0.14, unit="s",
    sign_convention="scalar",
    description="First-order low-pass time constant smoothing 20 Hz model curvature steps before FF & setpoint.",
  ),
  NodeSpec(
    id="PLANT_PID_DELAY_MAX_S", label="PID Setpoint Delay Cap", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="PLANT_PID_DELAY_MAX_S", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:PLANT_PID_DELAY_MAX_S",
    default_value=0.17, sweep_low=0.10, sweep_high=0.40, unit="s",
    sign_convention="scalar",
    description="Caps lagd delay applied to PID setpoint to prevent stale setpoint hang on curve exits.",
  ),
  NodeSpec(
    id="UNWIND_I_BLEED_TAU", label="Unwind Integrator Bleed Tau", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="UNWIND_I_BLEED_TAU", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:UNWIND_I_BLEED_TAU",
    default_value=0.14, sweep_low=0.10, sweep_high=0.60, unit="s",
    sign_convention="scalar",
    description="Exponential decay time constant bleeding stale pid.i during curve unwind.",
  ),
  NodeSpec(
    id="BREAK_STAGE1", label="Stiction Breaker Stage 1", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="BREAK_STAGE1", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:BREAK_STAGE1",
    default_value=0.15, sweep_low=0.05, sweep_high=0.25, unit="norm of u_max",
    sign_convention="scalar",
    description="Initial stiction breaker torque boost target once wheel is stuck past BREAK_DEBOUNCE.",
  ),
  NodeSpec(
    id="BREAK_DEBOUNCE", label="Breaker Debounce", kind="knob_const", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="BREAK_DEBOUNCE", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:BREAK_DEBOUNCE",
    default_value=0.20, sweep_low=0.10, sweep_high=0.40, unit="s",
    sign_convention="scalar",
    description="Duration low wheel rate + error must persist before stiction breaker ramps in.",
  ),

  # --- Curve Slowing / Longitudinal Coupling ---
  NodeSpec(
    id="TiCurveOn", label="Curve Slowing Enabled", kind="knob_param", domain="curve_long",
    module_path="openpilot/starpilot/mazda_ti/ti_curve.py",
    symbol="PARAM_ON", override_target="param:TiCurveOn",
    default_value=1.0, sweep_low=0.0, sweep_high=1.0, unit="bool",
    sign_convention="scalar",
    description="Enables Stage-1/Stage-2 curve slowing via MRCC button taps, reducing corner v^2*|k| demand.",
  ),
  NodeSpec(
    id="LATE_SHED_MPH", label="Stage-2 Max Late Shed", kind="knob_const", domain="curve_long",
    module_path="openpilot/starpilot/mazda_ti/ti_curve_plan.py",
    symbol="LATE_SHED_MPH", override_target="const:openpilot.starpilot.mazda_ti.ti_curve_plan:LATE_SHED_MPH",
    default_value=5.0, sweep_low=2.0, sweep_high=8.0, unit="mph",
    sign_convention="scalar",
    description="Max speed drop Stage-2 forecast slowing can shed on an unremembered bend.",
  ),

  # --- Wet-Road, Hydroplaning & TractionGuard Knobs (latcontrol_torque.py & traction_guard.py) ---
  NodeSpec(
    id="SLIP_WHIP_DAMP_MAX", label="Slip Whip Damper Max", kind="knob_const", domain="traction",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="SLIP_WHIP_DAMP_MAX", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:SLIP_WHIP_DAMP_MAX",
    default_value=0.65, sweep_low=0.0, sweep_high=0.85, unit="fraction",
    sign_convention="scalar",
    description="Max torque command attenuation during active slip when lightened front tires let rack whip rapidly.",
  ),
  NodeSpec(
    id="SLIP_WHIP_RATE_LO", label="Slip Whip Onset Rate", kind="knob_const", domain="traction",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="SLIP_WHIP_RATE_LO", override_target="const:openpilot.selfdrive.controls.lib.latcontrol_torque:SLIP_WHIP_RATE_LO",
    default_value=15.0, sweep_low=8.0, sweep_high=30.0, unit="deg/s",
    sign_convention="scalar",
    description="Steering-rate threshold where active-slip rack whip damping begins.",
  ),
  NodeSpec(
    id="EARLY_ONE_THRESH", label="Early Single-Wheel Slip", kind="knob_const", domain="traction",
    module_path="openpilot/starpilot/mazda_ti/traction_guard.py",
    symbol="EARLY_ONE_THRESH", override_target="const:openpilot.starpilot.mazda_ti.traction_guard:EARLY_ONE_THRESH",
    default_value=0.85, sweep_low=0.45, sweep_high=1.40, unit="m/s",
    sign_convention="scalar",
    description="Single-wheel speed deviation triggering Stage-1 early_slip freeze/whip-damper before Stage-2.",
  ),
  NodeSpec(
    id="EARLY_YAW_BASE", label="Early Yaw Mismatch", kind="knob_const", domain="traction",
    module_path="openpilot/starpilot/mazda_ti/traction_guard.py",
    symbol="EARLY_YAW_BASE", override_target="const:openpilot.starpilot.mazda_ti.traction_guard:EARLY_YAW_BASE",
    default_value=0.85, sweep_low=0.55, sweep_high=1.35, unit="m/s^2",
    sign_convention="scalar",
    description="Steered-vs-IMU yaw mismatch threshold triggering Stage-1 early_slip on symmetric hydroplaning or pull.",
  ),
  NodeSpec(
    id="TRACTION_INITIAL_DROP_MPH", label="Stage-2 Coast Speed Drop", kind="knob_const", domain="traction",
    module_path="openpilot/starpilot/mazda_ti/traction_guard.py",
    symbol="TRACTION_INITIAL_DROP_MPH", override_target="const:openpilot.starpilot.mazda_ti.traction_guard:TRACTION_INITIAL_DROP_MPH",
    default_value=8.0, sweep_low=3.0, sweep_high=12.0, unit="mph",
    sign_convention="scalar",
    description="Initial coast-only MRCC speed cap reduction on brief Stage-2 hydroplane (lowers v^2 hydroplane risk).",
  ),

  # --- Physical Plant & Environmental Regime States (world_physics.py) ---
  NodeSpec(
    id="rack_stiction_counts", label="Rack Stribeck Stiction", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="rack_stiction_counts", override_target="world:rack_stiction_counts",
    default_value=0.0, sweep_low=0.0, sweep_high=115.0, unit="counts",
    sign_convention="scalar",
    description="Temperature-dependent static EPS rack breakaway threshold in torque counts (code default 0.0; on-car ~45-105).",
  ),
  NodeSpec(
    id="rack_tau_s", label="Rack First-Order Lag", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="rack_tau_s", override_target="world:rack_tau_s",
    default_value=0.45, sweep_low=0.25, sweep_high=0.75, unit="s",
    sign_convention="scalar",
    description="Physical EPS + tire lateral acceleration settling time constant.",
  ),
  NodeSpec(
    id="steer_delay_s", label="Actuator Transport Delay", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="steer_delay_s", override_target="world:steer_delay_s",
    default_value=0.16, sweep_low=0.10, sweep_high=0.24, unit="s",
    sign_convention="scalar",
    description="Pure CAN + EPS command-to-motion transport delay.",
  ),
  NodeSpec(
    id="curv_noise_std", label="Vision Curvature Jitter", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="curv_noise_std", override_target="world:curv_noise_std",
    default_value=0.00003, sweep_low=0.00001, sweep_high=0.00008, unit="1/m",
    sign_convention="scalar",
    description="20 Hz driving-model curvature micro-jitter driving straight-road demand dither.",
  ),
  NodeSpec(
    id="right_gain", label="Right-Turn Plant Gain", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="right_gain", override_target="world:right_gain",
    default_value=1.0, sweep_low=0.82, sweep_high=1.08, unit="ratio",
    sign_convention="scalar",
    description="Physical right-turn lateral gain mismatch (tire wear, alignment, EPS asymmetry).",
  ),
  NodeSpec(
    id="road_mu", label="Tire-Road Friction (mu)", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="road_mu", override_target="world:road_mu",
    default_value=1.0, sweep_low=0.35, sweep_high=1.0, unit="mu",
    sign_convention="scalar",
    description="Baseline tire-road friction coefficient (1.0 dry asphalt, ~0.60-0.70 wet, <0.25 hydroplane).",
  ),
  NodeSpec(
    id="puddle_severity", label="Standing-Water Puddle Severity", kind="plant_state", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="puddle_severity", override_target="world:puddle_severity",
    default_value=0.0, sweep_low=0.0, sweep_high=1.4, unit="scale",
    sign_convention="scalar",
    description="Scales standing-water wheel slip, front aligning-torque collapse, and asymmetric puddle-drag pull (0=dry, 1=seg-39 calibrated).",
  ),
)

HUB_AND_AUTOTUNER_NODES: tuple[NodeSpec, ...] = (
  NodeSpec(
    id="hub_angle_floor_la", label="Hub: Straight Deadzone (angle_floor_la)", kind="hub", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="_update_with_plant", sign_convention="scalar",
    description="Converts angle floor * v^2 * straight_weight into eff_friction_deadzone, eff_kp_lo/hi, and eff_break_err.",
  ),
  NodeSpec(
    id="hub_turnin_phase", label="Hub: Turn-In & Unwind Phase", kind="hub", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="_update_with_plant", sign_convention="RIGHT+",
    description="Couples ff_filter, entry_lead, delayed setpoint, adaptive Kp, and unwind integrator bleed.",
  ),
  NodeSpec(
    id="hub_torque_budget", label="Hub: Torque Sum & Rate Limiter", kind="hub", domain="ti_actuation",
    module_path="opendbc_repo/opendbc/car/mazda/carcontroller.py",
    symbol="CarController", sign_convention="LEFT+",
    description="Combines plant.inverse + frictionRelay + breakerBoost, clips at u_max, then applies TI delta & RT window.",
  ),
  NodeSpec(
    id="hub_speed_authority", label="Hub: Speed & LKAS Authority", kind="hub", domain="curve_long",
    module_path="openpilot/starpilot/mazda_ti/ti_curve_demand.py",
    symbol="need_hi", sign_convention="scalar",
    description="Sets corner speed v_ego, scaling demand v^2|k|, deadzone floor, and 45/52 kph LKAS_BLOCK cliff.",
  ),
  NodeSpec(
    id="hub_rack_stiction_physics", label="Hub: Stribeck Rack Physics", kind="hub", domain="plant",
    module_path="openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    symbol="MazdaPhysicalCar", sign_convention="RIGHT+",
    description="Physical breakaway static->kinetic friction, lag tau, transport delay, and asymmetric L/R authority.",
  ),
  NodeSpec(
    id="hub_tire_traction_slip", label="Hub: Tire Grip, Hydroplane & TractionGuard", kind="hub", domain="traction",
    module_path="openpilot/starpilot/mazda_ti/traction_guard.py",
    symbol="TractionGuard", sign_convention="scalar",
    description="Couples road_mu, standing-water puddles, v^2 hydroplane pressure, 4-wheel slip/yaw detection, Stage-1 slip_inhibit, and Stage-2 coast slowdown.",
  ),
  NodeSpec(
    id="auto_online_friction", label="Autotuner: onlineFriction", kind="autotuner_state", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="ONLINE_FRIC_TARGET_SCALE", sign_convention="scalar",
    description="Adapts friction_torque in [0.06, 0.135] from clean breakaways and backs off on chatter > 1.8 rev/s.",
  ),
  NodeSpec(
    id="auto_online_floor", label="Autotuner: onlineAngleFloor", kind="autotuner_state", domain="lateral",
    module_path="openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    symbol="ONLINE_CHATTER_HI", sign_convention="scalar",
    description="Widens deadzone floor on chatter > 1.8 rev/s; tightens on straightStuck > 0.25 with low chatter.",
  ),
  NodeSpec(
    id="auto_online_alpha", label="Autotuner: onlineAlpha", kind="autotuner_state", domain="ti_actuation",
    module_path="opendbc_repo/opendbc/car/mazda/lateral_plant.py",
    symbol="update_online_alpha", sign_convention="scalar",
    description="Adapts alpha_ti in [0.75, 1.25] (ONLINE_ALPHA_MIN..ONLINE_ALPHA_MAX) on steady loaded curves, shifting plant.inverse and u_hold_est.",
  ),
)

METRIC_NODES: tuple[NodeSpec, ...] = tuple(
  NodeSpec(
    id=f"metric:{m.id}",
    label=m.label,
    kind="metric",
    domain="outcome",
    module_path="tools/mazda_ti/param_graph/common_metrics.py",
    symbol=m.id,
    unit=m.unit,
    sign_convention="scalar",
    description=m.description,
  )
  for m in METRIC_SPECS
)

ALL_NODES: tuple[NodeSpec, ...] = KNOB_AND_PLANT_NODES + HUB_AND_AUTOTUNER_NODES + METRIC_NODES


# ---------------------------------------------------------------------------
# 2. Typed Structural Causal Edges (with expected sign & AST anchors)
# ---------------------------------------------------------------------------

STRUCTURAL_EDGES: tuple[EdgeSpec, ...] = (
  # --- Deadzone Hub ---
  EdgeSpec("PLANT_ANGLE_FLOOR_DEG", "hub_angle_floor_la", "gating", +1,
           "Sets baseline straight-road angle floor before online adaptation.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("online_angle_floor_deg", "angle_floor_la")),
  EdgeSpec("PLANT_HWY_ANGLE_FLOOR_DEG", "hub_angle_floor_la", "gating", +1,
           "Blends wider deadzone from 50->70 mph via hwy_floor_blend.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("PLANT_HWY_ANGLE_FLOOR_DEG", "hwy_floor_blend", "eff_angle_floor_deg")),
  EdgeSpec("hub_speed_authority", "hub_angle_floor_la", "regime_modulator", +1,
           "Higher v_ego scales angle_floor_la quadratically (v^2) and activates 50->70 mph blend.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("v_ego", "angle_floor_la")),
  EdgeSpec("auto_online_floor", "hub_angle_floor_la", "feedback_loop", +1,
           "Online floor directly sets eff_angle_floor_deg below highway blend.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("online_angle_floor_deg", "eff_angle_floor_deg")),
  EdgeSpec("hub_angle_floor_la", "hub_torque_budget", "gating", -1,
           "Wider deadzone suppresses frictionRelay, delays adaptive Kp, and raises eff_break_err.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("eff_friction_deadzone", "eff_kp_lo", "eff_break_err")),

  # --- Turn-In / Unwind Phase Hub ---
  EdgeSpec("SteerKP", "hub_turnin_phase", "direct_math", +1,
           "Sets base proportional gain in PlantPID before error exceeds eff_kp_lo.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("base_kp", "eff_kp")),
  EdgeSpec("ADAPTIVE_KP_HI", "hub_turnin_phase", "gating", +1,
           "Raises effective Kp during large tracking errors (corners / post-stiction breakaway).",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("ADAPTIVE_KP_HI", "eff_kp")),
  EdgeSpec("PLANT_KI", "hub_turnin_phase", "direct_math", +1,
           "Integrates steady-state tracking error; reduces curve drift but increases unwind debt.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:LatControlTorque",
           ("PLANT_KI", "PlantPID")),
  EdgeSpec("CURVE_ENTRY_LEAD_S", "hub_turnin_phase", "direct_math", +1,
           "Adds curve-entry-only derivative lead to ff, advancing turn-in ahead of EPS lag.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("CURVE_ENTRY_LEAD_S", "entry_lead")),
  EdgeSpec("FF_SMOOTH_SECONDS", "hub_turnin_phase", "direct_math", -1,
           "Longer FF smoothing attenuates 20 Hz jitter at the cost of slight phase lag.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:LatControlTorque",
           ("FF_SMOOTH_SECONDS", "ff_filter")),
  EdgeSpec("PLANT_PID_DELAY_MAX_S", "hub_turnin_phase", "direct_math", -1,
           "Longer setpoint delay reduces initial P kick but risks stale-setpoint lag on unwind.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("PLANT_PID_DELAY_MAX_S", "pid_delay")),
  EdgeSpec("UNWIND_I_BLEED_TAU", "hub_turnin_phase", "direct_math", -1,
           "Smaller bleed tau decays stale pid.i faster on curve exit (less exit hang).",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("UNWIND_I_BLEED_TAU", "unwinding_curve")),
  EdgeSpec("curv_noise_std", "hub_turnin_phase", "regime_modulator", +1,
           "Higher vision curvature jitter injects 20 Hz straight-road dither into ff and error.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:RealisticVisionSensor",
           ("curv_noise_std", "desired_curvature")),

  # --- Torque Budget & Rate-Limit Hub ---
  EdgeSpec("hub_turnin_phase", "hub_torque_budget", "direct_math", +1,
           "PID output_lataccel maps through plant.inverse(output_lataccel, v_ego) into torque counts.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("output_lataccel", "inverse_command")),
  EdgeSpec("FRICTION_TORQUE", "auto_online_friction", "direct_math", +1,
           "Initial prior for self.friction_torque (held fixed when autotuner is frozen).",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:LatControlTorque",
           ("FRICTION_TORQUE", "friction_torque")),
  EdgeSpec("auto_online_friction", "hub_torque_budget", "direct_math", +1,
           "Scales breakaway friction relay torque: friction_torque * u_max * deadzoned_error.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("friction_torque", "u_max")),
  EdgeSpec("BREAK_STAGE1", "hub_torque_budget", "gating", +1,
           "Sets initial stiction breaker torque boost (fraction of u_max) when wheel stalls.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("BREAK_STAGE1", "break_boost")),
  EdgeSpec("BREAK_DEBOUNCE", "hub_torque_budget", "gating", -1,
           "Longer debounce delays breaker onset, reducing false fires but lengthening stall dwell.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("BREAK_DEBOUNCE", "break_frames")),
  EdgeSpec("TiSteerMax", "hub_torque_budget", "limiter", +1,
           "Sets TI command clip, scales friction relay & breaker counts, and shifts _stock_scale.",
           "opendbc_repo/opendbc/car/mazda/carcontroller.py:CarController",
           ("TI_STEER_MAX",)),
  EdgeSpec("TiSteerDeltaUp", "hub_torque_budget", "limiter", +1,
           "Caps per-tick torque rise; too low clips curve entry lead and stiction breaker ramps.",
           "opendbc_repo/opendbc/car/lateral.py:apply_ti_steer_torque_limits",
           ("TI_STEER_DELTA_UP",)),
  EdgeSpec("TiSteerDeltaDown", "hub_torque_budget", "limiter", +1,
           "Caps per-tick torque release; too low delays unwind on S-curve reversals.",
           "opendbc_repo/opendbc/car/mazda/carcontroller.py:CarController",
           ("TI_STEER_DELTA_DOWN",)),
  EdgeSpec("auto_online_alpha", "hub_torque_budget", "feedback_loop", -1,
           "Higher alpha_ti predicts more lat accel per count -> plant.inverse asks for fewer counts.",
           "opendbc_repo/opendbc/car/mazda/lateral_plant.py:TiLateralPlant",
           ("alpha_ti",)),

  # --- Curve Slowing / Speed Authority Hub ---
  EdgeSpec("TiCurveOn", "hub_speed_authority", "gating", -1,
           "Enabling curve slowing lowers approach v_ego before sharp bends.",
           "openpilot/starpilot/mazda_ti/ti_curve.py:PARAM_ON",
           ("PARAM_ON",)),
  EdgeSpec("LATE_SHED_MPH", "hub_speed_authority", "direct_math", -1,
           "Larger Stage-2 shed allows deeper speed reduction on unremembered curves.",
           "openpilot/starpilot/mazda_ti/ti_curve_plan.py:LATE_SHED_MPH",
           ("LATE_SHED_MPH",)),
  EdgeSpec("hub_speed_authority", "hub_rack_stiction_physics", "regime_modulator", 0,
           "Lower speed lowers corner demand v^2|k| but crossing <45 kph triggers LKAS_BLOCK.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("lkas_blocked", "v_ego_mph")),

  # --- Tire Traction, Hydroplaning & TractionGuard Hub (Hub #6) ---
  EdgeSpec("road_mu", "hub_tire_traction_slip", "regime_modulator", -1,
           "Lower tire-road friction reduces lateral grip ceiling and triggers earlier yaw mismatch.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_road_mu", "road_mu_eff")),
  EdgeSpec("puddle_severity", "hub_tire_traction_slip", "regime_modulator", +1,
           "Deeper puddles increase wheel slip, aligning-torque collapse, and asymmetric puddle-drag pull.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_puddle_severity", "_puddle_events")),
  EdgeSpec("hub_speed_authority", "hub_tire_traction_slip", "regime_modulator", +1,
           "Dynamic hydroplane water-wedge pressure scales with v^2 and activates above MIN_SPEED_MS.",
           "openpilot/starpilot/mazda_ti/traction_guard.py:TractionGuard",
           ("MIN_SPEED_MS", "v_ego")),
  EdgeSpec("EARLY_ONE_THRESH", "hub_tire_traction_slip", "gating", -1,
           "Lower single-wheel slip threshold engages Stage-1 early_slip earlier on puddle hits.",
           "openpilot/starpilot/mazda_ti/traction_guard.py:early_slip_detected",
           ("EARLY_ONE_THRESH",)),
  EdgeSpec("EARLY_YAW_BASE", "hub_tire_traction_slip", "gating", -1,
           "Lower yaw-mismatch threshold engages Stage-1 early_slip earlier on symmetric hydroplaning or pull.",
           "openpilot/starpilot/mazda_ti/traction_guard.py:early_slip_detected",
           ("EARLY_YAW_BASE",)),
  EdgeSpec("TRACTION_INITIAL_DROP_MPH", "hub_tire_traction_slip", "direct_math", +1,
           "Larger Stage-2 initial drop walks speed down further after brief hydroplane detection.",
           "openpilot/starpilot/mazda_ti/traction_guard.py:TractionGuard",
           ("TRACTION_INITIAL_DROP_MPH", "cap_mph")),
  EdgeSpec("hub_tire_traction_slip", "hub_turnin_phase", "gating", -1,
           "Stage-1 slip_inhibit freezes/bleeds pid.i, blocks ADAPTIVE_KP_HI, and suppresses entry_lead.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("slip_inhibit", "ADAPTIVE_KP_HI", "UNWIND_I_BLEED_TAU")),
  EdgeSpec("hub_tire_traction_slip", "hub_torque_budget", "gating", -1,
           "Stage-1 slip_inhibit disables stiction breaker and arms same-direction SLIP_WHIP damping.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("slip_inhibit", "SLIP_WHIP_DAMP_MAX", "SLIP_WHIP_RATE_LO")),
  EdgeSpec("SLIP_WHIP_DAMP_MAX", "hub_torque_budget", "limiter", -1,
           "Attenuates steering command up to SLIP_WHIP_DAMP_MAX when floating front rack whips during slip.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("SLIP_WHIP_DAMP_MAX", "whip_frac")),
  EdgeSpec("SLIP_WHIP_RATE_LO", "hub_torque_budget", "gating", +1,
           "Lower onset rate starts damping rack whip earlier during active slip.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("SLIP_WHIP_RATE_LO", "wheel_rate")),
  EdgeSpec("hub_tire_traction_slip", "hub_rack_stiction_physics", "regime_modulator", -1,
           "Hydroplane float collapses front aligning torque (enabling rack whip) and caps lateral chassis grip.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_rack_la", "road_mu_eff")),
  EdgeSpec("hub_tire_traction_slip", "hub_speed_authority", "feedback_loop", -1,
           "Stage-2 TiTractionCap walks MRCC target down via coast-only taps to reduce subsequent v^2 hydroplaning.",
           "openpilot/starpilot/car/mazda/redneck_cruise.py:MazdaRedneckCruise",
           ("TRACTION_COAST_GAP_MPH", "TRACTION_TAP_CYCLE_S")),
  EdgeSpec("hub_tire_traction_slip", "auto_online_friction", "feedback_loop", 0,
           "slip_inhibit pauses online EPS friction learning so wet float never corrupts dry breakaway prior.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("slip_inhibit", "friction_torque")),
  EdgeSpec("hub_tire_traction_slip", "auto_online_floor", "feedback_loop", 0,
           "slip_inhibit pauses online straight-road angle floor updates during wet slip.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("slip_inhibit", "online_angle_floor_deg")),
  EdgeSpec("hub_tire_traction_slip", "auto_online_alpha", "feedback_loop", 0,
           "slip_inhibit pauses online alpha_ti learning so wet understeer never detunes dry plant gain.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("slip_inhibit", "update_online_alpha")),

  # --- Physical Rack Physics Hub ---
  EdgeSpec("hub_torque_budget", "hub_rack_stiction_physics", "direct_math", +1,
           "Applied TI + stock torque drives Stribeck rack breakaway, lag, and lateral accel.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("u_delayed", "act_la")),
  EdgeSpec("rack_stiction_counts", "hub_rack_stiction_physics", "regime_modulator", -1,
           "Higher static stiction delays wheel motion until torque exceeds breakaway, causing stick-slip.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_rack_stiction_counts",)),
  EdgeSpec("rack_tau_s", "hub_rack_stiction_physics", "regime_modulator", -1,
           "Larger rack lag slows lateral accel response and increases phase lag in curves.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_rack_tau_s",)),
  EdgeSpec("steer_delay_s", "hub_rack_stiction_physics", "regime_modulator", -1,
           "Longer transport delay degrades phase margin and amplifies overshoot/oscillation.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_steer_delay_s",)),
  EdgeSpec("right_gain", "hub_rack_stiction_physics", "regime_modulator", +1,
           "Lower right_gain reduces right-turn authority, increasing saturation and onlineAlpha shift.",
           "openpilot/starpilot/mazda_ti/preflight/world_physics.py:MazdaPhysicalCar",
           ("_right_gain",)),

  # --- Closed-Loop Autotuner Feedback Edges ---
  EdgeSpec("hub_rack_stiction_physics", "auto_online_friction", "feedback_loop", +1,
           "Higher physical breakaway |du_break| adapts onlineFriction upward toward 0.72*|du|/u_max.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("ONLINE_FRIC_TARGET_SCALE", "friction_torque")),
  EdgeSpec("hub_torque_budget", "auto_online_friction", "feedback_loop", -1,
           "Excessive command chatter (>1.8 rev/s) drives onlineFriction back down.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("ONLINE_CHATTER_HI", "friction_torque")),
  EdgeSpec("hub_torque_budget", "auto_online_floor", "feedback_loop", +1,
           "Command chatter > 1.8 rev/s widens onlineAngleFloor to calm straights.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("ONLINE_CHATTER_HI", "online_angle_floor_deg")),
  EdgeSpec("hub_rack_stiction_physics", "auto_online_floor", "feedback_loop", -1,
           "High straight-road stuck fraction (>0.25) with low chatter tightens onlineAngleFloor.",
           "openpilot/selfdrive/controls/lib/latcontrol_torque.py:_update_with_plant",
           ("ONLINE_STUCK_HI", "online_angle_floor_deg")),
  EdgeSpec("hub_rack_stiction_physics", "auto_online_alpha", "feedback_loop", +1,
           "Actual/predicted lateral accel ratio on loaded curves adapts alpha_ti within [0.75, 1.25].",
           "opendbc_repo/opendbc/car/mazda/lateral_plant.py:update_online_alpha",
           ("alpha_ti", "ONLINE_ALPHA_MIN", "ONLINE_ALPHA_MAX")),

  # --- Hubs -> Standardized Outcome Metrics ---
  EdgeSpec("hub_rack_stiction_physics", "metric:straight_y_sd_m", "direct_math", 0,
           "Stick-slip dwell and wander determine straight-road lane-centering standard deviation."),
  EdgeSpec("hub_rack_stiction_physics", "metric:straight_y_p95_p05_m", "direct_math", 0,
           "Stick-slip ping-pong peaks determine 90% straight-road corridor width."),
  EdgeSpec("hub_rack_stiction_physics", "metric:straight_hunt_band_y_rms_m", "direct_math", 0,
           "Stick-slip dwell, deadzone width, and phase lag determine 0.125-0.20 Hz (5-8 s) slow straight hunting."),
  EdgeSpec("hub_rack_stiction_physics", "metric:straight_steer_rate_rms", "direct_math", +1,
           "Higher rim motion amplitude/frequency raises straight steer-rate RMS."),
  EdgeSpec("hub_rack_stiction_physics", "metric:straight_stuck_pct", "direct_math", -1,
           "Stiff stiction or wide deadzone raises stuck dwell fraction."),
  EdgeSpec("hub_torque_budget", "metric:straight_chatter_rev_s", "direct_math", +1,
           "Aggressive gain/friction on noisy straights increases command reversals/s."),
  EdgeSpec("hub_torque_budget", "metric:straight_cmd_hi_hz_rms", "direct_math", +1,
           "Unfiltered 20 Hz steps and high Kp/relay increase step-to-step command RMS."),
  EdgeSpec("hub_rack_stiction_physics", "metric:breakaway_events", "direct_math", 0,
           "Number of stick-then-move transitions observed."),
  EdgeSpec("hub_torque_budget", "metric:breakaway_abs_tq_med", "direct_math", +1,
           "Torque required at rack breakaway."),
  EdgeSpec("hub_torque_budget", "metric:breakaway_abs_tq_p75", "direct_math", +1,
           "Upper-quartile torque required at rack breakaway."),
  EdgeSpec("hub_torque_budget", "metric:breakaway_abs_eff_med", "direct_math", +1,
           "Stock EPS torque share at breakaway."),
  EdgeSpec("hub_rack_stiction_physics", "metric:curve_min_clearance_m", "direct_math", +1,
           "Higher tracking authority and lower speed improve minimum curve lane clearance."),
  EdgeSpec("hub_turnin_phase", "metric:curve_entry_lag_mean", "direct_math", -1,
           "Shorter setpoint delay and higher curve entry lead reduce physical curve-entry lag |des_la - act_la|."),
  EdgeSpec("hub_rack_stiction_physics", "metric:curve_entry_lag_mean", "direct_math", -1,
           "Lower rack lag/stiction and stronger physical response reduce physical curve-entry lag |des_la - act_la|."),
  EdgeSpec("hub_rack_stiction_physics", "metric:curve_track_rmse", "direct_math", -1,
           "Stronger authority and well-matched gain reduce curve lateral-accel tracking RMSE."),
  EdgeSpec("hub_rack_stiction_physics", "metric:iso_lat_jerk_rms_ms3", "direct_math", +1,
           "Torque steps, stiction breakaways, and 0.5-2.0 Hz corrections drive ISO 2631 W_d body lateral jerk."),
  EdgeSpec("hub_turnin_phase", "metric:curve_exit_opposing_p_pct", "direct_math", 0,
           "Stale delayed setpoint or slow integrator bleed drives exit opposing P."),
  EdgeSpec("hub_turnin_phase", "metric:curve_i_peak_abs", "direct_math", +1,
           "Higher PLANT_KI or uncompensated plant gain mismatch increases peak |pid.i|."),
  EdgeSpec("hub_torque_budget", "metric:active_saturated_pct", "limiter", -1,
           "Higher TiSteerMax or lower corner speed reduces steering saturation fraction."),
  EdgeSpec("hub_torque_budget", "metric:rate_limited_pct", "limiter", -1,
           "Tighter TiSteerDeltaUp/Down increases rate-limited ticks."),
  EdgeSpec("hub_torque_budget", "metric:breaker_active_pct", "gating", +1,
           "Lower BREAK_DEBOUNCE or higher rack stiction increases breaker activation."),
  EdgeSpec("auto_online_friction", "metric:online_friction_end", "direct_math", +1,
           "Tracks converged online friction estimate."),
  EdgeSpec("auto_online_friction", "metric:online_friction_delta", "direct_math", +1,
           "Tracks net online friction drift across drive."),
  EdgeSpec("auto_online_floor", "metric:online_floor_end", "direct_math", +1,
           "Tracks converged straight-road angle floor."),
  EdgeSpec("auto_online_alpha", "metric:online_alpha_end", "direct_math", +1,
           "Tracks converged plant gain multiplier."),
  EdgeSpec("hub_speed_authority", "metric:lkas_blocked_pct", "gating", -1,
           "Lower corner/side-street speed increases time below 45/52 kph LKAS_BLOCK."),
  EdgeSpec("hub_speed_authority", "metric:e2e_open_coast_pct", "direct_math", 0,
           "E2E open-road deceleration ripple exposure."),
  EdgeSpec("hub_speed_authority", "metric:s1_active_pct", "gating", -1,
           "Lower speed authority (curve slowing engaged) corresponds to higher Stage-1 road-memory slowing active fraction."),
  EdgeSpec("hub_speed_authority", "metric:s2_active_pct", "gating", -1,
           "Lower speed authority (curve slowing engaged) corresponds to higher Stage-2 forecast slowing active fraction."),
  EdgeSpec("hub_tire_traction_slip", "metric:slip_inhibit_pct", "gating", +1,
           "Active fraction with Stage-1 early-slip steering freeze/whip-damper armed."),
  EdgeSpec("hub_tire_traction_slip", "metric:traction_caution_pct", "gating", +1,
           "Active fraction with Stage-2 coast-only wet-road speed cap active."),
  EdgeSpec("hub_tire_traction_slip", "metric:traction_disengage_pct", "gating", +1,
           "Active fraction with Stage-3 sustained-hydroplane disengage."),
  EdgeSpec("hub_torque_budget", "metric:slip_whip_active_pct", "gating", +1,
           "Active fraction where same-direction steering rack whip exceeded SLIP_WHIP_RATE_LO during slip."),
  EdgeSpec("hub_rack_stiction_physics", "metric:slip_max_wheel_rate_deg_s", "direct_math", +1,
           "Peak steering-wheel whip rate during active slip."),
  EdgeSpec("hub_tire_traction_slip", "metric:slip_max_yaw_err_ms2", "direct_math", +1,
           "Peak steered-vs-IMU lateral acceleration mismatch caused by tire slip or puddle pull."),
  EdgeSpec("hub_rack_stiction_physics", "metric:slip_peak_lat_err_m", "direct_math", +1,
           "Peak lateral lane departure during puddle slip and re-grip recovery."),
)


# Physically unambiguous knob -> metric directional expectations used by `detect_anomalies`
# (avoids spurious sign-flip alarms caused by composing signs through lumped multi-knob hubs).
EXPECTED_KNOB_METRIC_SIGNS: dict[tuple[str, str], int] = {
  ("PLANT_KI", "curve_i_peak_abs"): +1,
  ("FRICTION_TORQUE", "breaker_active_pct"): -1,
  ("TiSteerMax", "active_saturated_pct"): -1,
  ("TiSteerDeltaUp", "rate_limited_pct"): -1,
  ("TiSteerDeltaDown", "rate_limited_pct"): -1,
  ("BREAK_DEBOUNCE", "breaker_active_pct"): -1,
  ("rack_stiction_counts", "straight_stuck_pct"): +1,
  ("rack_stiction_counts", "breakaway_abs_tq_med"): +1,
  ("CURVE_ENTRY_LEAD_S", "curve_i_peak_abs"): -1,
  ("CURVE_ENTRY_LEAD_S", "rate_limited_pct"): +1,
  ("TiCurveOn", "s1_active_pct"): +1,
  ("puddle_severity", "slip_inhibit_pct"): +1,
  ("EARLY_ONE_THRESH", "slip_inhibit_pct"): -1,
  ("SLIP_WHIP_DAMP_MAX", "slip_whip_active_pct"): -1,
}


def build_graph_dict() -> dict[str, Any]:
  """Serialize the canonical structural parameter graph to a plain JSON-safe dict."""
  return {
    "schema_version": 1,
    "nodes": [asdict(n) for n in ALL_NODES],
    "edges": [
      {**asdict(e), "ast_symbols": list(e.ast_symbols)}
      for e in STRUCTURAL_EDGES
    ],
  }


def sweepable_knobs(include_plant: bool = True) -> tuple[NodeSpec, ...]:
  """Return all nodes with a defined override_target and sweep bounds."""
  allowed_kinds = {"knob_param", "knob_const"}
  if include_plant:
    allowed_kinds.add("plant_state")
  return tuple(
    n for n in KNOB_AND_PLANT_NODES
    if n.kind in allowed_kinds and n.override_target and n.sweep_low is not None and n.sweep_high is not None
  )
