"""Unified 100 Hz privacy-safe telemetry metrics shared identically by VirtualCX5World and real rlogs.

Guarantees apples-to-apples sim-vs-real comparison by feeding both simulator tick streams and
recorded `rlog.zst` streams through the exact same `DriveMetricsAccumulator` math.

Sign conventions (matching CONTEXT.md / GLOSSARY.md):
  - `steer_angle_deg`, `steer_rate_deg`, `req_torque`, `applied_torque`, `lkas_effective`: LEFT (+)
  - `des_la`, `setpoint_la`, `act_la`, `roll_rad`, `y_err`, `pid_p`, `pid_i`, `pid_f`: RIGHT (+)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import glob
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from . import bootstrap_starpilot_paths

MPH = 0.44704
GRAVITY = 9.81
CAR_HALF_WIDTH_M = 0.92


@dataclass(frozen=True)
class MetricSpec:
  id: str
  label: str
  category: str  # straight | curve | stiction | autotuner | longitudinal
  unit: str
  preference: str  # lower_is_better | higher_is_better | diagnostic
  description: str


METRIC_SPECS: tuple[MetricSpec, ...] = (
  MetricSpec("straight_y_sd_m", "Straight Lane SD", "straight", "m", "lower_is_better",
             "Standard deviation of lateral offset on straights (>=40 mph, |angle|<3.5 deg)."),
  MetricSpec("straight_y_p95_p05_m", "Straight Lane P95-P05", "straight", "m", "lower_is_better",
             "90% corridor width on straights (>=40 mph, |angle|<3.5 deg)."),
  MetricSpec("straight_steer_rate_rms", "Straight Steer Rate RMS", "straight", "deg/s", "lower_is_better",
             "RMS steering-wheel rate on straights; rises with wobble or chatter."),
  MetricSpec("straight_stuck_pct", "Straight Stuck %", "straight", "%", "lower_is_better",
             "Percent of straight-road ticks with |steer_rate| < 0.5 deg/s (stick-slip dwell)."),
  MetricSpec("straight_chatter_rev_s", "Straight Cmd Reversals", "straight", "rev/s", "lower_is_better",
             "Command direction reversals (>0.015 norm) per second on straights."),
  MetricSpec("straight_cmd_hi_hz_rms", "Straight Cmd Step RMS", "straight", "counts", "lower_is_better",
             "High-frequency step-to-step command jitter RMS on straights."),
  MetricSpec("breakaway_events", "Breakaway Events", "stiction", "count", "diagnostic",
             "Count of clean stick-then-move breakaway transitions (|rate|<0.5 -> >=1.2 deg/s)."),
  MetricSpec("breakaway_abs_tq_med", "Breakaway |Torque| Med", "stiction", "norm", "diagnostic",
             "Median normalized torque magnitude at clean breakaway."),
  MetricSpec("breakaway_abs_tq_p75", "Breakaway |Torque| P75", "stiction", "norm", "diagnostic",
             "75th-percentile normalized torque magnitude at clean breakaway."),
  MetricSpec("breakaway_abs_eff_med", "Breakaway |LKAS_EFF| Med", "stiction", "counts", "diagnostic",
             "Median stock EPS LKAS_EFFECTIVE magnitude at clean breakaway."),
  MetricSpec("curve_min_clearance_m", "Curve Min Clearance", "curve", "m", "higher_is_better",
             "Minimum estimated lane-edge clearance during curves (|des_la|>=0.6 m/s^2)."),
  MetricSpec("curve_entry_lag_mean", "Curve Entry Lag", "curve", "m/s^2", "lower_is_better",
             "Mean |des_la - setpoint_la| in loaded curves (|des_la|>=0.8 m/s^2)."),
  MetricSpec("curve_track_rmse", "Curve Tracking RMSE", "curve", "m/s^2", "lower_is_better",
             "RMSE of (setpoint_la - act_la) in loaded curves (|des_la|>=0.6 m/s^2)."),
  MetricSpec("curve_exit_opposing_p_pct", "Curve Exit Opposing P %", "curve", "%", "lower_is_better",
             "Percent of post-curve exit ticks where P pushes back into the prior bend (exit hang)."),
  MetricSpec("curve_i_peak_abs", "Peak |PID.I|", "curve", "m/s^2", "lower_is_better",
             "99th-percentile absolute steering integrator magnitude in curves."),
  MetricSpec("active_saturated_pct", "Steering Saturated %", "curve", "%", "lower_is_better",
             "Percent of active lateral ticks flagged saturated."),
  MetricSpec("rate_limited_pct", "TI Rate-Limited %", "curve", "%", "diagnostic",
             "Percent of active lateral ticks where applied torque lagged requested torque by >1 count."),
  MetricSpec("breaker_active_pct", "Stiction Breaker Active %", "stiction", "%", "diagnostic",
             "Percent of active lateral ticks with |breakerBoost| > 2 counts."),
  MetricSpec("online_friction_end", "Online Friction End", "autotuner", "norm", "diagnostic",
             "Final online-adapted friction_torque value."),
  MetricSpec("online_friction_delta", "Online Friction Drift", "autotuner", "norm", "diagnostic",
             "Net change in onlineFriction from start to end of drive."),
  MetricSpec("online_floor_end", "Online Angle Floor End", "autotuner", "deg", "diagnostic",
             "Final online-adapted straight-road angle floor (deg)."),
  MetricSpec("online_alpha_end", "Online Alpha End", "autotuner", "ratio", "diagnostic",
             "Final online-adapted TI plant gain multiplier alpha_ti."),
  MetricSpec("lkas_blocked_pct", "LKAS Blocked %", "longitudinal", "%", "diagnostic",
             "Percent of active ticks below the 45/52 kph stock EPS LKAS_BLOCK threshold."),
  MetricSpec("e2e_open_coast_pct", "E2E Open-Road Coast %", "longitudinal", "%", "lower_is_better",
             "Percent of active open-road ticks with tiny negative E2E coast ripple (-0.25..0 m/s^2)."),
  MetricSpec("s1_active_pct", "Curve Slow S1 Active %", "longitudinal", "%", "diagnostic",
             "Percent of active ticks with Stage-1 curve speed ceiling active."),
  MetricSpec("s2_active_pct", "Curve Slow S2 Active %", "longitudinal", "%", "diagnostic",
             "Percent of active ticks with Stage-2 late forecast ceiling active."),
  MetricSpec("slip_inhibit_pct", "Early-Slip Inhibit %", "traction", "%", "diagnostic",
             "Percent of active ticks with Stage-1 TractionGuard early_slip steering freeze active."),
  MetricSpec("traction_caution_pct", "Traction Caution S2 %", "traction", "%", "diagnostic",
             "Percent of active ticks with Stage-2 coast-only wet-road slowdown active."),
  MetricSpec("traction_disengage_pct", "Traction Disengage S3 %", "traction", "%", "lower_is_better",
             "Percent of active/cooldown ticks with Stage-3 sustained-hydroplane disengage."),
  MetricSpec("slip_whip_active_pct", "Slip Rack-Whip Active %", "traction", "%", "lower_is_better",
             "Percent of active ticks with same-direction rack whip (>SLIP_WHIP_RATE_LO) during slip."),
  MetricSpec("slip_max_wheel_rate_deg_s", "Slip Peak Steer Rate", "traction", "deg/s", "lower_is_better",
             "Peak |steeringRateDeg| during active slip (measures hydroplane rack-whip severity)."),
  MetricSpec("slip_max_yaw_err_ms2", "Peak Yaw Mismatch", "traction", "m/s^2", "lower_is_better",
             "Peak |curv*v^2 - yaw_imu*v| steering-vs-IMU yaw mismatch while active."),
  MetricSpec("slip_peak_lat_err_m", "Slip Peak Lane Offset", "traction", "m", "lower_is_better",
             "Peak |y_err| lateral lane departure during slip or Stage-2 wet-road recovery."),
)

METRIC_BY_ID: dict[str, MetricSpec] = {m.id: m for m in METRIC_SPECS}


@dataclass
class TelemetryFrame:
  """Uniform 100 Hz tick snapshot produced identically by sim and rlog adapters."""

  t_s: float
  v_ego: float
  lat_active: bool
  steering_pressed: bool
  steer_angle_deg: float        # LEFT (+)
  steer_rate_deg: float         # LEFT (+)
  req_torque: float             # LEFT (+), normalized [-1, 1]
  applied_torque: float         # LEFT (+), normalized [-1, 1]
  rate_limited_override: bool | None = None
  ti_max: float = 600.0
  lkas_blocked: bool = False
  lkas_effective: float = 0.0   # LEFT (+), counts
  des_la: float = 0.0           # RIGHT (+), m/s^2
  setpoint_la: float = 0.0      # RIGHT (+), m/s^2
  act_la: float = 0.0           # RIGHT (+), m/s^2
  y_err: float | None = None    # RIGHT (+), m (None if lane lines invalid)
  lane_width_m: float | None = None
  clearance_m: float | None = None
  pid_p: float = 0.0            # RIGHT (+)
  pid_i: float = 0.0            # RIGHT (+)
  saturated: bool = False
  breaker_boost: float = 0.0    # RIGHT (+) counts
  online_friction: float | None = None
  online_angle_floor: float | None = None
  online_alpha: float | None = None
  plan_stage: int = 0
  plan_ceil: float | None = None
  v_ego_mph: float = 0.0
  cluster_mph: float = 0.0
  set_mph: float = 0.0
  lead_present: bool = False
  lp_source: str = ""
  a_target: float = 0.0
  slip_inhibit: bool = False
  traction_stage: int = 0
  slip_whip_active: bool = False
  yaw_err: float = 0.0


def _safe_pct(arr: list[float], q: float) -> float | None:
  if not arr:
    return None
  return round(float(np.percentile(np.asarray(arr, dtype=np.float64), q)), 5)


def _safe_rms(arr: list[float]) -> float | None:
  if not arr:
    return None
  a = np.asarray(arr, dtype=np.float64)
  return round(float(np.sqrt(np.mean(a * a))), 5)


class DriveMetricsAccumulator:
  """Single source-of-truth metric engine shared across VirtualCX5World and rlog streams."""

  def __init__(self, dt_nominal: float = 0.01) -> None:
    self.dt_nominal = float(dt_nominal)
    self.active_ticks = 0
    self.sat_ticks = 0
    self.rate_limited_ticks = 0
    self.breaker_active_ticks = 0
    self.lkas_blocked_ticks = 0
    self.e2e_open_coast_ticks = 0
    self.s1_active_ticks = 0
    self.s2_active_ticks = 0
    self.slip_inhibit_ticks = 0
    self.traction_caution_ticks = 0
    self.traction_disengage_ticks = 0
    self.slip_whip_ticks = 0
    self.slip_max_wheel_rate = 0.0
    self.max_yaw_err = 0.0
    self.slip_peak_lat_err = 0.0

    # Straight-road accumulators (>= 18 m/s, |angle| < 3.5 deg, not pressed)
    self.straight_ticks = 0
    self.straight_stuck_ticks = 0
    self.straight_y: list[float] = []
    self.straight_sr: list[float] = []
    self.straight_cmd_steps: list[float] = []
    self.straight_reversals = 0
    self._prev_str_cmd: float | None = None
    self._prev_str_dcmd_sign = 0

    # Breakaway stiction accumulators
    self._stuck_ticks = 0
    self.break_tq: list[float] = []
    self.break_eff: list[float] = []

    # Curve accumulators
    self.curve_clearances: list[float] = []
    self.curve_entry_lags: list[float] = []
    self.curve_track_errs: list[float] = []
    self.curve_abs_i: list[float] = []
    self.exit_window_ticks = 0
    self.exit_opposing_p_ticks = 0
    self._last_curve_dir = 0
    self._last_curve_t = -1e9

    # Autotuner traces
    self.online_fric: list[float] = []
    self.online_floor: list[float] = []
    self.online_alpha: list[float] = []

    # Confounder / regime summaries (privacy-safe)
    self.v_active: list[float] = []
    self.abs_des_la_active: list[float] = []
    self.lane_widths: list[float] = []

  def add(self, f: TelemetryFrame) -> None:
    if f.online_friction is not None and math.isfinite(f.online_friction):
      self.online_fric.append(float(f.online_friction))
    if f.online_angle_floor is not None and math.isfinite(f.online_angle_floor):
      self.online_floor.append(float(f.online_angle_floor))
    if f.online_alpha is not None and math.isfinite(f.online_alpha) and f.online_alpha > 0.1:
      self.online_alpha.append(float(f.online_alpha))

    if f.traction_stage >= 3:
      self.traction_disengage_ticks += 1
      if f.y_err is not None and math.isfinite(f.y_err):
        self.slip_peak_lat_err = max(self.slip_peak_lat_err, abs(float(f.y_err)))
      if math.isfinite(f.yaw_err):
        self.max_yaw_err = max(self.max_yaw_err, abs(float(f.yaw_err)))

    if not f.lat_active:
      self._stuck_ticks = 0
      self._prev_str_cmd = None
      self._prev_str_dcmd_sign = 0
      return

    self.active_ticks += 1
    if math.isfinite(f.yaw_err):
      self.max_yaw_err = max(self.max_yaw_err, abs(float(f.yaw_err)))
    if f.slip_inhibit:
      self.slip_inhibit_ticks += 1
      self.slip_max_wheel_rate = max(self.slip_max_wheel_rate, abs(float(f.steer_rate_deg)))
    if f.traction_stage == 2:
      self.traction_caution_ticks += 1
    if f.slip_whip_active:
      self.slip_whip_ticks += 1
    if (f.slip_inhibit or f.traction_stage >= 2) and f.y_err is not None and math.isfinite(f.y_err):
      self.slip_peak_lat_err = max(self.slip_peak_lat_err, abs(float(f.y_err)))
    self.v_active.append(float(f.v_ego))
    self.abs_des_la_active.append(abs(float(f.des_la)))
    if f.lane_width_m is not None and math.isfinite(f.lane_width_m):
      self.lane_widths.append(float(f.lane_width_m))

    if f.saturated:
      self.sat_ticks += 1
    if f.lkas_blocked:
      self.lkas_blocked_ticks += 1
    if abs(f.breaker_boost) > 2.0:
      self.breaker_active_ticks += 1
    if f.rate_limited_override is not None:
      if f.rate_limited_override:
        self.rate_limited_ticks += 1
    elif abs(f.req_torque - f.applied_torque) * max(f.ti_max, 1.0) > 1.0:
      self.rate_limited_ticks += 1
    if f.plan_ceil is not None:
      if f.plan_stage == 1:
        self.s1_active_ticks += 1
      elif f.plan_stage == 2:
        self.s2_active_ticks += 1
    if (
      not f.lead_present
      and f.plan_ceil is None
      and f.lp_source == "e2e"
      and f.set_mph > f.cluster_mph + 2.0
      and -0.25 < f.a_target < 0.0
    ):
      self.e2e_open_coast_ticks += 1

    # Breakaway detector (mirrors starpilot_drive_check.py)
    if not f.steering_pressed and f.v_ego >= 15.0 and abs(f.steer_angle_deg) < 6.0:
      if abs(f.steer_rate_deg) < 0.5:
        self._stuck_ticks += 1
      else:
        if self._stuck_ticks >= 12 and abs(f.steer_rate_deg) >= 1.5:
          self.break_tq.append(abs(float(f.applied_torque)))
          self.break_eff.append(abs(float(f.lkas_effective)))
        self._stuck_ticks = 0
    else:
      self._stuck_ticks = 0

    # Straight-road window (>= 40 mph, |angle| < 3.5 deg, not pressed)
    if not f.steering_pressed and f.v_ego >= 18.0 and abs(f.steer_angle_deg) < 3.5:
      self.straight_ticks += 1
      self.straight_sr.append(float(f.steer_rate_deg))
      if abs(f.steer_rate_deg) < 0.5:
        self.straight_stuck_ticks += 1
      if f.y_err is not None and math.isfinite(f.y_err):
        self.straight_y.append(float(f.y_err))
      if self._prev_str_cmd is not None:
        dcmd = float(f.applied_torque) - self._prev_str_cmd
        self.straight_cmd_steps.append(dcmd * max(f.ti_max, 1.0))
        if abs(dcmd) > 0.015:
          sgn = 1 if dcmd > 0.0 else -1
          if self._prev_str_dcmd_sign != 0 and sgn == -self._prev_str_dcmd_sign:
            self.straight_reversals += 1
          self._prev_str_dcmd_sign = sgn
      self._prev_str_cmd = float(f.applied_torque)
    else:
      self._prev_str_cmd = None
      self._prev_str_dcmd_sign = 0

    # Curve tracking & exit unwind window
    if not f.steering_pressed and abs(f.des_la) >= 0.6:
      self.curve_track_errs.append(float(f.setpoint_la) - float(f.act_la))
      self.curve_abs_i.append(abs(float(f.pid_i)))
      clr = f.clearance_m
      if clr is None and f.y_err is not None and f.lane_width_m is not None:
        clr = 0.5 * float(f.lane_width_m) - abs(float(f.y_err)) - CAR_HALF_WIDTH_M
      if clr is not None and math.isfinite(clr):
        self.curve_clearances.append(float(clr))

    if abs(f.des_la) >= 0.8:
      self.curve_entry_lags.append(abs(float(f.des_la) - float(f.setpoint_la)))
      self._last_curve_dir = 1 if f.des_la > 0.0 else -1
      self._last_curve_t = float(f.t_s)
    elif self._last_curve_dir != 0 and 0.0 <= (float(f.t_s) - self._last_curve_t) <= 2.5:
      self.exit_window_ticks += 1
      if (
        f.des_la * self._last_curve_dir < -0.05
        and f.setpoint_la * self._last_curve_dir > 0.02
        and f.pid_p * self._last_curve_dir > 0.05
      ):
        self.exit_opposing_p_ticks += 1

  def finalize(self) -> dict[str, Any]:
    n_act = max(1, self.active_ticks)
    n_str = max(1, self.straight_ticks)
    str_dur_s = max(self.straight_ticks * self.dt_nominal, 1e-6)

    y_arr = np.asarray(self.straight_y, dtype=np.float64) if self.straight_y else np.array([], dtype=np.float64)
    metrics: dict[str, float | None] = {
      "straight_y_sd_m": round(float(np.std(y_arr)), 5) if y_arr.size >= 10 else None,
      "straight_y_p95_p05_m": round(float(np.percentile(y_arr, 95) - np.percentile(y_arr, 5)), 5) if y_arr.size >= 10 else None,
      "straight_steer_rate_rms": _safe_rms(self.straight_sr) if self.straight_ticks >= 10 else None,
      "straight_stuck_pct": round(100.0 * self.straight_stuck_ticks / n_str, 4) if self.straight_ticks >= 10 else None,
      "straight_chatter_rev_s": round(float(self.straight_reversals) / str_dur_s, 5) if self.straight_ticks >= 10 else None,
      "straight_cmd_hi_hz_rms": _safe_rms(self.straight_cmd_steps) if len(self.straight_cmd_steps) >= 10 else None,
      "breakaway_events": float(len(self.break_tq)),
      "breakaway_abs_tq_med": _safe_pct(self.break_tq, 50),
      "breakaway_abs_tq_p75": _safe_pct(self.break_tq, 75),
      "breakaway_abs_eff_med": _safe_pct(self.break_eff, 50),
      "curve_min_clearance_m": round(float(min(self.curve_clearances)), 5) if self.curve_clearances else None,
      "curve_entry_lag_mean": round(float(np.mean(self.curve_entry_lags)), 5) if self.curve_entry_lags else None,
      "curve_track_rmse": _safe_rms(self.curve_track_errs) if self.curve_track_errs else None,
      "curve_exit_opposing_p_pct": (
        round(100.0 * self.exit_opposing_p_ticks / self.exit_window_ticks, 4)
        if self.exit_window_ticks >= 10 else 0.0
      ),
      "curve_i_peak_abs": _safe_pct(self.curve_abs_i, 99),
      "active_saturated_pct": round(100.0 * self.sat_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "rate_limited_pct": round(100.0 * self.rate_limited_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "breaker_active_pct": round(100.0 * self.breaker_active_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "online_friction_end": round(self.online_fric[-1], 5) if self.online_fric else None,
      "online_friction_delta": round(self.online_fric[-1] - self.online_fric[0], 5) if len(self.online_fric) >= 2 else None,
      "online_floor_end": round(self.online_floor[-1], 5) if self.online_floor else None,
      "online_alpha_end": round(self.online_alpha[-1], 5) if self.online_alpha else None,
      "lkas_blocked_pct": round(100.0 * self.lkas_blocked_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "e2e_open_coast_pct": round(100.0 * self.e2e_open_coast_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "s1_active_pct": round(100.0 * self.s1_active_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "s2_active_pct": round(100.0 * self.s2_active_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "slip_inhibit_pct": round(100.0 * self.slip_inhibit_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "traction_caution_pct": round(100.0 * self.traction_caution_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "traction_disengage_pct": (
        round(100.0 * self.traction_disengage_ticks / max(1, self.active_ticks + self.traction_disengage_ticks), 4)
        if (self.active_ticks + self.traction_disengage_ticks) > 0 else None
      ),
      "slip_whip_active_pct": round(100.0 * self.slip_whip_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "slip_max_wheel_rate_deg_s": round(self.slip_max_wheel_rate, 3) if self.active_ticks > 0 else None,
      "slip_max_yaw_err_ms2": round(self.max_yaw_err, 4) if self.active_ticks > 0 else None,
      "slip_peak_lat_err_m": round(self.slip_peak_lat_err, 4) if self.active_ticks > 0 else None,
    }
    exposure = {
      "active_ticks": self.active_ticks,
      "straight_ticks": self.straight_ticks,
      "curve_ticks": len(self.curve_track_errs),
      "exit_window_ticks": self.exit_window_ticks,
      "mean_v_ego_ms": round(float(np.mean(self.v_active)), 3) if self.v_active else None,
      "p90_abs_des_la": _safe_pct(self.abs_des_la_active, 90),
      "mean_lane_width_m": round(float(np.mean(self.lane_widths)), 3) if self.lane_widths else None,
    }
    return {"metrics": metrics, "exposure": exposure}


def frame_from_world_tick(tick: Mapping[str, Any]) -> TelemetryFrame:
  """Convert a `VirtualCX5World` `tick_observer` dict into a canonical `TelemetryFrame`."""
  return TelemetryFrame(
    t_s=float(tick["t_s"]),
    v_ego=float(tick["v_ego"]),
    lat_active=bool(tick["lat_active"]),
    steering_pressed=bool(tick["steering_pressed"]),
    steer_angle_deg=float(tick["steer_angle_deg"]),
    steer_rate_deg=float(tick["steer_rate_deg"]),
    req_torque=float(tick["req_torque"]),
    applied_torque=float(tick["applied_torque"]),
    ti_max=float(tick.get("ti_max", 600.0)),
    lkas_blocked=bool(tick.get("lkas_blocked", False)),
    lkas_effective=float(tick.get("lkas_effective", 0.0)),
    des_la=float(tick.get("des_la", 0.0)),
    setpoint_la=float(tick.get("setpoint_la", 0.0)),
    act_la=float(tick.get("act_la", 0.0)),
    y_err=float(tick["y_err"]) if tick.get("y_err") is not None else None,
    lane_width_m=float(tick["lane_width_m"]) if tick.get("lane_width_m") is not None else None,
    clearance_m=float(tick["clearance_m"]) if tick.get("clearance_m") is not None else None,
    pid_p=float(tick.get("pid_p", 0.0)),
    pid_i=float(tick.get("pid_i", 0.0)),
    saturated=bool(tick.get("saturated", False)),
    breaker_boost=float(tick.get("breaker_boost", 0.0)),
    online_friction=tick.get("online_friction"),
    online_angle_floor=tick.get("online_angle_floor"),
    online_alpha=tick.get("online_alpha"),
    plan_stage=int(tick.get("plan_stage", 0)),
    plan_ceil=tick.get("plan_ceil"),
    v_ego_mph=float(tick.get("v_ego_mph", float(tick["v_ego"]) / MPH)),
    cluster_mph=float(tick.get("cluster_mph", 0.0)),
    set_mph=float(tick.get("set_mph", 0.0)),
    lead_present=bool(tick.get("lead_present", False)),
    lp_source=str(tick.get("lp_source", "")),
    a_target=float(tick.get("a_target", 0.0)),
    slip_inhibit=bool(tick.get("slip_inhibit", False)),
    traction_stage=int(tick.get("traction_stage", 0)),
    slip_whip_active=bool(tick.get("slip_whip_active", False)),
    yaw_err=float(tick.get("yaw_err", 0.0)),
  )


def metrics_from_world_ticks(ticks: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
  """Compute canonical metrics from a `VirtualCX5World` tick_observer list."""
  acc = DriveMetricsAccumulator(dt_nominal=0.01)
  for tick in ticks:
    acc.add(frame_from_world_tick(tick))
  return acc.finalize()


def expand_rlog_inputs(patterns: Iterable[str | Path]) -> list[Path]:
  """Expand files, globs, or directories to numerically sorted unique `rlog.zst` (fallback `qlog.zst`) paths."""
  def _seg_sort_key(path: Path) -> tuple[str, int, str]:
    parent_name = path.parent.name
    if "--" in parent_name:
      prefix, tail = parent_name.rsplit("--", 1)
      if tail.isdigit():
        return (prefix, int(tail), str(path))
    return (parent_name, -1, str(path))

  out: list[Path] = []
  for raw in patterns:
    p = Path(raw)
    if p.is_dir():
      rlogs = sorted(p.rglob("rlog.zst"), key=_seg_sort_key)
      qlogs = sorted(p.rglob("qlog.zst"), key=_seg_sort_key)
      out.extend(rlogs if rlogs else qlogs)
    elif p.is_file():
      out.append(p)
    else:
      out.extend(sorted((Path(m) for m in glob.glob(str(raw))), key=_seg_sort_key))
  seen: set[Path] = set()
  uniq: list[Path] = []
  for item in out:
    if item not in seen and item.is_file():
      seen.add(item)
      uniq.append(item)
  return uniq


def metrics_from_event_stream(events: Iterable[Any]) -> dict[str, Any]:
  """Compute canonical metrics from an iterable of capnp `log.Event` (or duck-typed mock) objects.

  Separated from file I/O so unit tests can verify exact numerical equivalence between simulator
  streams and rlog event streams without requiring binary fixtures.
  """
  acc = DriveMetricsAccumulator(dt_nominal=0.01)
  git_commit = ""
  git_branch = ""
  active_model = ""
  init_params: dict[str, str] = {}

  t0_ns: int | None = None
  lat = False
  req_tq = 0.0
  app_tq = 0.0
  has_app_tq = False
  req_hist: deque[tuple[int, float]] = deque(maxlen=4)
  co_rate_limited: bool | None = None
  ti_max = 600.0
  lkas_blocked = False
  lkas_eff = 0.0
  des_curv = 0.0
  setpoint_la = 0.0
  act_la = 0.0
  pid_p = 0.0
  pid_i = 0.0
  saturated = False
  breaker_boost = 0.0
  online_fric: float | None = None
  online_floor: float | None = None
  online_alpha: float | None = None
  last_y_err: float | None = None
  last_lane_w: float | None = None
  last_lead = False
  last_lp_source = ""
  last_a_target = 0.0
  last_plan_stage = 0
  last_plan_ceil: float | None = None

  # Optional StarPilot TractionGuard + CAN WHEEL_SPEEDS fallback (pre-c4461b50 rlogs like 00000026)
  t_guard = None
  vm_guard = None
  can_ws_parser = None
  ws_scale = (1.0 / 3.6)
  slip_whip_lo = 15.0
  try:
    from opendbc.can import CANParser
    from opendbc.car.common.conversions import Conversions as CV
    from opendbc.car.vehicle_model import VehicleModel
    from openpilot.selfdrive.controls.lib import latcontrol_torque as lac_mod
    from openpilot.starpilot.mazda_ti.preflight.virtual_cx5 import build_mazda_cx5_ti_cp
    from openpilot.starpilot.mazda_ti.traction_guard import TractionGuard
    cp_tg = build_mazda_cx5_ti_cp().as_reader()
    vm_guard = VehicleModel(cp_tg)
    t_guard = TractionGuard()
    ws_scale = float(CV.KPH_TO_MS * cp_tg.wheelSpeedFactor)
    slip_whip_lo = float(getattr(lac_mod, "SLIP_WHIP_RATE_LO", 15.0))
    can_ws_parser = CANParser("mazda_2017", [("WHEEL_SPEEDS", 50), ("TRACTION", 50), ("ENGINE_DATA", 100)], 0)
  except Exception:
    pass

  can_ws = (0.0, 0.0, 0.0, 0.0)
  can_esp = False
  yaw_imu = 0.0
  imu_ok = False
  vp_ao = 0.0
  vp_roll = 0.0
  vp_ok = False

  allow_params = {
    "SteerKP", "TiSteerMax", "TiSteerDeltaUp", "TiSteerDeltaDown",
    "TiSteerDeltaUpKnee", "TiSteerDeltaUpHigh", "TiCurveOn",
    "RedneckCruise", "CurveSpeedController", "SpeedLimitController",
    "SoftwareCruiseE2E", "AlwaysOnLateral",
  }

  for ev in events:
    try:
      w = ev.which()
    except Exception:
      continue

    t_ns = int(getattr(ev, "logMonoTime", 0) or 0)
    if t0_ns is None and t_ns > 0:
      t0_ns = t_ns
    t_s = ((t_ns - t0_ns) * 1e-9) if (t0_ns is not None and t_ns >= t0_ns) else 0.0

    if w == "initData":
      if not git_commit:
        git_commit = str(getattr(ev.initData, "gitCommit", ""))[:10]
        git_branch = str(getattr(ev.initData, "gitBranch", ""))
      try:
        for entry in ev.initData.params.entries:
          k = str(entry.key)
          if k in allow_params:
            val = entry.value.decode("utf-8", "replace").strip() if isinstance(entry.value, (bytes, bytearray)) else str(entry.value).strip()
            init_params[k] = val
            if k == "TiSteerMax":
              try:
                ti_max = float(val)
              except ValueError:
                pass
      except Exception:
        pass

    elif w == "can" and can_ws_parser is not None:
      try:
        frames = [(m.address, bytes(m.dat), m.src) for m in ev.can if m.src == 0]
        if frames:
          can_ws_parser.update([(t_ns, frames)])
          ws_d = can_ws_parser.vl["WHEEL_SPEEDS"]
          can_ws = (
            float(ws_d["FL"]) * ws_scale,
            float(ws_d["FR"]) * ws_scale,
            float(ws_d["RL"]) * ws_scale,
            float(ws_d["RR"]) * ws_scale,
          )
          spd_kph = float(can_ws_parser.vl["ENGINE_DATA"]["SPEED"])
          if can_ws_parser.ts_nanos["TRACTION"]["DSC_OFF"] > 0:
            tr_d = can_ws_parser.vl["TRACTION"]
            can_esp = bool(spd_kph > 5.0 and (tr_d["TCS_DCS_MALFUNCTION"] != 0 or tr_d["ABS_MALFUNCTION"] != 0))
      except Exception:
        pass

    elif w == "deviceMotion":
      try:
        dm = ev.deviceMotion
        av = dm.angularVelocityDevice
        if dm.sensorsOK and av.valid:
          yaw_imu = float(av.z)
          imu_ok = True
        else:
          imu_ok = False
      except Exception:
        pass

    elif w in ("vehicleParameters", "liveParameters"):
      try:
        vp_obj = getattr(ev, w)
        vp_ao = float(getattr(vp_obj, "angleOffsetDeg", 0.0))
        vp_roll = float(getattr(vp_obj, "roll", 0.0))
        vp_ok = bool(getattr(vp_obj, "valid", False))
        if vm_guard is not None:
          sf_v = max(float(getattr(vp_obj, "stiffnessFactor", 1.0) or 1.0), 0.1)
          sr_v = float(getattr(vp_obj, "steerRatio", 15.5) or 15.5)
          if sr_v > 5.0:
            vm_guard.update_params(sf_v, sr_v)
      except Exception:
        pass

    elif w == "carControl":
      lat = bool(ev.carControl.latActive)
      req_tq = float(ev.carControl.actuators.torque)
      req_hist.append((t_ns, req_tq))
      if not has_app_tq:
        app_tq = req_tq

    elif w == "carOutput":
      try:
        app_tq = float(ev.carOutput.actuatorsOutput.torque)
        has_app_tq = True
        # Align async controlsd -> card IPC lag (0..2 ticks, <=30 ms) so 1-frame phase offset
        # is never miscounted as TI rate limiting.
        app_cts = int(round(app_tq * max(ti_max, 1.0)))
        diffs = [
          abs(int(round(r_val * max(ti_max, 1.0))) - app_cts)
          for cc_t, r_val in req_hist
          if (t_ns == 0 or cc_t == 0 or (-2_000_000 <= (t_ns - cc_t) <= 30_000_000))
        ]
        if diffs:
          co_rate_limited = min(diffs) > 1
        else:
          co_rate_limited = abs(int(round(req_tq * max(ti_max, 1.0))) - app_cts) > 1
      except Exception:
        pass

    elif w == "controlsState":
      try:
        cs_st = ev.controlsState
        dc = float(getattr(cs_st, "desiredCurvature", float("nan")))
        if math.isfinite(dc):
          des_curv = dc
        ls = cs_st.lateralControlState
        if ls.which() == "torqueState":
          ts = ls.torqueState
          saturated = bool(ts.saturated)
          pid_p = float(ts.p)
          pid_i = float(ts.i)
          setpoint_la = float(ts.desiredLateralAccel)
          act_la = float(ts.actualLateralAccel)
      except Exception:
        pass

    elif w == "starpilotCarState":
      mt = getattr(ev.starpilotCarState, "mazdaTi", None)
      if mt is not None:
        lkas_blocked = bool(getattr(mt, "lkasBlocked", False))
        lkas_eff = float(getattr(mt, "lkasEffective", 0.0) or 0.0)

    elif w == "starpilotLateralState":
      mp = getattr(ev.starpilotLateralState, "mazdaPlant", None)
      if mp is not None and int(getattr(mp, "version", 0) or 0) > 0:
        oa = float(getattr(mp, "onlineAlpha", 0.0) or 0.0)
        if math.isfinite(oa) and oa > 0.1:
          online_alpha = oa
        bb = float(getattr(mp, "breakerBoost", 0.0) or 0.0)
        if math.isfinite(bb):
          breaker_boost = bb
        tm = float(getattr(mp, "tiMax", 0.0) or 0.0)
        if math.isfinite(tm) and tm >= 100.0:
          ti_max = tm

    elif w == "modelV2":
      m = ev.modelV2
      try:
        probs = m.laneLineProbs
        if len(probs) >= 3 and float(probs[1]) > 0.5 and float(probs[2]) > 0.5:
          ly = float(m.laneLines[1].y[0])
          ry = float(m.laneLines[2].y[0])
          if math.isfinite(ly) and math.isfinite(ry) and (ry - ly) > 1.8:
            # In openpilot device frame, laneLines[1..2].y is RIGHT-positive.
            # Center of lane is (ly + ry) / 2; car drift RIGHT of lane center is -(ly + ry) / 2.
            last_y_err = -0.5 * (ly + ry)
            last_lane_w = ry - ly
          else:
            last_y_err = None
            last_lane_w = None
        else:
          last_y_err = None
          last_lane_w = None
      except Exception:
        last_y_err = None
        last_lane_w = None

    elif w == "radarState":
      try:
        last_lead = bool(ev.radarState.leadOne.status)
      except Exception:
        last_lead = False

    elif w == "longitudinalPlan":
      try:
        last_lp_source = str(ev.longitudinalPlan.longitudinalPlanSource)
        last_a_target = float(ev.longitudinalPlan.aTarget)
      except Exception:
        pass

    elif w == "logMessage":
      raw_msg = str(getattr(ev, "logMessage", ""))
      if "ti_curve_plan" in raw_msg or "mazda_ti_online" in raw_msg or "onlineFriction" in raw_msg:
        try:
          obj = json.loads(raw_msg)
          ctx = obj.get("msg") if isinstance(obj.get("msg"), dict) else obj
          if isinstance(ctx, dict):
            if ctx.get("event") == "ti_curve_plan":
              if not active_model and ctx.get("mdl"):
                active_model = str(ctx.get("mdl") or "")
              if ctx.get("kind") == "decision":
                last_plan_ceil = float(ctx["ceil"]) if ctx.get("ceil") is not None else None
                last_plan_stage = int(ctx.get("stage", 0) or 0)
            if "onlineFriction" in ctx:
              online_fric = float(ctx["onlineFriction"])
            if "onlineAngleFloor" in ctx:
              online_floor = float(ctx["onlineAngleFloor"])
            if "onlineAlpha" in ctx:
              online_alpha = float(ctx["onlineAlpha"])
        except Exception:
          pass

    elif w == "carState":
      cs = ev.carState
      v = float(cs.vEgo)
      sd = float(cs.steeringAngleDeg)
      sr = float(cs.steeringRateDeg)
      sp = bool(cs.steeringPressed)
      cluster_ms = 0.0
      set_ms = 0.0
      try:
        if cs.cruiseState.enabled:
          cluster_ms = float(cs.cruiseState.speedCluster or cs.cruiseState.speed)
          set_ms = float(cs.vCruise) / 3.6 if float(cs.vCruise) > 0.5 else cluster_ms
      except Exception:
        pass
      des_la = des_curv * (v ** 2)
      clr = (
        (0.5 * last_lane_w - abs(last_y_err) - CAR_HALF_WIDTH_M)
        if (last_y_err is not None and last_lane_w is not None)
        else None
      )
      slip_inh = False
      tr_stage = 0
      slip_whip = False
      yaw_err_val = 0.0
      if t_guard is not None and vm_guard is not None:
        ws_obj = getattr(cs, "wheelSpeeds", None)
        if ws_obj is not None and float(getattr(ws_obj, "fl", 0.0)) > 1.0:
          w_fl, w_fr, w_rl, w_rr = float(ws_obj.fl), float(ws_obj.fr), float(ws_obj.rl), float(ws_obj.rr)
        else:
          w_fl, w_fr, w_rl, w_rr = can_ws
        esp_now = bool(getattr(cs, "espActive", False) or can_esp)
        brk_now = bool(getattr(cs, "brakePressed", False))
        if w_fl > 1.0 or imu_ok or esp_now:
          curv_cur = -float(vm_guard.calc_curvature(math.radians(sd - vp_ao), max(v, 0.1), vp_roll))
          trig_s3 = bool(t_guard.update(
            active=lat,
            esp_active=esp_now,
            v_ego=v,
            brake_pressed=brk_now,
            steer_rate_deg=sr,
            fl=w_fl,
            fr=w_fr,
            rl=w_rl,
            rr=w_rr,
            current_curvature=curv_cur,
            yaw_imu=yaw_imu,
            imu_ok=imu_ok,
            params_valid=vp_ok,
            cluster_mph=cluster_ms / MPH if cluster_ms > 1.0 else (v / MPH),
          ))
          slip_inh = bool(t_guard.early_slip)
          tr_stage = 3 if trig_s3 else (2 if t_guard.caution_active else (1 if slip_inh else 0))
          yaw_err_val = float(t_guard.yaw_err)
          slip_whip = bool(lat and slip_inh and abs(sr) > slip_whip_lo and (req_tq * sr > 0.0))
      acc.add(TelemetryFrame(
        t_s=t_s,
        v_ego=v,
        lat_active=lat,
        steering_pressed=sp,
        steer_angle_deg=sd,
        steer_rate_deg=sr,
        req_torque=req_tq,
        applied_torque=app_tq if has_app_tq else req_tq,
        rate_limited_override=co_rate_limited if has_app_tq else None,
        ti_max=ti_max,
        lkas_blocked=lkas_blocked,
        lkas_effective=lkas_eff,
        des_la=des_la,
        setpoint_la=setpoint_la,
        act_la=act_la,
        y_err=last_y_err,
        lane_width_m=last_lane_w,
        clearance_m=clr,
        pid_p=pid_p,
        pid_i=pid_i,
        saturated=saturated,
        breaker_boost=breaker_boost,
        online_friction=online_fric,
        online_angle_floor=online_floor,
        online_alpha=online_alpha,
        plan_stage=last_plan_stage,
        plan_ceil=last_plan_ceil,
        v_ego_mph=v / MPH,
        cluster_mph=cluster_ms / MPH,
        set_mph=set_ms / MPH,
        lead_present=last_lead,
        lp_source=last_lp_source,
        a_target=last_a_target,
        slip_inhibit=slip_inh,
        traction_stage=tr_stage,
        slip_whip_active=slip_whip,
        yaw_err=yaw_err_val,
      ))

  out = acc.finalize()
  out["meta"] = {
    "git_commit": git_commit,
    "git_branch": git_branch,
    "driving_model": active_model or "(not logged)",
    "params": init_params,
  }
  return out


def metrics_from_rlogs(rlog_paths: Iterable[str | Path], starpilot_root: str | Path | None = None) -> dict[str, Any]:
  """Read one or more `rlog.zst` / `qlog.zst` segments and compute canonical privacy-safe metrics."""
  bootstrap_starpilot_paths(starpilot_root)
  import zstandard as zstd
  from openpilot.cereal import log

  paths = expand_rlog_inputs(rlog_paths)
  dctx = zstd.ZstdDecompressor()

  def _iter_events():
    for path in paths:
      with path.open("rb") as fh:
        raw = dctx.stream_reader(fh).read() if path.suffix == ".zst" else fh.read()
      for ev in log.Event.read_multiple_bytes(raw):
        yield ev

  res = metrics_from_event_stream(_iter_events())
  res["meta"]["segment_count"] = len(paths)
  return res
