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
import struct
from typing import Any, Iterable, Iterator, Mapping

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
  MetricSpec("straight_hunt_band_y_rms_m", "Straight Hunt-Band Y RMS", "straight", "m", "lower_is_better",
             "Straight-road lane-center y_err RMS in the 0.125-0.20 Hz (5-8 s) slow hunting band (runs >=10 s)."),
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
             "Mean physical curve-entry tracking lag |des_la - act_la| during turn-in (|des_la|>=0.40, |des_la|>|act_la|)."),
  MetricSpec("curve_track_rmse", "Curve Tracking RMSE", "curve", "m/s^2", "lower_is_better",
             "RMSE of (setpoint_la - act_la) in loaded curves (|des_la|>=0.6 m/s^2)."),
  MetricSpec("iso_lat_jerk_rms_ms3", "ISO W_d Lat Jerk RMS", "curve", "m/s^3", "lower_is_better",
             "ISO 2631 W_d (0.5-2.0 Hz) body lateral jerk RMS from tau=0.15 s smoothed act_la (20 Hz central diff)."),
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

METRIC_NOISE_FLOORS: dict[str, float] = {
  "straight_y_sd_m": 0.015,
  "straight_y_p95_p05_m": 0.04,
  "straight_hunt_band_y_rms_m": 0.01,
  "straight_steer_rate_rms": 0.08,
  "straight_stuck_pct": 1.5,
  "straight_chatter_rev_s": 0.05,
  "straight_cmd_hi_hz_rms": 0.5,
  "breakaway_events": 1.5,
  "breakaway_abs_tq_med": 0.008,
  "breakaway_abs_tq_p75": 0.01,
  "breakaway_abs_eff_med": 4.0,
  "curve_min_clearance_m": 0.03,
  "curve_entry_lag_mean": 0.02,
  "curve_track_rmse": 0.02,
  "iso_lat_jerk_rms_ms3": 0.05,
  "curve_exit_opposing_p_pct": 0.5,
  "curve_i_peak_abs": 0.02,
  "active_saturated_pct": 0.5,
  "rate_limited_pct": 0.5,
  "breaker_active_pct": 0.3,
  "online_friction_end": 0.004,
  "online_friction_delta": 0.004,
  "online_floor_end": 0.015,
  "online_alpha_end": 0.01,
  "lkas_blocked_pct": 0.5,
  "e2e_open_coast_pct": 0.5,
  "s1_active_pct": 0.5,
  "s2_active_pct": 0.5,
  "slip_inhibit_pct": 0.15,
  "traction_caution_pct": 0.5,
  "traction_disengage_pct": 0.2,
  "slip_whip_active_pct": 0.1,
  "slip_max_wheel_rate_deg_s": 3.0,
  "slip_max_yaw_err_ms2": 0.10,
  "slip_peak_lat_err_m": 0.05,
}


def metric_noise_floor(metric_id: str, base_val: float | None = None) -> float:
  """Minimum meaningful delta threshold per metric so tiny numerical noise isn't scored as a sign flip."""
  floor = METRIC_NOISE_FLOORS.get(metric_id, 0.02)
  if base_val is not None and math.isfinite(base_val):
    floor = max(floor, 0.03 * abs(float(base_val)))
  return floor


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
  dt_s: float = 0.01


TickFrame = TelemetryFrame


def _safe_pct(arr: list[float], q: float) -> float | None:
  if not arr:
    return None
  return round(float(np.percentile(np.asarray(arr, dtype=np.float64), q)), 5)


def _safe_rms(arr: list[float]) -> float | None:
  if not arr:
    return None
  a = np.asarray(arr, dtype=np.float64)
  return round(float(np.sqrt(np.mean(a * a))), 5)


def _band_rms_rfft(
  runs: Iterable[tuple[np.ndarray, float]],
  f_lo: float,
  f_hi: float,
  *,
  min_dur_s: float,
) -> float | None:
  """Duration-weighted band-limited RMS over contiguous runs via Hann-windowed numpy rfft (exact Parseval)."""
  weighted_ms = 0.0
  total_dur = 0.0
  for arr, dur_s in runs:
    n = int(arr.size)
    if n < 8 or not math.isfinite(dur_s) or dur_s < (min_dur_s - 1e-6):
      continue
    dt = dur_s / float(n)
    if dt <= 0.0 or not math.isfinite(dt):
      continue
    x = arr - float(np.mean(arr))
    w = np.hanning(n)
    w2_sum = float(np.dot(w, w))
    if w2_sum <= 1e-12:
      continue
    xw = x * w
    # Zero-pad so frequency spacing df <= 0.01 Hz while preserving exact Parseval normalization
    target_n = max(n, int(math.ceil(1.0 / max(0.01 * dt, 1e-6))))
    n_fft = 1 << (target_n - 1).bit_length()
    spec = np.fft.rfft(xw, n=n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=dt)
    pwr = (spec.real * spec.real) + (spec.imag * spec.imag)
    weights = np.full(pwr.size, 2.0, dtype=np.float64)
    weights[0] = 1.0
    if n_fft % 2 == 0 and weights.size > 1:
      weights[-1] = 1.0
    mask = (freqs >= (f_lo - 1e-12)) & (freqs <= (f_hi + 1e-12))
    if not np.any(mask):
      continue
    band_ms = float(np.sum(weights[mask] * pwr[mask])) / (float(n_fft) * w2_sum)
    weighted_ms += dur_s * max(0.0, band_ms)
    total_dur += dur_s
  if total_dur <= 0.0:
    return None
  return round(float(math.sqrt(max(0.0, weighted_ms / total_dur))), 5)


def _central_diff_jerk_run(samples: list[tuple[float, float]]) -> tuple[np.ndarray, float] | None:
  """Compute 20 Hz central-difference lateral jerk array & effective duration from `(t_s, la_filt)` samples."""
  m = len(samples)
  if m < 5:
    return None
  span_s = float(samples[-1][0] - samples[0][0])
  if not math.isfinite(span_s) or span_s <= 0.0:
    return None
  jerks = np.empty(m - 2, dtype=np.float64)
  for i in range(1, m - 1):
    dt2 = float(samples[i + 1][0] - samples[i - 1][0])
    jerks[i - 1] = ((float(samples[i + 1][1]) - float(samples[i - 1][1])) / dt2) if dt2 > 1e-6 else 0.0
  dt_avg = span_s / float(m - 1)
  return (jerks, float(m - 2) * dt_avg)


class DriveMetricsAccumulator:
  """Single source-of-truth metric engine shared across VirtualCX5World and rlog streams."""

  def __init__(self, dt_nominal: float = 0.01) -> None:
    self.dt_nominal = float(dt_nominal)
    self.active_ticks = 0
    self.active_dur_s = 0.0
    self.active_or_s3_ticks = 0
    self.open_road_ticks = 0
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
    self.straight_dur_s = 0.0
    self.straight_stuck_ticks = 0
    self.straight_y: list[float] = []
    self._cur_str_y: list[float] = []
    self._cur_str_dur_s: float = 0.0
    self.straight_y_runs: list[tuple[np.ndarray, float]] = []
    self.straight_sr: list[float] = []
    self.straight_cmd_steps: list[float] = []
    self.straight_reversals = 0
    self._prev_str_cmd: float | None = None
    self._prev_str_dcmd_sign = 0

    # ISO 2631 W_d (0.5-2.0 Hz) lateral jerk accumulators (tau=0.15 s LPF + 20 Hz central diff)
    self._iso_la_filt: float | None = None
    self._iso_t_s: float = 0.0
    self._iso_elapsed_s: float = 0.0
    self._cur_iso_samples: list[tuple[float, float]] = []
    self.iso_jerk_runs: list[tuple[np.ndarray, float]] = []

    # Breakaway stiction accumulators
    self._stuck_dwell_s = 0.0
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
    self._exit_timer_s = 0.0

    # Autotuner traces
    self.online_fric: list[float] = []
    self.online_floor: list[float] = []
    self.online_alpha: list[float] = []

    # Confounder / regime summaries (privacy-safe)
    self.v_active: list[float] = []
    self.abs_des_la_active: list[float] = []
    self.lane_widths: list[float] = []

  def _flush_straight_y_run(self) -> None:
    if self._cur_str_dur_s >= (10.0 - 1e-6) and len(self._cur_str_y) >= 20:
      self.straight_y_runs.append((np.asarray(self._cur_str_y, dtype=np.float64), float(self._cur_str_dur_s)))
    self._cur_str_y.clear()
    self._cur_str_dur_s = 0.0

  def _flush_iso_run(self) -> None:
    run = _central_diff_jerk_run(self._cur_iso_samples)
    if run is not None and run[1] >= (2.0 - 1e-6):
      self.iso_jerk_runs.append(run)
    self._cur_iso_samples.clear()
    self._iso_la_filt = None
    self._iso_t_s = 0.0
    self._iso_elapsed_s = 0.0

  def reset_temporal_state(self) -> None:
    """Reset temporal differentiators and dwell/window timers without clearing accumulated stats."""
    self._flush_straight_y_run()
    self._flush_iso_run()
    self._prev_str_cmd = None
    self._prev_str_dcmd_sign = 0
    self._stuck_dwell_s = 0.0
    self._last_curve_dir = 0
    self._last_curve_t = -1e9
    self._exit_timer_s = 0.0

  def add(self, f: TelemetryFrame) -> None:
    dt = (
      float(f.dt_s)
      if (f.dt_s is not None and math.isfinite(f.dt_s) and float(f.dt_s) > 0.0)
      else self.dt_nominal
    )

    if f.online_friction is not None and math.isfinite(f.online_friction):
      self.online_fric.append(float(f.online_friction))
    if f.online_angle_floor is not None and math.isfinite(f.online_angle_floor):
      self.online_floor.append(float(f.online_angle_floor))
    if f.online_alpha is not None and math.isfinite(f.online_alpha) and f.online_alpha > 0.1:
      self.online_alpha.append(float(f.online_alpha))

    if f.lat_active or f.traction_stage >= 3:
      self.active_or_s3_ticks += 1

    if f.traction_stage >= 3:
      self.traction_disengage_ticks += 1
      if f.y_err is not None and math.isfinite(f.y_err):
        self.slip_peak_lat_err = max(self.slip_peak_lat_err, abs(float(f.y_err)))
      if math.isfinite(f.yaw_err):
        self.max_yaw_err = max(self.max_yaw_err, abs(float(f.yaw_err)))

    if not f.lat_active:
      self.reset_temporal_state()
      return

    self.active_ticks += 1
    self.active_dur_s += dt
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
    if not f.lead_present and f.v_ego >= 8.0:
      self.open_road_ticks += 1
      if (
        f.plan_ceil is None
        and f.lp_source == "e2e"
        and f.set_mph > f.cluster_mph + 2.0
        and -0.25 < f.a_target < 0.0
      ):
        self.e2e_open_coast_ticks += 1

    # Breakaway detector (mirrors starpilot_drive_check.py; uses real elapsed dwell time)
    if not f.steering_pressed and f.v_ego >= 15.0 and abs(f.steer_angle_deg) < 6.0:
      if abs(f.steer_rate_deg) < 0.5:
        self._stuck_dwell_s += dt
      else:
        if self._stuck_dwell_s >= (0.12 - 1e-6) and abs(f.steer_rate_deg) >= 1.5:
          self.break_tq.append(abs(float(f.applied_torque)))
          self.break_eff.append(abs(float(f.lkas_effective)))
        self._stuck_dwell_s = 0.0
    else:
      self._stuck_dwell_s = 0.0

    # ISO 2631 W_d (0.5-2.0 Hz) body lateral jerk stream (tau=0.15 s smoothed act_la, 20 Hz central diff)
    if f.steering_pressed or not math.isfinite(f.act_la):
      self._flush_iso_run()
    else:
      act_la_val = float(f.act_la)
      if self._iso_la_filt is None:
        self._iso_la_filt = act_la_val
        self._iso_t_s = 0.0
        self._iso_elapsed_s = 0.0
        self._cur_iso_samples = [(0.0, act_la_val)]
      else:
        alpha_iso = 1.0 - math.exp(-dt / 0.15)
        self._iso_la_filt += alpha_iso * (act_la_val - self._iso_la_filt)
        self._iso_t_s += dt
        self._iso_elapsed_s += dt
        if self._iso_elapsed_s >= (0.05 - 1e-6):
          self._cur_iso_samples.append((self._iso_t_s, self._iso_la_filt))
          self._iso_elapsed_s = 0.0

    # Straight-road window (>= 40 mph, |angle| < 3.5 deg, not pressed)
    if not f.steering_pressed and f.v_ego >= 18.0 and abs(f.steer_angle_deg) < 3.5:
      self.straight_ticks += 1
      self.straight_dur_s += dt
      self.straight_sr.append(float(f.steer_rate_deg))
      if abs(f.steer_rate_deg) < 0.5:
        self.straight_stuck_ticks += 1
      if f.y_err is not None and math.isfinite(f.y_err):
        self.straight_y.append(float(f.y_err))
        self._cur_str_y.append(float(f.y_err))
        self._cur_str_dur_s += dt
      else:
        self._flush_straight_y_run()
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
      self._flush_straight_y_run()
      self._prev_str_cmd = None
      self._prev_str_dcmd_sign = 0

    # Curve tracking & exit unwind window (gated on not steering_pressed so driver interventions don't contaminate)
    if not f.steering_pressed and abs(f.des_la) >= 0.6:
      self.curve_track_errs.append(float(f.setpoint_la) - float(f.act_la))
      self.curve_abs_i.append(abs(float(f.pid_i)))
      clr = f.clearance_m
      if clr is None and f.y_err is not None and f.lane_width_m is not None:
        clr = 0.5 * float(f.lane_width_m) - abs(float(f.y_err)) - CAR_HALF_WIDTH_M
      if clr is not None and math.isfinite(clr):
        self.curve_clearances.append(float(clr))

    # Physical curve-entry tracking lag: |des_la - act_la| during turn-in (|des_la| >= 0.40 and |des_la| > |act_la|)
    if (
      not f.steering_pressed
      and math.isfinite(f.des_la)
      and math.isfinite(f.act_la)
      and abs(f.des_la) >= 0.40
      and abs(f.des_la) > abs(f.act_la)
    ):
      self.curve_entry_lags.append(abs(float(f.des_la) - float(f.act_la)))

    if f.steering_pressed:
      if abs(f.des_la) >= 0.8:
        self._last_curve_dir = 0
        self._last_curve_t = -1e9
        self._exit_timer_s = 0.0
      elif self._last_curve_dir != 0:
        self._exit_timer_s += dt
        if self._exit_timer_s > 2.5 + 1e-6:
          self._last_curve_dir = 0
    elif abs(f.des_la) >= 0.8:
      self._last_curve_dir = 1 if f.des_la > 0.0 else -1
      self._last_curve_t = float(f.t_s)
      self._exit_timer_s = 0.0
    elif self._last_curve_dir != 0:
      self._exit_timer_s += dt
      dt_since = (
        (float(f.t_s) - self._last_curve_t)
        if (float(f.t_s) > self._last_curve_t)
        else self._exit_timer_s
      )
      if 0.0 <= dt_since <= 2.5 + 1e-6 and self._exit_timer_s <= 2.5 + 1e-6:
        self.exit_window_ticks += 1
        if (
          f.des_la * self._last_curve_dir < -0.05
          and f.setpoint_la * self._last_curve_dir > 0.02
          and f.pid_p * self._last_curve_dir > 0.05
        ):
          self.exit_opposing_p_ticks += 1
      else:
        self._last_curve_dir = 0

  def finalize(self) -> dict[str, Any]:
    n_act = max(1, self.active_ticks)
    n_str = max(1, self.straight_ticks)
    n_open = self.open_road_ticks if self.open_road_ticks > 0 else n_act
    str_dur_s = max(self.straight_dur_s, 1e-6)

    y_arr = np.asarray(self.straight_y, dtype=np.float64) if self.straight_y else np.array([], dtype=np.float64)
    str_runs = list(self.straight_y_runs)
    if self._cur_str_dur_s >= (10.0 - 1e-6) and len(self._cur_str_y) >= 20:
      str_runs.append((np.asarray(self._cur_str_y, dtype=np.float64), float(self._cur_str_dur_s)))
    iso_runs = list(self.iso_jerk_runs)
    cur_iso = _central_diff_jerk_run(self._cur_iso_samples)
    if cur_iso is not None and cur_iso[1] >= (2.0 - 1e-6):
      iso_runs.append(cur_iso)

    metrics: dict[str, float | None] = {
      "straight_y_sd_m": round(float(np.std(y_arr)), 5) if y_arr.size >= 10 else None,
      "straight_y_p95_p05_m": round(float(np.percentile(y_arr, 95) - np.percentile(y_arr, 5)), 5) if y_arr.size >= 10 else None,
      "straight_hunt_band_y_rms_m": _band_rms_rfft(str_runs, 0.125, 0.20, min_dur_s=10.0),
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
      "iso_lat_jerk_rms_ms3": _band_rms_rfft(iso_runs, 0.5, 2.0, min_dur_s=2.0),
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
      "e2e_open_coast_pct": round(100.0 * self.e2e_open_coast_ticks / n_open, 4) if self.active_ticks > 0 else None,
      "s1_active_pct": round(100.0 * self.s1_active_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "s2_active_pct": round(100.0 * self.s2_active_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "slip_inhibit_pct": round(100.0 * self.slip_inhibit_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "traction_caution_pct": round(100.0 * self.traction_caution_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "traction_disengage_pct": (
        round(100.0 * self.traction_disengage_ticks / self.active_or_s3_ticks, 4)
        if self.active_or_s3_ticks > 0 else None
      ),
      "slip_whip_active_pct": round(100.0 * self.slip_whip_ticks / n_act, 4) if self.active_ticks > 0 else None,
      "slip_max_wheel_rate_deg_s": round(self.slip_max_wheel_rate, 3) if self.active_ticks > 0 else None,
      "slip_max_yaw_err_ms2": round(self.max_yaw_err, 4) if self.active_ticks > 0 else None,
      "slip_peak_lat_err_m": round(self.slip_peak_lat_err, 4) if self.active_ticks > 0 else None,
    }
    exposure = {
      "active_ticks": self.active_ticks,
      "active_dur_s": round(self.active_dur_s, 3),
      "straight_ticks": self.straight_ticks,
      "curve_ticks": len(self.curve_track_errs),
      "exit_window_ticks": self.exit_window_ticks,
      "open_road_ticks": self.open_road_ticks,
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
    dt_s=float(tick.get("dt_s", 0.01)),
  )


def metrics_from_world_ticks(ticks: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
  """Compute canonical metrics from a `VirtualCX5World` tick_observer list."""
  acc = DriveMetricsAccumulator(dt_nominal=0.01)
  for tick in ticks:
    acc.add(frame_from_world_tick(tick))
  return acc.finalize()


def expand_rlog_inputs(patterns: Iterable[str | Path]) -> list[Path]:
  """Expand files, globs, or directories to numerically sorted unique `rlog.zst` (fallback `qlog.zst`) paths.

  Supports mixed rlog/qlog drives cleanly: per segment directory, prefers `rlog.zst` over `qlog.zst`
  without dropping qlog-only segments, and sorts globally by `(route_prefix, numeric_seg_num, path)`.
  """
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
      by_dir: dict[Path, Path] = {}
      for q in p.rglob("qlog.zst"):
        by_dir[q.parent] = q
      for r in p.rglob("rlog.zst"):
        by_dir[r.parent] = r
      out.extend(by_dir.values())
    elif p.is_file():
      out.append(p)
    else:
      matched = [Path(m) for m in glob.glob(str(raw)) if Path(m).is_file()]
      by_dir_glob: dict[Path, Path] = {}
      non_std: list[Path] = []
      for mp in matched:
        nm = mp.name.lower()
        if nm == "qlog.zst":
          by_dir_glob.setdefault(mp.parent, mp)
        elif nm == "rlog.zst":
          by_dir_glob[mp.parent] = mp
        else:
          non_std.append(mp)
      out.extend(by_dir_glob.values())
      out.extend(non_std)

  seen: set[Path] = set()
  uniq: list[Path] = []
  for item in out:
    if item not in seen and item.is_file():
      seen.add(item)
      uniq.append(item)
  uniq.sort(key=_seg_sort_key)
  return uniq


_ALLOW_INIT_PARAMS = frozenset({
  "SteerKP", "TiSteerMax", "TiSteerDeltaUp", "TiSteerDeltaDown",
  "TiSteerDeltaUpKnee", "TiSteerDeltaUpHigh", "TiCurveOn",
  "RedneckCruise", "CurveSpeedController", "SpeedLimitController",
  "SoftwareCruiseE2E", "AlwaysOnLateral",
})


def decode_mazda_wheel_speeds_0x215(
  dat: bytes | bytearray | memoryview,
) -> tuple[float, float, float, float] | None:
  """Decode raw Mazda CAN 0x215 (`WHEEL_SPEEDS`) payload into `(fl, fr, rl, rr)` in m/s."""
  if len(dat) < 8:
    return None
  fl, fr, rl, rr = ((v * 0.01 - 100.0) / 3.6 for v in struct.unpack(">HHHH", bytes(dat[:8])))
  if all(math.isfinite(x) and 0.0 <= x <= 80.0 for x in (fl, fr, rl, rr)):
    return (fl, fr, rl, rr)
  return None


class EventStreamDecoder:
  """Unified rlog/qlog cereal event-stream decoder shared by single-drive metrics and A/B splitters."""

  def __init__(
    self,
    *,
    starpilot_root: str | Path | None = None,
    is_qlog_hint: bool = False,
  ) -> None:
    if starpilot_root is not None:
      bootstrap_starpilot_paths(starpilot_root)
    self.is_qlog_hint = bool(is_qlog_hint)
    self.t_guard = None
    self.vm_guard = None
    self.can_ws_parser = None
    self.ws_scale = 1.0 / 3.6
    self.slip_whip_lo = 15.0
    try:
      from opendbc.car.common.conversions import Conversions as CV
      from opendbc.car.vehicle_model import VehicleModel
      from openpilot.selfdrive.controls.lib import latcontrol_torque as lac_mod
      from openpilot.starpilot.mazda_ti.preflight.virtual_cx5 import build_mazda_cx5_ti_cp
      from openpilot.starpilot.mazda_ti.traction_guard import TractionGuard
      cp_tg = build_mazda_cx5_ti_cp().as_reader()
      self.vm_guard = VehicleModel(cp_tg)
      self.t_guard = TractionGuard()
      self.ws_scale = float(CV.KPH_TO_MS * cp_tg.wheelSpeedFactor)
      self.slip_whip_lo = float(getattr(lac_mod, "SLIP_WHIP_RATE_LO", 15.0))
    except Exception:
      pass
    try:
      from opendbc.can import CANParser
      self.can_ws_parser = CANParser(
        "mazda_2017",
        [("WHEEL_SPEEDS", 50), ("TRACTION", 50), ("ENGINE_DATA", 100)],
        0,
      )
    except Exception:
      pass

  def iter_frames(
    self,
    events: Iterable[Any],
    *,
    meta_out: dict[str, Any] | None = None,
  ) -> Iterator[tuple[int, TelemetryFrame, dict[str, Any]]]:
    """Decode cereal events and yield `(t_ns, TelemetryFrame, aux)` on every `carState` tick."""
    git_commit = ""
    git_branch = ""
    active_model = ""
    init_params: dict[str, str] = {}
    channel_counts: dict[str, int] = {}
    cs_dts: list[float] = []
    pending_ab_events: list[tuple[int, dict[str, Any]]] = []

    t0_ns: int | None = None
    prev_cs_t_ns: int | None = None
    lat = False
    req_tq = 0.0
    app_tq = 0.0
    has_app_tq = False
    prev_app_cts: int | None = None
    req_hist: deque[tuple[int, float]] = deque(maxlen=6)
    co_rate_limited: bool | None = None
    ti_max = 600.0
    ti_delta_up = 10
    ti_delta_down = 15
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
    device_started = True

    can_ws = (0.0, 0.0, 0.0, 0.0)
    can_ws_ts: dict[str, int] = {"FL": 0, "FR": 0, "RL": 0, "RR": 0}
    can_esp = False
    can_esp_ts = 0
    yaw_imu = 0.0
    imu_ok = False
    vp_ao = 0.0
    vp_roll = 0.0
    vp_ok = False

    try:
      for ev in events:
        try:
          w = ev.which()
        except Exception:
          continue
        channel_counts[w] = channel_counts.get(w, 0) + 1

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
              if k in _ALLOW_INIT_PARAMS:
                val = (
                  entry.value.decode("utf-8", "replace").strip()
                  if isinstance(entry.value, (bytes, bytearray))
                  else str(entry.value).strip()
                )
                init_params[k] = val
                if k == "TiSteerMax":
                  try:
                    ti_max = float(val)
                  except ValueError:
                    pass
                elif k == "TiSteerDeltaUp":
                  try:
                    ti_delta_up = max(1, int(round(float(val))))
                  except ValueError:
                    pass
                elif k == "TiSteerDeltaDown":
                  try:
                    ti_delta_down = max(1, int(round(float(val))))
                  except ValueError:
                    pass
          except Exception:
            pass

        elif w == "can":
          try:
            frames: list[tuple[int, bytes, int]] = []
            raw_ws: tuple[float, float, float, float] | None = None
            for m in ev.can:
              if int(getattr(m, "src", -1)) != 0:
                continue
              addr = int(getattr(m, "address", -1))
              dat = bytes(getattr(m, "dat", b""))
              frames.append((addr, dat, 0))
              if addr == 0x215 and len(dat) >= 8:
                decoded = decode_mazda_wheel_speeds_0x215(dat)
                if decoded is not None:
                  raw_ws = decoded
            if raw_ws is not None:
              can_ws = raw_ws
              ws_ts = t_ns if t_ns > 0 else 1
              for sig in ("FL", "FR", "RL", "RR"):
                can_ws_ts[sig] = ws_ts
            if frames and self.can_ws_parser is not None:
              self.can_ws_parser.update([(t_ns, frames)])
              spd_kph = float(self.can_ws_parser.vl["ENGINE_DATA"]["SPEED"])
              tr_ts = int(self.can_ws_parser.ts_nanos["TRACTION"].get("DSC_OFF", 0) or 0)
              if tr_ts > 0:
                tr_d = self.can_ws_parser.vl["TRACTION"]
                can_esp = bool(
                  spd_kph > 5.0
                  and (tr_d["TCS_DCS_MALFUNCTION"] != 0 or tr_d["ABS_MALFUNCTION"] != 0)
                )
                can_esp_ts = tr_ts
          except Exception:
            pass

        elif w == "deviceState":
          try:
            device_started = bool(getattr(ev.deviceState, "started", True))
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
            if self.vm_guard is not None:
              sf_v = max(float(getattr(vp_obj, "stiffnessFactor", 1.0) or 1.0), 0.1)
              sr_v = float(getattr(vp_obj, "steerRatio", 15.5) or 15.5)
              if sr_v > 5.0:
                self.vm_guard.update_params(sf_v, sr_v)
          except Exception:
            pass

        elif w == "carControl":
          lat = bool(ev.carControl.latActive)
          if not lat:
            prev_app_cts = None
          req_tq = float(ev.carControl.actuators.torque)
          req_hist.append((t_ns, req_tq))
          if not has_app_tq:
            app_tq = req_tq

        elif w == "carOutput":
          try:
            app_tq = float(ev.carOutput.actuatorsOutput.torque)
            has_app_tq = True
            scale = max(ti_max, 1.0)
            app_cts = int(round(app_tq * scale))
            eligible = [
              (cc_t, r_val)
              for cc_t, r_val in req_hist
              if (t_ns == 0 or cc_t == 0 or (-2_000_000 <= (t_ns - cc_t) <= 25_000_000))
            ]
            if eligible:
              nearest_idx = min(
                range(len(eligible)),
                key=lambda idx: abs(t_ns - eligible[idx][0]) if (t_ns > 0 and eligible[idx][0] > 0) else (len(eligible) - 1 - idx),
              )
              nearest_req = eligible[nearest_idx][1]
            else:
              nearest_idx = -1
              nearest_req = req_tq

            nearest_cts = int(round(nearest_req * scale))
            nearest_diff = abs(nearest_cts - app_cts)

            slew_chasing = False
            if prev_app_cts is not None and lat:
              app_step = app_cts - prev_app_cts
              going_up = (prev_app_cts == 0) or (
                app_cts * prev_app_cts >= 0 and abs(app_cts) >= abs(prev_app_cts)
              )
              slew_lim = ti_delta_up if going_up else ti_delta_down
              if abs(app_step) >= max(slew_lim, 1) and nearest_diff > 1 and ((nearest_cts - app_cts) * app_step > 0):
                slew_chasing = True

            if slew_chasing:
              co_rate_limited = True
            elif nearest_diff <= 1:
              co_rate_limited = False
            elif nearest_idx > 0:
              # Allow single-frame async controlsd->card IPC lag (1 prior request within [-2 ms, +25 ms])
              prev_req_t, prev_req_val = eligible[nearest_idx - 1]
              lag_ok = (t_ns == 0 or prev_req_t == 0 or (0 <= (t_ns - prev_req_t) <= 25_000_000))
              prev_diff = abs(int(round(prev_req_val * scale)) - app_cts)
              co_rate_limited = not (lag_ok and prev_diff <= 1)
            else:
              co_rate_limited = True

            prev_app_cts = app_cts if lat else None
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
          if any(tok in raw_msg for tok in ("ti_ab", "ti_curve_plan", "mazda_ti_online", "onlineFriction")):
            try:
              obj = json.loads(raw_msg)
              ctx = obj.get("msg") if isinstance(obj.get("msg"), dict) else obj
              if isinstance(ctx, dict):
                ev_name = ctx.get("event")
                if ev_name == "ti_ab":
                  pending_ab_events.append((t_ns, ctx))
                elif ev_name == "ti_curve_plan":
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
          if prev_cs_t_ns is not None and t_ns > 0 and prev_cs_t_ns > 0 and t_ns > prev_cs_t_ns:
            raw_dt_s = (t_ns - prev_cs_t_ns) * 1e-9
            cs_dts.append(raw_dt_s)
            dt_s = min(0.25, max(0.005, raw_dt_s))
          else:
            dt_s = 0.01
          if t_ns > 0:
            prev_cs_t_ns = t_ns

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
          ws_obj = getattr(cs, "wheelSpeeds", None)
          cs_ws = (
            float(getattr(ws_obj, "fl", 0.0) or 0.0),
            float(getattr(ws_obj, "fr", 0.0) or 0.0),
            float(getattr(ws_obj, "rl", 0.0) or 0.0),
            float(getattr(ws_obj, "rr", 0.0) or 0.0),
          ) if ws_obj is not None else (0.0, 0.0, 0.0, 0.0)
          has_cs_ws = all(math.isfinite(wv) for wv in cs_ws) and any(wv > 0.01 for wv in cs_ws)
          can_ws_fresh = False
          if has_cs_ws:
            w_fl, w_fr, w_rl, w_rr = cs_ws
          else:
            # Fallback to raw CAN 0x215 (src=0) when carState.wheelSpeeds are all <= 0.01
            # Require all 4 CAN wheel speeds updated within 0.25 s of carState (no indefinite stale reuse)
            can_ws_fresh = (
              all(can_ws_ts[s] > 0 for s in ("FL", "FR", "RL", "RR"))
              and (
                t_ns == 0
                or all(-50_000_000 <= (t_ns - can_ws_ts[s]) <= 250_000_000 for s in ("FL", "FR", "RL", "RR"))
              )
            )
            if can_ws_fresh:
              w_fl, w_fr, w_rl, w_rr = can_ws
            else:
              w_fl = w_fr = w_rl = w_rr = 0.0
          if self.t_guard is not None and self.vm_guard is not None:
            can_esp_fresh = (
              can_esp
              and can_esp_ts > 0
              and (t_ns == 0 or (-50_000_000 <= (t_ns - can_esp_ts) <= 250_000_000))
            )
            esp_now = bool(getattr(cs, "espActive", False) or can_esp_fresh)
            brk_now = bool(getattr(cs, "brakePressed", False))
            if max(w_fl, w_fr, w_rl, w_rr) > 1.0 or imu_ok or esp_now:
              curv_cur = -float(self.vm_guard.calc_curvature(math.radians(sd - vp_ao), max(v, 0.1), vp_roll))
              trig_s3 = bool(self.t_guard.update(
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
              slip_inh = bool(self.t_guard.early_slip)
              tr_stage = 3 if trig_s3 else (2 if self.t_guard.caution_active else (1 if slip_inh else 0))
              yaw_err_val = float(self.t_guard.yaw_err)
              slip_whip = bool(lat and slip_inh and abs(sr) > self.slip_whip_lo and (req_tq * sr > 0.0))

          frame = TelemetryFrame(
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
            dt_s=dt_s,
          )
          ab_batch = pending_ab_events
          pending_ab_events = []
          aux: dict[str, Any] = {
            "ti_ab_events": ab_batch,
            "device_started": device_started,
            "can_ws_fresh": can_ws_fresh,
            "wheel_speeds": (w_fl, w_fr, w_rl, w_rr),
          }
          yield (t_ns, frame, aux)
    finally:
      if meta_out is not None:
        med_dt = float(np.median(cs_dts)) if cs_dts else None
        meta_out.update({
          "git_commit": git_commit,
          "git_branch": git_branch,
          "driving_model": active_model or "(not logged)",
          "params": init_params,
          "channel_counts": dict(channel_counts),
          "qlog_decimated": bool(self.is_qlog_hint or (med_dt is not None and med_dt > 0.03)),
          "median_carstate_dt_s": round(med_dt, 5) if med_dt is not None else None,
          "trailing_ti_ab_events": list(pending_ab_events),
        })


def iter_decoded_rlog_frames(
  events: Iterable[Any],
  *,
  starpilot_root: str | Path | None = None,
  is_qlog_hint: bool = False,
  meta_out: dict[str, Any] | None = None,
) -> Iterator[tuple[int, TelemetryFrame, dict[str, Any]]]:
  """Reusable generator yielding `(t_ns, TelemetryFrame, aux)` for every `carState` tick in an event stream."""
  decoder = EventStreamDecoder(starpilot_root=starpilot_root, is_qlog_hint=is_qlog_hint)
  yield from decoder.iter_frames(events, meta_out=meta_out)


def metrics_from_event_stream(
  events: Iterable[Any],
  *,
  starpilot_root: str | Path | None = None,
  is_qlog_hint: bool = False,
) -> dict[str, Any]:
  """Compute canonical metrics from an iterable of capnp `log.Event` (or duck-typed mock) objects.

  Separated from file I/O so unit tests can verify exact numerical equivalence between simulator
  streams and rlog event streams without requiring binary fixtures.
  """
  acc = DriveMetricsAccumulator(dt_nominal=0.01)
  meta: dict[str, Any] = {}
  for _t_ns, frame, _aux in iter_decoded_rlog_frames(
    events,
    starpilot_root=starpilot_root,
    is_qlog_hint=is_qlog_hint,
    meta_out=meta,
  ):
    acc.add(frame)

  out = acc.finalize()
  meta.pop("trailing_ti_ab_events", None)
  out["meta"] = meta
  return out


def metrics_from_rlogs(rlog_paths: Iterable[str | Path], starpilot_root: str | Path | None = None) -> dict[str, Any]:
  """Read one or more `rlog.zst` / `qlog.zst` segments and compute canonical privacy-safe metrics."""
  bootstrap_starpilot_paths(starpilot_root)
  import zstandard as zstd
  from openpilot.cereal import log

  paths = expand_rlog_inputs(rlog_paths)
  is_qlog_hint = any("qlog" in p.name.lower() for p in paths)
  dctx = zstd.ZstdDecompressor()

  def _iter_events():
    for path in paths:
      with path.open("rb") as fh:
        raw = dctx.stream_reader(fh).read() if path.suffix == ".zst" else fh.read()
      for ev in log.Event.read_multiple_bytes(raw):
        yield ev

  res = metrics_from_event_stream(_iter_events(), starpilot_root=starpilot_root, is_qlog_hint=is_qlog_hint)
  res["meta"]["segment_count"] = len(paths)
  return res
