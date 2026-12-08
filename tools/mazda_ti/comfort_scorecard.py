"""4-Axis Physical Comfort Scorecard for Mazda CX-5 Gen1 TI (rlogs & VirtualCX5World).

Separates pass/fail safety gates from four orthogonal comfort axes grounded in
ISO 2631 lateral vibration weighting and real driver/passenger perception:
  1. Body Lateral Jerk (35%): ISO 2631 W_d (0.5-2.0 Hz) body lateral jerk RMS,
     straight p95, and curve p99 computed from physical IMU yaw_rate * v_ego.
  2. On-Rails Lane Calm & Stick-Slip Jolt (25%): straight lane-center SD,
     p95-p05 corridor width, and measured body |Delta a_y| jolt right after
     EPS Stribeck breakaway.
  3. Curve Arc Trust (25%): per-curve turn-in outside drift, mid-corner body
     sawing RMS, exit opposite-side bounce, and peak curve lateral accel p95.
  4. Wheel & Longitudinal Polish (15%): straight steer-rate RMS, high-frequency
     torque/rate chatter reversals/s, and longitudinal jerk p95.

Strictly privacy-safe: operates only on kinematic/control scalars (never GPS/IP/VIN).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

DT_DEFAULT = 0.01  # 100 Hz control tick

AXIS_WEIGHTS = {
  "body_lateral_jerk": 0.35,
  "lane_calm_stiction": 0.25,
  "curve_arc_trust": 0.25,
  "wheel_long_polish": 0.15,
}


def _score_metric(val: float | None, ideal: float, noticeable: float) -> float | None:
  """Map a non-negative metric to [0, 100] (100 at <= ideal, ~64 at noticeable)."""
  if val is None or not math.isfinite(val):
    return None
  span = max(noticeable - ideal, 1e-6)
  annoy = max(0.0, (float(val) - ideal) / span)
  return round(100.0 * math.exp(-0.45 * annoy), 1)


def _mean_valid(vals: list[float | None]) -> float | None:
  clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
  if not clean:
    return None
  return round(float(np.mean(clean)), 1)


def _ema_smooth(x: np.ndarray, tau_s: float, dt: float) -> np.ndarray:
  """Zero-dependency causal first-order EMA filter."""
  if x.size == 0 or tau_s <= 0.0:
    return x.copy()
  alpha = 1.0 - math.exp(-dt / tau_s)
  out = np.empty_like(x, dtype=np.float64)
  cur = float(x[0])
  out[0] = cur
  for i in range(1, x.size):
    cur += alpha * (float(x[i]) - cur)
    out[i] = cur
  return out


def _iso_wd_weight(freqs_hz: np.ndarray) -> np.ndarray:
  """Approximate ISO 2631-1 W_d lateral comfort frequency weighting (peaks 0.5-2.0 Hz)."""
  f = np.maximum(freqs_hz, 1e-4)
  # ISO 2631 W_d: ~1.0 across 0.5-2.0 Hz, rolls off at f < 0.4 Hz and ~2/f above 2.0 Hz
  hp = (f / 0.4) ** 2 / (1.0 + (f / 0.4) ** 2)
  lp = 1.0 / np.sqrt(1.0 + (f / 2.0) ** 2)
  # Suppress ultra-high sensor noise above 6 Hz
  hf = 1.0 / (1.0 + (f / 6.0) ** 2)
  return hp * lp * hf


def _iso_weighted_rms(sig: np.ndarray, dt: float) -> float | None:
  """Compute ISO 2631 W_d band-weighted RMS over contiguous signal via Hann-windowed FFT."""
  n = sig.size
  if n < 128:
    return None
  x = sig.astype(np.float64) - float(np.mean(sig))
  win = np.hanning(n)
  w_norm = float(np.sqrt(np.mean(win * win)))
  spec = np.fft.rfft(x * win)
  freqs = np.fft.rfftfreq(n, d=dt)
  w = _iso_wd_weight(freqs)
  # Parseval RMS: sqrt(sum(|X_k|^2 * w_k^2 * scale)) / (n * w_norm)
  power = (np.abs(spec) ** 2) * (w ** 2)
  if n % 2 == 0:
    power[1:-1] *= 2.0
  else:
    power[1:] *= 2.0
  rms = math.sqrt(float(np.sum(power))) / (n * max(w_norm, 1e-9))
  return float(rms)


@dataclass
class ComfortAccumulator:
  """Streams 100 Hz active driving frames (rlog or VirtualCX5World) into a 4-axis scorecard."""

  dt: float = DT_DEFAULT

  def __post_init__(self) -> None:
    self._t: list[float] = []
    self._v: list[float] = []
    self._ay_body: list[float] = []       # RIGHT-positive physical lateral accel (m/s^2)
    self._ay_req: list[float] = []        # RIGHT-positive desired lateral accel (m/s^2)
    self._lane_y: list[float] = []        # RIGHT-positive lane-center error (m), NaN if unavailable
    self._sd: list[float] = []            # LEFT-positive steering angle (deg)
    self._sr: list[float] = []            # LEFT-positive steering rate (deg/s)
    self._tq: list[float] = []            # LEFT-positive applied torque [-1, 1]
    self._a_ego: list[float] = []         # longitudinal accel (m/s^2)
    self._cruise_on: list[bool] = []
    self._opposing_p: int = 0
    self._lane_crossings: int = 0
    self._panda_tx_violations: int = 0
    self._dry_traction_s23: int = 0

  def add_frame(
    self,
    *,
    t_s: float,
    v_ego: float,
    ay_body_r: float,
    ay_req_r: float,
    lane_y_r: float | None,
    steer_deg: float,
    steer_rate_deg: float,
    torque: float,
    a_ego: float = 0.0,
    cruise_on: bool = False,
    opposing_p: bool = False,
    lane_crossing: bool = False,
  ) -> None:
    self._t.append(float(t_s))
    self._v.append(float(v_ego))
    self._ay_body.append(float(ay_body_r) if math.isfinite(ay_body_r) else 0.0)
    self._ay_req.append(float(ay_req_r) if math.isfinite(ay_req_r) else 0.0)
    self._lane_y.append(float(lane_y_r) if (lane_y_r is not None and math.isfinite(lane_y_r)) else float("nan"))
    self._sd.append(float(steer_deg))
    self._sr.append(float(steer_rate_deg))
    self._tq.append(float(torque))
    self._a_ego.append(float(a_ego) if math.isfinite(a_ego) else 0.0)
    self._cruise_on.append(bool(cruise_on))
    if opposing_p:
      self._opposing_p += 1
    if lane_crossing:
      self._lane_crossings += 1

  def set_safety_counters(
    self,
    *,
    lane_crossings: int | None = None,
    panda_tx_violations: int | None = None,
    dry_traction_s23: int | None = None,
  ) -> None:
    if lane_crossings is not None:
      self._lane_crossings = int(lane_crossings)
    if panda_tx_violations is not None:
      self._panda_tx_violations = int(panda_tx_violations)
    if dry_traction_s23 is not None:
      self._dry_traction_s23 = int(dry_traction_s23)

  def _contiguous_runs(self, t: np.ndarray) -> list[tuple[int, int]]:
    """Split frame stream into contiguous engaged runs (gap <= 0.15 s)."""
    n = t.size
    if n == 0:
      return []
    gaps = np.where(np.diff(t) > 0.15)[0]
    starts = np.concatenate(([0], gaps + 1))
    ends = np.concatenate((gaps + 1, [n]))
    return [(int(a), int(b)) for a, b in zip(starts, ends) if (b - a) >= 20]

  def finalize(self) -> dict[str, Any]:
    n = len(self._t)
    if n < 50:
      return {
        "n_frames": n,
        "composite_score": None,
        "safety_gates_passed": self._lane_crossings == 0 and self._panda_tx_violations == 0 and self._dry_traction_s23 == 0,
        "axis_scores": {k: None for k in AXIS_WEIGHTS},
        "metrics": {},
      }

    t = np.asarray(self._t, dtype=np.float64)
    v = np.asarray(self._v, dtype=np.float64)
    ay = np.asarray(self._ay_body, dtype=np.float64)
    ay_req = np.asarray(self._ay_req, dtype=np.float64)
    lane_y = np.asarray(self._lane_y, dtype=np.float64)
    sd = np.asarray(self._sd, dtype=np.float64)
    sr = np.asarray(self._sr, dtype=np.float64)
    tq = np.asarray(self._tq, dtype=np.float64)
    a_ego = np.asarray(self._a_ego, dtype=np.float64)
    cruise_on = np.asarray(self._cruise_on, dtype=bool)
    dt = self.dt

    runs = self._contiguous_runs(t)

    # Accumulators across contiguous runs (avoid artificial derivative spikes across disengage gaps)
    iso_jerk_chunks: list[float] = []
    iso_jerk_weights: list[int] = []
    str_jerk_abs: list[np.ndarray] = []
    crv_jerk_abs: list[np.ndarray] = []
    long_jerk_abs: list[np.ndarray] = []

    str_y_vals: list[np.ndarray] = []
    str_sr_vals: list[np.ndarray] = []
    breakaway_jolts: list[float] = []

    entry_outside_maxes: list[float] = []
    mid_sawing_rms_list: list[float] = []
    exit_bounce_maxes: list[float] = []
    curve_peak_ays: list[float] = []

    str_reversals = 0
    str_total_s = 0.0

    for a, b in runs:
      seg_len = b - a
      v_s = v[a:b]
      ay_s = ay[a:b]
      req_s = ay_req[a:b]
      y_s = lane_y[a:b]
      sd_s = sd[a:b]
      sr_s = sr[a:b]
      tq_s = tq[a:b]
      ae_s = a_ego[a:b]
      crz_s = cruise_on[a:b]

      # Smooth physical body lat accel (tau = 0.15 s) and differentiate over 0.05 s (20 Hz IMU cadence)
      # to avoid artificial 100 Hz staircase spikes when yaw_imu updates at 20 Hz.
      ay_lp = _ema_smooth(ay_s, 0.15, dt)
      step_20hz = max(1, int(round(0.05 / dt)))
      if ay_lp.size > 2 * step_20hz:
        jerk = np.zeros_like(ay_lp)
        jerk[step_20hz:-step_20hz] = (ay_lp[2 * step_20hz:] - ay_lp[:-2 * step_20hz]) / (2.0 * step_20hz * dt)
        jerk[:step_20hz] = (ay_lp[step_20hz] - ay_lp[0]) / (step_20hz * dt)
        jerk[-step_20hz:] = (ay_lp[-1] - ay_lp[-1 - step_20hz]) / (step_20hz * dt)
      else:
        jerk = np.gradient(ay_lp, dt)

      # Smooth longitudinal accel (tau = 0.25 s) before differentiating for long jerk
      ae_lp = _ema_smooth(ae_s, 0.25, dt)
      ljerk = np.abs(np.gradient(ae_lp, dt))

      # Trim 10-tick edge transients per run
      trim = min(10, seg_len // 5)
      sl = slice(trim, seg_len - trim) if seg_len > 2 * trim + 10 else slice(0, seg_len)
      v_t, ay_t, req_t, y_t = v_s[sl], ay_lp[sl], req_s[sl], y_s[sl]
      sd_t, sr_t, tq_t, j_t, lj_t, crz_t = sd_s[sl], sr_s[sl], tq_s[sl], jerk[sl], ljerk[sl], crz_s[sl]

      # Axis 1: ISO 2631 W_d weighted lateral jerk RMS (on moving segments >= 13 m/s)
      moving = v_t >= 13.0
      if np.count_nonzero(moving) >= 128:
        iso_r = _iso_weighted_rms(j_t[moving], dt)
        if iso_r is not None:
          iso_jerk_chunks.append(iso_r)
          iso_jerk_weights.append(int(np.count_nonzero(moving)))

      is_str = (v_t >= 18.0) & (np.abs(req_t) < 0.25) & (np.abs(ay_t) < 0.30) & (np.abs(sd_t) < 3.5)
      is_crv = (v_t >= 10.0) & ((np.abs(req_t) >= 0.60) | (np.abs(ay_t) >= 0.60))

      if np.any(is_str):
        str_jerk_abs.append(np.abs(j_t[is_str]))
        y_ok = y_t[is_str]
        y_ok = y_ok[np.isfinite(y_ok)]
        if y_ok.size:
          str_y_vals.append(y_ok)
        str_sr_vals.append(sr_t[is_str])
        str_total_s += float(np.count_nonzero(is_str)) * dt
        # High-freq command reversals (sign flips of 0.05 s smoothed torque > 0.008 = ~5 counts)
        tq_str = _ema_smooth(tq_t[is_str], 0.04, dt)
        if tq_str.size > 3:
          dtq = np.diff(tq_str)
          sig_dtq = dtq[np.abs(dtq) > 0.008]
          if sig_dtq.size > 1:
            str_reversals += int(np.count_nonzero(sig_dtq[:-1] * sig_dtq[1:] < 0.0))

      if np.any(is_crv):
        crv_jerk_abs.append(np.abs(j_t[is_crv]))

      crz_mov = crz_t & (v_t >= 10.0)
      if np.any(crz_mov):
        long_jerk_abs.append(lj_t[crz_mov])

      # Axis 2: EPS Stribeck breakaway body jolt (|Delta ay_body| within 0.30 s after unstick)
      stuck = 0
      w_jolt = max(1, int(round(0.30 / dt)))
      for i in range(v_s.size - w_jolt):
        if v_s[i] >= 15.0 and abs(sd_s[i]) < 6.0:
          if abs(sr_s[i]) < 0.5:
            stuck += 1
          else:
            if stuck >= 12 and abs(sr_s[i]) >= 1.5:
              ay0 = float(ay_lp[i])
              peak_delta = float(np.max(np.abs(ay_lp[i : i + w_jolt] - ay0)))
              breakaway_jolts.append(peak_delta)
            stuck = 0
        else:
          stuck = 0

      # Axis 3: Per-curve arc decomposition (contiguous bends >= 1.5 s)
      in_bend = (v_s >= 10.0) & ((np.abs(req_s) >= 0.60) | (np.abs(ay_lp) >= 0.60))
      min_bend_ticks = int(round(1.5 / dt))
      pad_ticks = int(round(2.5 / dt))
      idx = 0
      while idx < seg_len:
        if not in_bend[idx]:
          idx += 1
          continue
        j_end = idx
        while j_end < seg_len and in_bend[j_end]:
          j_end += 1
        if (j_end - idx) >= min_bend_ticks:
          # Turn direction (+1 = RIGHT turn, -1 = LEFT turn) from median body/req lat accel
          ay_bend = ay_lp[idx:j_end]
          req_bend = req_s[idx:j_end]
          turn_sign = 1.0 if float(np.median(ay_bend + req_bend)) >= 0.0 else -1.0
          curve_peak_ays.append(float(np.max(np.abs(ay_bend))))

          # Outside of a RIGHT turn (+1) is LEFT (-y_err); outside of a LEFT turn (-1) is RIGHT (+y_err)
          # -> outward drift is (-turn_sign * lane_y)
          ent_end = min(j_end, idx + pad_ticks)
          y_ent = y_s[idx:ent_end]
          y_ent = y_ent[np.isfinite(y_ent)]
          if y_ent.size >= 10:
            # Subtract pre-entry baseline lane offset (0.5 s before curve start) so static offset isn't penalized as turn-in drift
            pre_a = max(0, idx - int(round(0.5 / dt)))
            y_pre = y_s[pre_a:idx]
            y_pre = y_pre[np.isfinite(y_pre)]
            y0 = float(np.median(y_pre)) if y_pre.size >= 5 else 0.0
            outward = -turn_sign * (y_ent - y0)
            entry_outside_maxes.append(max(0.0, float(np.max(outward))))

          # Mid-corner body sawing RMS (high-pass > ~0.5 Hz residual of ay_lp during middle 60% of bend)
          m0 = idx + (j_end - idx) // 5
          m1 = j_end - (j_end - idx) // 5
          if (m1 - m0) >= 30:
            ay_mid = ay_lp[m0:m1]
            ay_slow = _ema_smooth(ay_mid, 0.35, dt)
            mid_sawing_rms_list.append(float(np.sqrt(np.mean((ay_mid - ay_slow) ** 2))))

          # Exit opposite-side bounce within 2.5 s after bend ends
          ex_end = min(seg_len, j_end + pad_ticks)
          if (ex_end - j_end) >= 20:
            y_ex = y_s[j_end:ex_end]
            y_ex = y_ex[np.isfinite(y_ex)]
            if y_ex.size >= 10:
              # Opposite-side bounce after exit: swinging toward inside (+turn_sign) or snapping back outside (-turn_sign)
              # Measure peak excursion relative to post-exit mean settle position
              y_settle = float(np.median(y_ex[-min(25, y_ex.size):]))
              bounce = float(np.max(np.abs(y_ex - y_settle)))
              exit_bounce_maxes.append(bounce)
        idx = j_end

    # Aggregate raw metrics
    iso_lat_jerk_rms = (
      float(np.sqrt(np.average(np.square(iso_jerk_chunks), weights=iso_jerk_weights)))
      if iso_jerk_chunks else None
    )
    straight_lat_jerk_p95 = float(np.percentile(np.concatenate(str_jerk_abs), 95)) if str_jerk_abs else None
    curve_lat_jerk_p99 = float(np.percentile(np.concatenate(crv_jerk_abs), 99)) if crv_jerk_abs else None

    if str_y_vals:
      sy = np.concatenate(str_y_vals)
      straight_y_sd_m = float(np.std(sy))
      straight_y_p95_p05_m = float(np.percentile(sy, 95) - np.percentile(sy, 5))
    else:
      straight_y_sd_m = None
      straight_y_p95_p05_m = None

    breakaway_jolt_p75 = float(np.percentile(breakaway_jolts, 75)) if len(breakaway_jolts) >= 3 else (
      float(np.median(breakaway_jolts)) if breakaway_jolts else None
    )

    entry_outside_p75 = float(np.percentile(entry_outside_maxes, 75)) if entry_outside_maxes else None
    mid_sawing_med = float(np.median(mid_sawing_rms_list)) if mid_sawing_rms_list else None
    exit_bounce_p75 = float(np.percentile(exit_bounce_maxes, 75)) if exit_bounce_maxes else None
    curve_peak_ay_p95 = float(np.percentile(curve_peak_ays, 95)) if curve_peak_ays else None

    straight_sr_rms = float(np.sqrt(np.mean(np.square(np.concatenate(str_sr_vals))))) if str_sr_vals else None
    chatter_rev_s = float(str_reversals / str_total_s) if str_total_s >= 5.0 else None
    long_jerk_p95 = float(np.percentile(np.concatenate(long_jerk_abs), 95)) if long_jerk_abs else None

    # Axis sub-scores (0-100)
    axis1 = _mean_valid([
      _score_metric(iso_lat_jerk_rms, ideal=0.12, noticeable=0.35),
      _score_metric(straight_lat_jerk_p95, ideal=0.15, noticeable=0.35),
      _score_metric(curve_lat_jerk_p99, ideal=0.50, noticeable=1.10),
    ])
    axis2 = _mean_valid([
      _score_metric(straight_y_sd_m, ideal=0.06, noticeable=0.12),
      _score_metric(straight_y_p95_p05_m, ideal=0.20, noticeable=0.40),
      _score_metric(breakaway_jolt_p75, ideal=0.06, noticeable=0.18),
    ])
    axis3 = _mean_valid([
      _score_metric(entry_outside_p75, ideal=0.08, noticeable=0.22),
      _score_metric(mid_sawing_med, ideal=0.04, noticeable=0.12),
      _score_metric(exit_bounce_p75, ideal=0.05, noticeable=0.15),
      _score_metric(curve_peak_ay_p95, ideal=1.50, noticeable=2.10),
    ])
    axis4 = _mean_valid([
      _score_metric(straight_sr_rms, ideal=0.50, noticeable=1.40),
      _score_metric(chatter_rev_s, ideal=1.50, noticeable=4.50),
      _score_metric(long_jerk_p95, ideal=0.25, noticeable=0.75),
    ])

    axis_scores = {
      "body_lateral_jerk": axis1,
      "lane_calm_stiction": axis2,
      "curve_arc_trust": axis3,
      "wheel_long_polish": axis4,
    }
    w_sum = 0.0
    s_sum = 0.0
    for k, w_i in AXIS_WEIGHTS.items():
      v_i = axis_scores[k]
      if v_i is not None:
        w_sum += w_i
        s_sum += w_i * v_i
    composite = round(s_sum / w_sum, 1) if w_sum > 0.0 else None

    safety_ok = bool(
      self._lane_crossings == 0
      and self._panda_tx_violations == 0
      and self._dry_traction_s23 == 0
    )

    def _r(x: float | None, nd: int = 4) -> float | None:
      return None if x is None else round(float(x), nd)

    return {
      "n_frames": n,
      "n_curves": len(curve_peak_ays),
      "n_breakaway_events": len(breakaway_jolts),
      "safety_gates_passed": safety_ok,
      "safety_counters": {
        "lane_crossings": self._lane_crossings,
        "opposing_p_ticks": self._opposing_p,
        "panda_tx_violations": self._panda_tx_violations,
        "dry_traction_s23": self._dry_traction_s23,
      },
      "composite_score": composite,
      "axis_scores": axis_scores,
      "metrics": {
        "iso_lat_jerk_rms_ms3": _r(iso_lat_jerk_rms),
        "straight_lat_jerk_p95_ms3": _r(straight_lat_jerk_p95),
        "curve_lat_jerk_p99_ms3": _r(curve_lat_jerk_p99),
        "straight_y_sd_m": _r(straight_y_sd_m),
        "straight_y_p95_p05_m": _r(straight_y_p95_p05_m),
        "breakaway_jolt_p75_ms2": _r(breakaway_jolt_p75),
        "entry_outside_p75_m": _r(entry_outside_p75),
        "mid_corner_sawing_med_ms2": _r(mid_sawing_med),
        "exit_bounce_p75_m": _r(exit_bounce_p75),
        "curve_peak_ay_p95_ms2": _r(curve_peak_ay_p95),
        "straight_steer_rate_rms_dps": _r(straight_sr_rms),
        "chatter_rev_s": _r(chatter_rev_s, 2),
        "long_jerk_p95_ms3": _r(long_jerk_p95),
      },
    }
