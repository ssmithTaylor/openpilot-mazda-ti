"""Closed-loop VirtualCX5World sensitivity sweeper, 2D interaction analyzer, and anomaly detector.

Includes pure-math Morris Elementary Effects and 2D ANOVA/Sobol interaction estimators so the math
itself can be verified against closed-form analytical oracles in unit tests.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import importlib
import inspect
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence
from unittest.mock import patch

import numpy as np

from . import bootstrap_starpilot_paths
from .common_metrics import DriveMetricsAccumulator, frame_from_world_tick
from .graph_spec import ALL_NODES, EXPECTED_KNOB_METRIC_SIGNS, NodeSpec, sweepable_knobs


# ---------------------------------------------------------------------------
# 1. Pure-Math Sensitivity & Interaction Estimators (Testable Against Oracles)
# ---------------------------------------------------------------------------

def _generate_morris_trajectories(
  bounds: Mapping[str, tuple[float, float]],
  *,
  trajectories: int = 4,
  grid_levels: int = 4,
  seed: int = 42,
  discrete_binary_keys: set[str] | frozenset[str] | None = None,
) -> list[list[tuple[dict[str, float], str | None, float]]]:
  """Generate deterministic Morris trajectories as lists of `(point_dict, stepped_key, actual_step)`.

  The first tuple in each trajectory is the base point `(point_dict, None, 0.0)`. Every subsequent
  tuple perturbs exactly one coordinate `stepped_key` by normalized `actual_step`.
  """
  keys = list(bounds.keys())
  k = len(keys)
  if k == 0:
    return []

  rng = np.random.default_rng(int(seed))
  p = max(2, int(grid_levels))
  # Even p: standard SALib delta = p / (2*(p-1)) (e.g. p=4 -> 2/3, always on-grid).
  # Odd p >= 3: delta = ((p-1)//2) / (p-1) = 0.5, which is always an exact grid multiple
  # and stays on-grid from every grid point including the midpoint u = 0.5.
  if p % 2 == 0:
    delta = p / (2.0 * (p - 1))
  else:
    delta = ((p - 1) // 2) / float(p - 1)
  grid = np.linspace(0.0, 1.0, p)
  binary_keys = frozenset(discrete_binary_keys or ())

  def _denorm(u: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, key in enumerate(keys):
      lo, hi = bounds[key]
      out[key] = float(lo + float(np.clip(u[i], 0.0, 1.0)) * (hi - lo))
    return out

  plans: list[list[tuple[dict[str, float], str | None, float]]] = []
  for _ in range(max(1, int(trajectories))):
    u = np.array(
      [
        float(rng.choice((0.0, 1.0))) if keys[i] in binary_keys else float(rng.choice(grid))
        for i in range(k)
      ],
      dtype=np.float64,
    )
    traj: list[tuple[dict[str, float], str | None, float]] = [(_denorm(u), None, 0.0)]
    order = rng.permutation(k)
    for idx in order:
      i_idx = int(idx)
      key = keys[i_idx]
      u_next = u.copy()
      if key in binary_keys:
        # Exact 0.0 <-> 1.0 binary switch contrast (actual_step = +1.0 or -1.0)
        u_next[i_idx] = 1.0 if u[i_idx] < 0.5 else 0.0
      else:
        can_up = (u[i_idx] + delta) <= (1.0 + 1e-9)
        can_dn = (u[i_idx] - delta) >= -1e-9
        if can_up and can_dn:
          step = +delta if float(rng.random()) < 0.5 else -delta
        elif can_up:
          step = +delta
        elif can_dn:
          step = -delta
        else:
          step = +delta if u[i_idx] < 0.5 else -delta
        u_next[i_idx] = float(np.clip(u[i_idx] + step, 0.0, 1.0))
      actual_step = float(u_next[i_idx] - u[i_idx])
      if abs(actual_step) < 1e-9:
        continue
      traj.append((_denorm(u_next), key, actual_step))
      u = u_next
    plans.append(traj)
  return plans


def _summarize_morris_ees(
  keys: Sequence[str],
  ee_store: Mapping[str, Mapping[str, Sequence[float]]],
) -> dict[str, dict[str, dict[str, float | int | None]]]:
  summary: dict[str, dict[str, dict[str, float | int | None]]] = {}
  for key in keys:
    summary[key] = {}
    for m_id, vals in ee_store.get(key, {}).items():
      if not vals:
        continue
      arr = np.asarray(vals, dtype=np.float64)
      mu = float(np.mean(arr))
      mu_star = float(np.mean(np.abs(arr)))
      sigma: float | None = round(float(np.std(arr, ddof=1)), 6) if arr.size >= 2 else None
      summary[key][m_id] = {
        "mu_signed": round(mu, 6),
        "mu_star": round(mu_star, 6),
        "sigma": sigma,
        "n": int(arr.size),
      }
  return summary


def morris_elementary_effects(
  eval_fn: Callable[[Mapping[str, float]], Mapping[str, float | None]],
  bounds: Mapping[str, tuple[float, float]],
  *,
  trajectories: int = 4,
  grid_levels: int = 4,
  seed: int = 42,
  discrete_binary_keys: set[str] | frozenset[str] | None = None,
) -> dict[str, dict[str, dict[str, float | int | None]]]:
  """Compute standardized Morris Elementary Effects (`mu_signed`, `mu_star`, `sigma`, `n`) per knob/metric.

  All inputs are normalized to [0, 1] so effects across different units (deg, counts, s, gain)
  are directly comparable per full sweep span. Keys in `discrete_binary_keys` are always evaluated
  with exact `0.0 <-> 1.0` contrasts (`|actual_step| == 1.0`). When fewer than 2 samples exist for a
  knob/metric pair, `sigma` is `None`.
  """
  keys = list(bounds.keys())
  if not keys:
    return {}

  plans = _generate_morris_trajectories(
    bounds,
    trajectories=trajectories,
    grid_levels=grid_levels,
    seed=seed,
    discrete_binary_keys=discrete_binary_keys,
  )
  ee_store: dict[str, dict[str, list[float]]] = {key: {} for key in keys}

  for traj in plans:
    if not traj:
      continue
    y_cur = eval_fn(traj[0][0])
    for pt, key, actual_step in traj[1:]:
      assert key is not None
      y_next = eval_fn(pt)
      for m_id, v1 in y_next.items():
        v0 = y_cur.get(m_id)
        if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
          continue
        ee = (float(v1) - float(v0)) / actual_step
        ee_store[key].setdefault(m_id, []).append(ee)
      y_cur = y_next

  return _summarize_morris_ees(keys, ee_store)


def _summarize_pairwise_grid(
  xs: np.ndarray,
  ys: np.ndarray,
  raw_grid: Sequence[Sequence[Mapping[str, float | None]]],
) -> dict[str, Any]:
  n = len(xs)
  metric_ids: set[str] = set()
  for row in raw_grid:
    for res in row:
      metric_ids.update(res.keys())

  metrics_out: dict[str, Any] = {}
  for m_id in sorted(metric_ids):
    mat = np.full((n, n), np.nan, dtype=np.float64)
    for i in range(n):
      for j in range(n):
        v = raw_grid[i][j].get(m_id)
        if v is not None and math.isfinite(v):
          mat[i, j] = float(v)
    if not np.all(np.isfinite(mat)):
      continue
    grand = float(np.mean(mat))
    ss_tot = float(np.sum((mat - grand) ** 2))
    row_means = np.mean(mat, axis=1, keepdims=True)
    col_means = np.mean(mat, axis=0, keepdims=True)
    ss_a = float(np.sum((row_means - grand) ** 2) * n)
    ss_b = float(np.sum((col_means - grand) ** 2) * n)
    inter = mat - row_means - col_means + grand
    ss_ab = float(np.sum(inter ** 2))
    if ss_tot <= 1e-18:
      s1_a = s1_b = s_int = 0.0
    else:
      s1_a = ss_a / ss_tot
      s1_b = ss_b / ss_tot
      s_int = ss_ab / ss_tot
    metrics_out[m_id] = {
      "s1_a": round(float(s1_a), 5),
      "s1_b": round(float(s1_b), 5),
      "s_int": round(float(s_int), 5),
      "st_a": round(float(s1_a + s_int), 5),
      "st_b": round(float(s1_b + s_int), 5),
      "span": round(float(np.max(mat) - np.min(mat)), 6),
      "grid": [[round(float(mat[i, j]), 6) for j in range(n)] for i in range(n)],
    }

  return {
    "xs": [round(float(x), 6) for x in xs],
    "ys": [round(float(y), 6) for y in ys],
    "metrics": metrics_out,
  }


def pairwise_interaction_grid(
  eval_fn: Callable[[float, float], Mapping[str, float | None]],
  bounds_a: tuple[float, float],
  bounds_b: tuple[float, float],
  *,
  grid_n: int = 3,
) -> dict[str, Any]:
  """Exact 2D factorial ANOVA / Sobol variance decomposition (`s1_a`, `s1_b`, `s_int`) on an N x N grid."""
  n = max(2, int(grid_n))
  xs = np.linspace(float(bounds_a[0]), float(bounds_a[1]), n)
  ys = np.linspace(float(bounds_b[0]), float(bounds_b[1]), n)

  raw_grid: list[list[Mapping[str, float | None]]] = []
  for a_val in xs:
    row: list[Mapping[str, float | None]] = []
    for b_val in ys:
      row.append(eval_fn(float(a_val), float(b_val)))
    raw_grid.append(row)

  return _summarize_pairwise_grid(xs, ys, raw_grid)


# ---------------------------------------------------------------------------
# 2. Automatic Bug & Coupling Anomaly Detectors
# ---------------------------------------------------------------------------

_FALLBACK_METRIC_NOISE_FLOORS: dict[str, float] = {
  "straight_y_sd_m": 0.015,
  "straight_y_p95_p05_m": 0.04,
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


def _resolve_metric_noise_floor(metric_id: str) -> float:
  """Return canonical absolute noise floor for `metric_id`, preferring `common_metrics.metric_noise_floor`."""
  try:
    from . import common_metrics as _cm
    fn = getattr(_cm, "metric_noise_floor", None)
    if callable(fn):
      try:
        return float(fn(metric_id))
      except TypeError:
        return float(fn(metric_id, None))
  except Exception:
    pass
  return float(_FALLBACK_METRIC_NOISE_FLOORS.get(metric_id, 0.02))


def compute_pushback_assessment(
  active_mu: float,
  frozen_mu: float,
  *,
  baseline: float | None = None,
  metric_id: str = "",
  active_n: int = 4,
  frozen_n: int = 4,
  min_samples: int = 4,
  pushback_ratio_thresh: float = 0.45,
) -> dict[str, Any]:
  """Assess whether online autotuners materially attenuate or reverse a frozen controller effect.

  Gates against false positives using both sample count (`min(active_n, frozen_n) >= min_samples`)
  and a metric-specific noise floor (`abs(frozen_mu) >= max(3.0 * floor, 0.15 * abs(baseline))`).
  """
  floor = _resolve_metric_noise_floor(metric_id)
  f_mu = float(frozen_mu)
  a_mu = float(active_mu)
  base_abs = abs(float(baseline)) if (baseline is not None and math.isfinite(float(baseline))) else 0.0

  if min(int(active_n), int(frozen_n)) < int(min_samples):
    return {
      "flagged": False,
      "attenuation": None,
      "sign_reversed": False,
      "reason": "insufficient_samples",
      "noise_floor": round(floor, 6),
    }

  min_signal = max(3.0 * floor, 0.15 * base_abs)
  if not (math.isfinite(f_mu) and math.isfinite(a_mu)) or abs(f_mu) < min_signal:
    return {
      "flagged": False,
      "attenuation": None,
      "sign_reversed": False,
      "reason": "below_noise_floor",
      "noise_floor": round(floor, 6),
    }

  attenuation = 1.0 - (abs(a_mu) / max(abs(f_mu), 1e-9))
  sign_reversed = bool((f_mu * a_mu) < 0.0 and abs(a_mu) >= max(floor, 0.03 * base_abs))
  flagged = bool(sign_reversed or attenuation >= float(pushback_ratio_thresh))
  reason: str | None = None
  if sign_reversed:
    reason = "sign_reversed"
  elif flagged:
    reason = "attenuated"

  return {
    "flagged": flagged,
    "attenuation": round(float(attenuation), 4),
    "sign_reversed": sign_reversed,
    "reason": reason,
    "noise_floor": round(floor, 6),
  }


def _expected_direct_or_path_sign(knob_id: str, metric_id: str) -> int:
  """Return physically unambiguous expected sign for `(knob_id, metric_id)`, or 0 if regime-dependent."""
  return int(EXPECTED_KNOB_METRIC_SIGNS.get((knob_id, metric_id), 0))


def detect_anomalies(
  regimes_data: Mapping[str, Any],
  *,
  knob_ids: Sequence[str],
  dead_tol: float = 1e-5,
  pushback_ratio_thresh: float = 0.45,
  min_samples: int = 4,
) -> list[dict[str, Any]]:
  """Inspect multi-regime active-vs-frozen sweep outputs for bugs, dead knobs, sign flips, and pushback."""
  anomalies: list[dict[str, Any]] = []

  # 1. Dead-knob detector across ALL regimes and metrics
  for kid in knob_ids:
    max_rel = 0.0
    any_data = False
    for rname, rdata in regimes_data.items():
      for mode_name in ("frozen", "active"):
        mdata = (rdata.get("modes") or {}).get(mode_name)
        if not mdata:
          continue
        k_morris = (mdata.get("morris") or {}).get(kid) or {}
        base = mdata.get("baseline") or {}
        for m_id, stats in k_morris.items():
          any_data = True
          scale = max(abs(float(base.get(m_id) or 0.0)), 1e-3)
          rel = abs(float(stats.get("mu_star", 0.0))) / scale
          if rel > max_rel:
            max_rel = rel
    if any_data and max_rel <= dead_tol:
      anomalies.append({
        "kind": "dead_knob",
        "severity": "high",
        "knob_id": kid,
        "message": f"Knob {kid!r} had ~zero effect across all swept regimes (max_rel={max_rel:.2e}). Check param wiring or clamping.",
      })

  # 2. Per-regime sign-flip, autotuner pushback, and high nonlinearity checks
  for rname, rdata in regimes_data.items():
    modes = rdata.get("modes") or {}
    frozen = modes.get("frozen")
    active = modes.get("active")

    # Compare active vs frozen for autotuner pushback using noise-floored helper
    if frozen and active:
      f_morris = frozen.get("morris") or {}
      a_morris = active.get("morris") or {}
      base_f = frozen.get("baseline") or {}
      for kid in knob_ids:
        for m_id, f_st in (f_morris.get(kid) or {}).items():
          if m_id.startswith("online_"):
            continue
          a_st = (a_morris.get(kid) or {}).get(m_id)
          if not a_st:
            continue
          f_mu = float(f_st.get("mu_signed", 0.0))
          a_mu = float(a_st.get("mu_signed", 0.0))
          f_n = int(f_st.get("n", min_samples))
          a_n = int(a_st.get("n", min_samples))
          pb = compute_pushback_assessment(
            a_mu,
            f_mu,
            baseline=base_f.get(m_id),
            metric_id=m_id,
            active_n=a_n,
            frozen_n=f_n,
            min_samples=min_samples,
            pushback_ratio_thresh=pushback_ratio_thresh,
          )
          if pb["flagged"]:
            anomalies.append({
              "kind": "autotuner_pushback",
              "severity": "medium",
              "regime": rname,
              "knob_id": kid,
              "metric_id": m_id,
              "frozen_mu": round(f_mu, 5),
              "active_mu": round(a_mu, 5),
              "attenuation": round(float(pb["attenuation"]), 3) if pb["attenuation"] is not None else None,
              "sign_reversed": bool(pb["sign_reversed"]),
              "reason": pb["reason"],
              "noise_floor": pb["noise_floor"],
              "message": (
                f"Autotuner pushback on {kid} -> {m_id} in {rname}: "
                f"frozen={f_mu:+.4f} vs active={a_mu:+.4f}"
              ),
            })

    # Sign-flip & nonlinearity checks on frozen (pure controller physics) or active if frozen absent
    ref_mode = frozen or active
    if not ref_mode:
      continue
    ref_base = ref_mode.get("baseline") or {}
    for kid, m_map in (ref_mode.get("morris") or {}).items():
      for m_id, st in m_map.items():
        mu = float(st.get("mu_signed", 0.0))
        ms = float(st.get("mu_star", 0.0))
        sg_raw = st.get("sigma")
        sg = float(sg_raw) if sg_raw is not None else None
        n_samp = int(st.get("n", 0))
        floor = _resolve_metric_noise_floor(m_id)
        scale = max(abs(float(ref_base.get(m_id) or 0.0)), 0.05)

        exp_sign = _expected_direct_or_path_sign(kid, m_id)
        if exp_sign != 0 and abs(mu) >= 3.0 * floor and abs(mu) / scale >= 0.15 and abs(mu) >= 0.7 * ms:
          if (mu > 0 and exp_sign < 0) or (mu < 0 and exp_sign > 0):
            anomalies.append({
              "kind": "sign_flip",
              "severity": "high",
              "regime": rname,
              "knob_id": kid,
              "metric_id": m_id,
              "expected_sign": exp_sign,
              "observed_mu": round(mu, 5),
              "message": (
                f"Sign flip on {kid} -> {m_id} in {rname}: "
                f"expected {'+' if exp_sign > 0 else '-'} but observed {mu:+.4f}"
              ),
            })

        if (
          sg is not None
          and n_samp >= min_samples
          and ms >= 3.0 * floor
          and ms / scale >= 0.12
          and sg > 0.85 * ms
        ):
          anomalies.append({
            "kind": "strong_interaction",
            "severity": "info",
            "regime": rname,
            "knob_id": kid,
            "metric_id": m_id,
            "mu_star": round(ms, 5),
            "sigma": round(sg, 5),
            "message": f"Strong nonlinearity/interaction for {kid} -> {m_id} in {rname} (sigma={sg:.4f}, mu*={ms:.4f}).",
          })

  # Deduplicate & sort by severity
  sev_order = {"high": 0, "medium": 1, "info": 2}
  anomalies.sort(key=lambda a: (sev_order.get(str(a.get("severity")), 9), str(a.get("kind")), str(a.get("knob_id"))))
  return anomalies


# ---------------------------------------------------------------------------
# 3. VirtualCX5World Execution Engine (Canonical Regimes + Real-Track Support)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RegimeSpec:
  id: str
  label: str
  track_builder: str   # highway | twisty | s_curve | side_streets | wet_hydroplane
  init_speed_mph: float
  rack_stiction_counts: float
  max_duration_s: float
  use_memory: bool = True
  slc_enabled: bool = False
  curve_enabled: bool = True
  curv_noise_std: float = 0.00003
  curve_noise_rel: float = 0.0
  road_mu: float = 1.0
  puddle_severity: float = 0.0
  sas_noise_deg: float = 0.0
  roll_bias_rad: float = 0.0
  left_gain: float = 1.0
  right_gain: float = 1.0
  steer_delay_s: float | None = None
  curv_wander_std: float = 0.0
  curv_wander_tau_s: float = 1.3
  realistic_horizon_noise: bool = False
  horizon_noise_std: float = 0.00020
  low_torque_gain_scale: float = 1.0
  rack_tau_s: float | None = None
  init_lat_delay_s: float | None = None
  init_lat_accel_offset_err: float = 0.0
  a_ego_noise_std: float = 0.0
  long_decel_scale: float = 1.0
  lkas_clear_kph: float = 52.0
  lkas_clear_debounce_s: float = 0.0
  hands_off_torque_noise: bool = False
  dry_wheel_noise_ms: float = 0.0
  imu_z_std: float = 0.005
  sas_can_hz: float = 100.0
  sas_rate_noise_dps: float = 0.0
  steer_limited_ipc_lag: bool = False


DEFAULT_REGIMES: tuple[RegimeSpec, ...] = (
  RegimeSpec(
    "hwy_straight_70", "Highway 70 mph (High Stiction)", "highway", 70.0, 95.0, 45.0,
    use_memory=False, curve_enabled=False, curv_noise_std=0.000045, sas_noise_deg=0.06,
    curv_wander_std=0.00008, curv_wander_tau_s=1.3, realistic_horizon_noise=True,
    horizon_noise_std=0.00020, init_lat_delay_s=0.358, a_ego_noise_std=0.16,
    hands_off_torque_noise=True, dry_wheel_noise_ms=0.05, imu_z_std=0.013,
    sas_can_hz=40.0, sas_rate_noise_dps=2.5, steer_limited_ipc_lag=True,
  ),
  RegimeSpec("commute_twisty_55", "Twisty Commute 55 mph", "twisty", 55.0, 75.0, 95.0, use_memory=True, curve_enabled=True, curve_noise_rel=0.07, sas_noise_deg=0.06),
  RegimeSpec("chained_s_curve_50", "Chained S-Curve 50 mph", "s_curve", 50.0, 75.0, 65.0, use_memory=True, curve_enabled=True, curve_noise_rel=0.07, sas_noise_deg=0.06),
  RegimeSpec(
    "low_speed_lkas_32", "Low-Speed LKAS Cliff (25-40 mph)", "side_streets", 35.0, 75.0, 95.0,
    use_memory=False, slc_enabled=True, curve_enabled=False, sas_noise_deg=0.06,
    lkas_clear_kph=58.0, lkas_clear_debounce_s=1.5,
  ),
  RegimeSpec(
    "twisty_tilted_cold_50", "Twisty Cold + Tilted Mount (50 mph)", "twisty", 50.0, 75.0, 95.0,
    use_memory=True, curve_enabled=True, curv_noise_std=0.000045, curve_noise_rel=0.07,
    sas_noise_deg=0.06, roll_bias_rad=0.026, left_gain=0.90, right_gain=0.86,
    steer_delay_s=0.12, curv_wander_std=0.00008, curv_wander_tau_s=1.3,
    realistic_horizon_noise=True, horizon_noise_std=0.00020, low_torque_gain_scale=0.72,
    rack_tau_s=0.55, init_lat_delay_s=0.358, init_lat_accel_offset_err=0.025,
    a_ego_noise_std=0.16, long_decel_scale=0.90,
    lkas_clear_kph=58.0, lkas_clear_debounce_s=1.5, hands_off_torque_noise=True,
    dry_wheel_noise_ms=0.05, imu_z_std=0.013, sas_can_hz=40.0,
    sas_rate_noise_dps=2.5, steer_limited_ipc_lag=True,
  ),
  RegimeSpec("wet_hydroplane_48", "Wet Road + Hydroplane Puddles (48 mph)", "wet_hydroplane", 48.0, 65.0, 85.0, use_memory=True, curve_enabled=True, curve_noise_rel=0.07, road_mu=0.65, puddle_severity=1.0, sas_noise_deg=0.06),
)

WET_ONLY_KNOB_IDS: frozenset[str] = frozenset((
  "SLIP_WHIP_DAMP_MAX",
  "SLIP_WHIP_RATE_LO",
  "EARLY_ONE_THRESH",
  "EARLY_YAW_BASE",
  "TRACTION_INITIAL_DROP_MPH",
  "road_mu",
  "puddle_severity",
))

QUICK_KNOB_IDS: tuple[str, ...] = (
  "SteerKP",
  "PLANT_KI",
  "FRICTION_TORQUE",
  "PLANT_ANGLE_FLOOR_DEG",
  "CURVE_ENTRY_LEAD_S",
  "TiSteerMax",
  "TiSteerDeltaUp",
  "TiSteerDeltaDown",
  "rack_stiction_counts",
  "SLIP_WHIP_DAMP_MAX",
  "SLIP_WHIP_RATE_LO",
  "EARLY_ONE_THRESH",
  "TRACTION_INITIAL_DROP_MPH",
  "road_mu",
  "puddle_severity",
)

NODE_BY_ID: dict[str, NodeSpec] = {n.id: n for n in ALL_NODES}


def _build_track_for_regime(regime: RegimeSpec):
  from openpilot.starpilot.mazda_ti.preflight import world_physics as wp
  if regime.track_builder == "highway":
    return wp.build_normal_highway_road()
  if regime.track_builder == "twisty":
    return wp.build_commute_twisty_road()
  if regime.track_builder == "s_curve":
    return wp.build_chained_s_curve_road()
  if regime.track_builder == "side_streets":
    return wp.build_side_streets_road()
  if regime.track_builder == "wet_hydroplane":
    return wp.build_wet_hydroplane_road()
  raise ValueError(f"Unknown track_builder={regime.track_builder!r}")


_WORKER_TRACK_CACHE: dict[str, Any] = {}


def _regime_knob_defaults(regime: RegimeSpec, defaults: Mapping[str, float]) -> dict[str, float]:
  """Overlay regime-specific plant/feature settings onto a base knob-defaults map."""
  out = dict(defaults)
  if "rack_stiction_counts" in out:
    out["rack_stiction_counts"] = float(regime.rack_stiction_counts)
  if "road_mu" in out:
    out["road_mu"] = float(regime.road_mu)
  if "puddle_severity" in out:
    out["puddle_severity"] = float(regime.puddle_severity)
  if "curv_noise_std" in out:
    out["curv_noise_std"] = float(regime.curv_noise_std)
  if "curve_noise_rel" in out:
    out["curve_noise_rel"] = float(regime.curve_noise_rel)
  if "sas_noise_deg" in out:
    out["sas_noise_deg"] = float(regime.sas_noise_deg)
  if "TiCurveOn" in out:
    out["TiCurveOn"] = 1.0 if regime.curve_enabled else 0.0
  if "TiSlcOn" in out:
    out["TiSlcOn"] = 1.0 if regime.slc_enabled else 0.0
  return out


def _regime_baseline_inputs(regime: RegimeSpec, regime_defaults: Mapping[str, float]) -> dict[str, float]:
  """Build full regime baseline inputs for every sweepable knob and regime plant/feature state."""
  baseline_inputs: dict[str, float] = {}
  for spec in sweepable_knobs(include_plant=True):
    if spec.default_value is not None:
      baseline_inputs[spec.id] = float(spec.default_value)
    elif spec.sweep_low is not None and spec.sweep_high is not None:
      baseline_inputs[spec.id] = float(0.5 * (spec.sweep_low + spec.sweep_high))
  baseline_inputs.update(regime_defaults)
  baseline_inputs["rack_stiction_counts"] = float(regime.rack_stiction_counts)
  baseline_inputs["road_mu"] = float(regime.road_mu)
  baseline_inputs["puddle_severity"] = float(regime.puddle_severity)
  baseline_inputs["sas_noise_deg"] = float(regime.sas_noise_deg)
  baseline_inputs["curve_noise_rel"] = float(regime.curve_noise_rel)
  baseline_inputs["curv_noise_std"] = float(regime.curv_noise_std)
  baseline_inputs["TiCurveOn"] = 1.0 if regime.curve_enabled else 0.0
  baseline_inputs["TiSlcOn"] = 1.0 if regime.slc_enabled else 0.0
  return baseline_inputs


def _binary_keys_for_bounds(active_bounds: Mapping[str, tuple[float, float]]) -> frozenset[str]:
  out: set[str] = set()
  for k, (lo, hi) in active_bounds.items():
    spec = NODE_BY_ID.get(k)
    if k in ("TiCurveOn", "TiSlcOn") or (spec is not None and spec.unit == "bool" and lo == 0.0 and hi == 1.0):
      out.add(k)
  return frozenset(out)


def run_virtual_cx5_point(
  regime: RegimeSpec,
  knob_values: Mapping[str, float],
  *,
  freeze_online_autotuners: bool = False,
  sas_quantize: bool = True,
  track_override: Any = None,
  base_plant: Any = None,
  base_settings: Any = None,
  seed: int = 0,
  starpilot_root: str | Path | None = None,
  strict_knobs: bool = False,
) -> dict[str, Any]:
  """Execute one deterministic VirtualCX5World run with arbitrary knob overrides and return canonical metrics."""
  param_overrides: dict[str, Any] = {}
  sas_noise_val = (
    float(regime.sas_noise_deg)
    if (base_plant is None or regime.sas_noise_deg > 0.0)
    else float(getattr(base_plant, "sas_noise_deg", 0.0) or 0.0)
  )
  world_kwargs: dict[str, Any] = {
    "init_speed_mph": regime.init_speed_mph,
    "rack_stiction_counts": regime.rack_stiction_counts,
    "use_memory": regime.use_memory,
    "slc_enabled": regime.slc_enabled,
    "curve_enabled": regime.curve_enabled,
    "curv_noise_std": regime.curv_noise_std,
    "curve_noise_rel": float(regime.curve_noise_rel),
    "sas_noise_deg": sas_noise_val,
    "road_mu": float(regime.road_mu),
    "puddle_severity": float(regime.puddle_severity),
    "sas_quantize": bool(sas_quantize),
    "roll_bias_rad": float(regime.roll_bias_rad),
    "left_gain": float(regime.left_gain),
    "right_gain": float(regime.right_gain),
    "freeze_online_autotuners": bool(freeze_online_autotuners),
    "seed": int(seed),
  }
  if regime.roll_bias_rad != 0.0 or regime.init_lat_accel_offset_err != 0.0:
    world_kwargs["init_lat_accel_offset"] = -9.81 * float(regime.roll_bias_rad) + float(regime.init_lat_accel_offset_err)
  if regime.steer_delay_s is not None:
    world_kwargs["steer_delay_s"] = float(regime.steer_delay_s)
  if regime.rack_tau_s is not None:
    world_kwargs["rack_tau_s"] = float(regime.rack_tau_s)
  if regime.curv_wander_std != 0.0:
    world_kwargs["curv_wander_std"] = float(regime.curv_wander_std)
    world_kwargs["curv_wander_tau_s"] = float(regime.curv_wander_tau_s)
  if regime.realistic_horizon_noise:
    world_kwargs["realistic_horizon_noise"] = True
    world_kwargs["horizon_noise_std"] = float(regime.horizon_noise_std)
  if regime.low_torque_gain_scale != 1.0:
    world_kwargs["low_torque_gain_scale"] = float(regime.low_torque_gain_scale)
  if regime.init_lat_delay_s is not None:
    world_kwargs["init_lat_delay_s"] = float(regime.init_lat_delay_s)
  if regime.a_ego_noise_std != 0.0:
    world_kwargs["a_ego_noise_std"] = float(regime.a_ego_noise_std)
  if regime.long_decel_scale != 1.0:
    world_kwargs["long_decel_scale"] = float(regime.long_decel_scale)
  if regime.lkas_clear_kph != 52.0:
    world_kwargs["lkas_clear_kph"] = float(regime.lkas_clear_kph)
  if regime.lkas_clear_debounce_s != 0.0:
    world_kwargs["lkas_clear_debounce_s"] = float(regime.lkas_clear_debounce_s)
  if regime.hands_off_torque_noise:
    world_kwargs["hands_off_torque_noise"] = True
  if regime.dry_wheel_noise_ms != 0.0:
    world_kwargs["dry_wheel_noise_ms"] = float(regime.dry_wheel_noise_ms)
  if regime.imu_z_std != 0.005:
    world_kwargs["imu_z_std"] = float(regime.imu_z_std)
  if regime.sas_can_hz != 100.0:
    world_kwargs["sas_can_hz"] = float(regime.sas_can_hz)
  if regime.sas_rate_noise_dps != 0.0:
    world_kwargs["sas_rate_noise_dps"] = float(regime.sas_rate_noise_dps)
  if regime.steer_limited_ipc_lag:
    world_kwargs["steer_limited_ipc_lag"] = True
  if base_settings is None or "AlwaysOnLateral" not in (getattr(base_settings, "params", None) or {}):
    world_kwargs["aol"] = True
  if base_plant is not None:
    world_kwargs["rlog_plant"] = base_plant
  if base_settings is not None:
    world_kwargs["rlog_settings"] = base_settings

  const_patches: list[tuple[str, str, float]] = []
  latcontrol_attr_overrides: dict[str, float] = {}
  unknown: list[str] = []

  for kid, val in knob_values.items():
    spec = NODE_BY_ID.get(kid)
    if spec is None or not spec.override_target:
      unknown.append(str(kid))
      continue
    tgt = spec.override_target
    if tgt.startswith("param:"):
      pkey = tgt.split(":", 1)[1]
      if pkey in ("TiCurveOn", "TiSlcOn", "SpeedLimitController", "CurveSpeedController") or spec.unit == "bool":
        param_overrides[pkey] = "1" if float(val) >= 0.5 else "0"
      elif pkey in ("TiSteerMax", "TiSteerDeltaUp", "TiSteerDeltaDown", "TiSteerDeltaUpKnee", "TiSteerDeltaUpHigh"):
        param_overrides[pkey] = str(int(round(float(val))))
      else:
        param_overrides[pkey] = str(float(val))
    elif tgt.startswith("world:"):
      kw = tgt.split(":", 1)[1]
      world_kwargs[kw] = float(val)
    elif tgt.startswith("const:"):
      _, mod_name, attr_name = tgt.split(":", 2)
      const_patches.append((mod_name, attr_name, float(val)))
      if attr_name == "FRICTION_TORQUE":
        latcontrol_attr_overrides["friction_torque"] = float(val)
      elif attr_name == "PLANT_ANGLE_FLOOR_DEG":
        latcontrol_attr_overrides["online_angle_floor_deg"] = float(val)

  if strict_knobs and unknown:
    raise ValueError(f"Unknown knob(s): {unknown}")

  bootstrap_starpilot_paths(starpilot_root)
  from openpilot.common.params import Params
  from openpilot.starpilot.mazda_ti.preflight.world_runner import VirtualCX5World

  if param_overrides:
    world_kwargs["param_overrides"] = param_overrides

  # Guard optional Wave-1/2/3 kwargs against older StarPilot checkouts
  _optional_world_kwargs = (
    "curv_wander_std",
    "curv_wander_tau_s",
    "realistic_horizon_noise",
    "horizon_noise_std",
    "low_torque_gain_scale",
    "init_lat_delay_s",
    "a_ego_noise_std",
    "long_decel_scale",
    "long_delay_s",
    "long_tau_s",
    "lkas_clear_kph",
    "lkas_clear_debounce_s",
    "hands_off_torque_noise",
    "dry_wheel_noise_ms",
    "imu_z_std",
    "imu_yaw_noise_std",
    "extrinsics_rpy",
    "sas_can_hz",
    "sas_rate_noise_dps",
    "steer_limited_ipc_lag",
    "init_learned_alpha",
  )
  _init_params = inspect.signature(VirtualCX5World.__init__).parameters
  if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _init_params.values()):
    for _kw in _optional_world_kwargs:
      if _kw not in _init_params:
        world_kwargs.pop(_kw, None)

  acc = DriveMetricsAccumulator(dt_nominal=0.01)

  def _on_tick(tick: Mapping[str, Any]) -> None:
    acc.add(frame_from_world_tick(tick))

  world_kwargs["tick_observer"] = _on_tick

  track = track_override if track_override is not None else _build_track_for_regime(regime)

  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    params = Params(tmpdir)
    params.put_bool("TorqueInterceptorEnabled", True, block=True)
    params.put_bool("RedneckCruise", True, block=True)
    params.put_bool("SoftwareCruiseE2E", True, block=True)
    params.put_bool("CurveSpeedController", bool(regime.curve_enabled), block=True)
    params.put_bool("TiCurveOn", bool(regime.curve_enabled), block=True)

    with ExitStack() as stack:
      for mod_name, attr_name, fval in const_patches:
        mod = importlib.import_module(mod_name)
        stack.enter_context(patch.object(mod, attr_name, fval))

      world = VirtualCX5World(track, params, **world_kwargs)
      for attr, fval in latcontrol_attr_overrides.items():
        setattr(world.latcontrol, attr, fval)
      scorecard = world.run(max_duration_s=regime.max_duration_s)

  cm = acc.finalize()
  cm["ignored_knobs"] = unknown
  cm["scorecard"] = {
    "distance_m": round(float(scorecard.distance_m), 1),
    "duration_s": round(float(scorecard.duration_s), 2),
    "lane_crossings": int(scorecard.lane_crossings),
    "min_curve_clearance_m": round(float(scorecard.min_curve_clearance_m), 4),
    "exit_opposing_p_ticks": int(scorecard.exit_opposing_p_ticks),
    "running_wide_alerts": int(scorecard.running_wide_alerts),
    "max_curve_apex_overspeed_mph": round(float(scorecard.max_curve_apex_overspeed_mph), 2),
    "panda_tx_violations": int(getattr(scorecard, "panda_tx_violations", 0) or 0),
    "steer_limited_pct": round(float(getattr(scorecard, "steer_limited_pct", 0.0) or 0.0), 3),
  }
  return cm


def _worker_eval_cx5_point(
  task: tuple[RegimeSpec, dict[str, float], bool, int, str | None],
) -> dict[str, Any]:
  """Top-level picklable worker evaluating one VirtualCX5World point with per-process track caching."""
  regime, knob_values, freeze_online_autotuners, world_seed, starpilot_root_str = task
  bootstrap_starpilot_paths(starpilot_root_str)
  track = _WORKER_TRACK_CACHE.get(regime.track_builder)
  if track is None:
    track = _build_track_for_regime(regime)
    _WORKER_TRACK_CACHE[regime.track_builder] = track
  return run_virtual_cx5_point(
    regime,
    knob_values,
    freeze_online_autotuners=freeze_online_autotuners,
    track_override=track,
    seed=world_seed,
    starpilot_root=starpilot_root_str,
  )


def run_sensitivity_sweep(
  *,
  mode: str = "quick",
  regimes: Sequence[RegimeSpec] | None = None,
  knob_ids: Sequence[str] | None = None,
  trajectories: int | None = None,
  interaction_pairs: Sequence[tuple[str, str]] | None = None,
  interaction_grid_n: int = 3,
  seed: int = 42,
  starpilot_root: str | Path | None = None,
  workers: int = 1,
) -> dict[str, Any]:
  """Run multi-regime paired Morris screening (active vs. frozen autotuners) + top-pair 2D interactions."""
  bootstrap_starpilot_paths(starpilot_root)

  if regimes is None:
    regimes = (DEFAULT_REGIMES[0], DEFAULT_REGIMES[1], DEFAULT_REGIMES[-1]) if mode == "quick" else DEFAULT_REGIMES
  if knob_ids is None:
    if mode == "quick":
      knob_ids = QUICK_KNOB_IDS
    else:
      knob_ids = tuple(n.id for n in sweepable_knobs(include_plant=True))
  traj_n = int(trajectories) if trajectories is not None else (2 if mode == "quick" else 4)
  resolved_workers = max(1, min(os.cpu_count() or 1, 6)) if int(workers) <= 0 else int(workers)

  bounds: dict[str, tuple[float, float]] = {}
  defaults: dict[str, float] = {}
  for kid in knob_ids:
    spec = NODE_BY_ID[kid]
    assert spec.sweep_low is not None and spec.sweep_high is not None
    bounds[kid] = (float(spec.sweep_low), float(spec.sweep_high))
    defaults[kid] = float(spec.default_value if spec.default_value is not None else 0.5 * (spec.sweep_low + spec.sweep_high))

  # Plan Stage B 2D pairwise interaction surfaces on key coupled pairs (dry + wet hydroplane)
  dry_focus = next((r for r in regimes if r.track_builder == "twisty"), regimes[0])
  wet_focus = next((r for r in regimes if r.track_builder == "wet_hydroplane"), None)
  pair_specs: list[tuple[RegimeSpec, str, str]] = []
  if interaction_pairs is not None:
    for a_id, b_id in interaction_pairs:
      reg_use = wet_focus if (wet_focus is not None and (a_id in WET_ONLY_KNOB_IDS or b_id in WET_ONLY_KNOB_IDS)) else dry_focus
      if a_id in bounds and b_id in bounds:
        pair_specs.append((reg_use, a_id, b_id))
  else:
    dry_candidates = [
      ("SteerKP", "FRICTION_TORQUE"),
      ("PLANT_ANGLE_FLOOR_DEG", "rack_stiction_counts"),
      ("TiSteerDeltaUp", "CURVE_ENTRY_LEAD_S"),
      ("TiSteerMax", "FRICTION_TORQUE"),
    ]
    dry_limit = 2 if mode == "quick" else 4
    for a_id, b_id in dry_candidates:
      if a_id in bounds and b_id in bounds and len(pair_specs) < dry_limit:
        pair_specs.append((dry_focus, a_id, b_id))
    if wet_focus is not None:
      wet_candidates = [
        ("SLIP_WHIP_DAMP_MAX", "TiSteerDeltaDown"),
        ("SteerKP", "SLIP_WHIP_DAMP_MAX"),
        ("FRICTION_TORQUE", "SLIP_WHIP_DAMP_MAX"),
        ("SteerKP", "puddle_severity"),
      ]
      wet_added = 0
      wet_limit = 2 if mode == "quick" else 4
      for a_id, b_id in wet_candidates:
        if a_id in bounds and b_id in bounds and wet_added < wet_limit:
          pair_specs.append((wet_focus, a_id, b_id))
          wet_added += 1

  regimes_out: dict[str, Any] = {}
  interactions_out: list[dict[str, Any]] = []

  if resolved_workers == 1:
    # Deterministic clean sequential execution path
    for r_idx, regime in enumerate(regimes):
      track = _build_track_for_regime(regime)
      regime_defaults = _regime_knob_defaults(regime, defaults)
      baseline_inputs = _regime_baseline_inputs(regime, regime_defaults)
      is_wet_regime = bool(regime.puddle_severity > 0.0 or regime.road_mu < 0.999)
      active_bounds = {
        k: v for k, v in bounds.items()
        if (regime.curve_enabled or k not in ("TiCurveOn", "LATE_SHED_MPH"))
        and (is_wet_regime or k not in WET_ONLY_KNOB_IDS)
      }
      binary_keys = _binary_keys_for_bounds(active_bounds)
      world_seed = int(seed) + r_idx
      # Paired common-random-numbers Morris seed: identical trajectories for frozen & active!
      morris_seed = int(seed) + r_idx * 17
      modes_out: dict[str, Any] = {}
      for freeze in (True, False):
        m_key = "frozen" if freeze else "active"
        base_res = run_virtual_cx5_point(
          regime,
          regime_defaults,
          freeze_online_autotuners=freeze,
          track_override=track,
          seed=world_seed,
          starpilot_root=starpilot_root,
        )

        def _eval(
          kv: Mapping[str, float],
          _reg=regime,
          _trk=track,
          _defs=regime_defaults,
          _frz=freeze,
          _wseed=world_seed,
        ) -> Mapping[str, float | None]:
          merged = dict(_defs)
          merged.update(kv)
          return run_virtual_cx5_point(
            _reg,
            merged,
            freeze_online_autotuners=_frz,
            track_override=_trk,
            seed=_wseed,
            starpilot_root=starpilot_root,
          )["metrics"]

        morris = morris_elementary_effects(
          _eval,
          active_bounds,
          trajectories=traj_n,
          grid_levels=4,
          seed=morris_seed,
          discrete_binary_keys=binary_keys,
        )
        modes_out[m_key] = {
          "baseline": base_res["metrics"],
          "exposure": base_res["exposure"],
          "scorecard": base_res["scorecard"],
          "morris": morris,
        }
      regimes_out[regime.id] = {
        "label": regime.label,
        "init_speed_mph": regime.init_speed_mph,
        "rack_stiction_counts": regime.rack_stiction_counts,
        "sas_noise_deg": float(regime.sas_noise_deg),
        "baseline_inputs": baseline_inputs,
        "modes": modes_out,
      }

    track_cache: dict[str, Any] = {}
    for focus_regime, a_id, b_id in pair_specs:
      if focus_regime.id not in track_cache:
        track_cache[focus_regime.id] = _build_track_for_regime(focus_regime)
      focus_track = track_cache[focus_regime.id]
      reg_defaults = _regime_knob_defaults(focus_regime, defaults)

      def _eval_pair(va: float, vb: float, _reg=focus_regime, _trk=focus_track, _base=reg_defaults, _a=a_id, _b=b_id) -> Mapping[str, float | None]:
        kv = dict(_base)
        kv[_a] = va
        kv[_b] = vb
        return run_virtual_cx5_point(
          _reg,
          kv,
          freeze_online_autotuners=False,
          track_override=_trk,
          seed=seed,
          starpilot_root=starpilot_root,
        )["metrics"]

      grid_res = pairwise_interaction_grid(_eval_pair, bounds[a_id], bounds[b_id], grid_n=interaction_grid_n)
      interactions_out.append({
        "regime": focus_regime.id,
        "knob_a": a_id,
        "knob_b": b_id,
        **grid_res,
      })
  else:
    # Parallel ProcessPoolExecutor sweep: bit-for-bit identical trajectories & pairings as sequential!
    sp_root_str = str(starpilot_root) if starpilot_root is not None else None
    regime_plans: list[dict[str, Any]] = []
    for r_idx, regime in enumerate(regimes):
      regime_defaults = _regime_knob_defaults(regime, defaults)
      baseline_inputs = _regime_baseline_inputs(regime, regime_defaults)
      is_wet_regime = bool(regime.puddle_severity > 0.0 or regime.road_mu < 0.999)
      active_bounds = {
        k: v for k, v in bounds.items()
        if (regime.curve_enabled or k not in ("TiCurveOn", "LATE_SHED_MPH"))
        and (is_wet_regime or k not in WET_ONLY_KNOB_IDS)
      }
      binary_keys = _binary_keys_for_bounds(active_bounds)
      world_seed = int(seed) + r_idx
      morris_seed = int(seed) + r_idx * 17
      plans = _generate_morris_trajectories(
        active_bounds,
        trajectories=traj_n,
        grid_levels=4,
        seed=morris_seed,
        discrete_binary_keys=binary_keys,
      )
      regime_plans.append({
        "r_idx": r_idx,
        "regime": regime,
        "regime_defaults": regime_defaults,
        "baseline_inputs": baseline_inputs,
        "active_bounds": active_bounds,
        "world_seed": world_seed,
        "plans": plans,
      })

    n_grid = max(2, int(interaction_grid_n))
    pair_grids: list[tuple[RegimeSpec, str, str, np.ndarray, np.ndarray, dict[str, float]]] = []
    for focus_regime, a_id, b_id in pair_specs:
      xs = np.linspace(float(bounds[a_id][0]), float(bounds[a_id][1]), n_grid)
      ys = np.linspace(float(bounds[b_id][0]), float(bounds[b_id][1]), n_grid)
      pair_grids.append((focus_regime, a_id, b_id, xs, ys, _regime_knob_defaults(focus_regime, defaults)))

    with ProcessPoolExecutor(max_workers=resolved_workers) as pool:
      base_futs: dict[tuple[int, bool], Any] = {}
      morris_futs: dict[tuple[int, bool, int, int], Any] = {}
      pair_futs: dict[tuple[int, int, int], Any] = {}

      for rp in regime_plans:
        r_idx = rp["r_idx"]
        regime = rp["regime"]
        r_defs = rp["regime_defaults"]
        w_seed = rp["world_seed"]
        for freeze in (True, False):
          base_futs[(r_idx, freeze)] = pool.submit(
            _worker_eval_cx5_point,
            (regime, dict(r_defs), freeze, w_seed, sp_root_str),
          )
          for t_idx, traj in enumerate(rp["plans"]):
            for pt_idx, (pt, _key, _step) in enumerate(traj):
              merged = dict(r_defs)
              merged.update(pt)
              morris_futs[(r_idx, freeze, t_idx, pt_idx)] = pool.submit(
                _worker_eval_cx5_point,
                (regime, merged, freeze, w_seed, sp_root_str),
              )

      for p_idx, (focus_regime, a_id, b_id, xs, ys, reg_defaults) in enumerate(pair_grids):
        for i, va in enumerate(xs):
          for j, vb in enumerate(ys):
            kv = dict(reg_defaults)
            kv[a_id] = float(va)
            kv[b_id] = float(vb)
            pair_futs[(p_idx, i, j)] = pool.submit(
              _worker_eval_cx5_point,
              (focus_regime, kv, False, int(seed), sp_root_str),
            )

      for rp in regime_plans:
        r_idx = rp["r_idx"]
        regime = rp["regime"]
        active_keys = list(rp["active_bounds"].keys())
        modes_out: dict[str, Any] = {}
        for freeze in (True, False):
          m_key = "frozen" if freeze else "active"
          base_res = base_futs[(r_idx, freeze)].result()
          ee_store: dict[str, dict[str, list[float]]] = {k: {} for k in active_keys}
          for t_idx, traj in enumerate(rp["plans"]):
            if not traj:
              continue
            y_cur = morris_futs[(r_idx, freeze, t_idx, 0)].result()["metrics"]
            for pt_idx in range(1, len(traj)):
              _pt, key, actual_step = traj[pt_idx]
              assert key is not None
              y_next = morris_futs[(r_idx, freeze, t_idx, pt_idx)].result()["metrics"]
              for m_id, v1 in y_next.items():
                v0 = y_cur.get(m_id)
                if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
                  continue
                ee = (float(v1) - float(v0)) / actual_step
                ee_store[key].setdefault(m_id, []).append(ee)
              y_cur = y_next
          modes_out[m_key] = {
            "baseline": base_res["metrics"],
            "exposure": base_res["exposure"],
            "scorecard": base_res["scorecard"],
            "morris": _summarize_morris_ees(active_keys, ee_store),
          }
        regimes_out[regime.id] = {
          "label": regime.label,
          "init_speed_mph": regime.init_speed_mph,
          "rack_stiction_counts": regime.rack_stiction_counts,
          "sas_noise_deg": float(regime.sas_noise_deg),
          "baseline_inputs": rp["baseline_inputs"],
          "modes": modes_out,
        }

      for p_idx, (focus_regime, a_id, b_id, xs, ys, _reg_defaults) in enumerate(pair_grids):
        raw_grid = [
          [pair_futs[(p_idx, i, j)].result()["metrics"] for j in range(n_grid)]
          for i in range(n_grid)
        ]
        grid_res = _summarize_pairwise_grid(xs, ys, raw_grid)
        interactions_out.append({
          "regime": focus_regime.id,
          "knob_a": a_id,
          "knob_b": b_id,
          **grid_res,
        })

  anomalies = detect_anomalies(regimes_out, knob_ids=knob_ids)

  return {
    "schema_version": 1,
    "mode": mode,
    "seed": int(seed),
    "trajectories": traj_n,
    "knobs": list(knob_ids),
    "regimes": regimes_out,
    "interactions": interactions_out,
    "anomalies": anomalies,
  }
