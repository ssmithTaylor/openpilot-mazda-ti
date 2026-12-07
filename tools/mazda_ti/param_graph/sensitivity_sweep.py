"""Closed-loop VirtualCX5World sensitivity sweeper, 2D interaction analyzer, and anomaly detector.

Includes pure-math Morris Elementary Effects and 2D ANOVA/Sobol interaction estimators so the math
itself can be verified against closed-form analytical oracles in unit tests.
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import tempfile
from typing import Any, Callable, Mapping, Sequence
from unittest.mock import patch

import numpy as np

from . import bootstrap_starpilot_paths
from .common_metrics import METRIC_BY_ID, metrics_from_world_ticks
from .graph_spec import ALL_NODES, EXPECTED_KNOB_METRIC_SIGNS, NodeSpec, STRUCTURAL_EDGES, build_graph_dict, sweepable_knobs


# ---------------------------------------------------------------------------
# 1. Pure-Math Sensitivity & Interaction Estimators (Testable Against Oracles)
# ---------------------------------------------------------------------------

def morris_elementary_effects(
  eval_fn: Callable[[Mapping[str, float]], Mapping[str, float | None]],
  bounds: Mapping[str, tuple[float, float]],
  *,
  trajectories: int = 4,
  grid_levels: int = 4,
  seed: int = 42,
) -> dict[str, dict[str, dict[str, float]]]:
  """Compute standardized Morris Elementary Effects (`mu_signed`, `mu_star`, `sigma`, `n`) per knob/metric.

  All inputs are normalized to [0, 1] so effects across different units (deg, counts, s, gain)
  are directly comparable per full sweep span.
  """
  keys = list(bounds.keys())
  k = len(keys)
  if k == 0:
    return {}

  rng = np.random.default_rng(int(seed))
  p = max(2, int(grid_levels))
  delta = p / (2.0 * (p - 1)) if p % 2 == 0 else (p + 1) / (2.0 * p)
  grid = np.linspace(0.0, 1.0, p)

  def _denorm(u: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    for i, key in enumerate(keys):
      lo, hi = bounds[key]
      out[key] = float(lo + float(np.clip(u[i], 0.0, 1.0)) * (hi - lo))
    return out

  ee_store: dict[str, dict[str, list[float]]] = {key: {} for key in keys}

  for _ in range(max(1, int(trajectories))):
    # Pick random base point on grid where +/- delta stays inside [0, 1]
    u = np.array([float(rng.choice(grid)) for _ in range(k)], dtype=np.float64)
    y_cur = eval_fn(_denorm(u))
    order = rng.permutation(k)
    for idx in order:
      key = keys[int(idx)]
      u_next = u.copy()
      if u[idx] + delta <= 1.0 + 1e-9:
        step = +delta
      elif u[idx] - delta >= -1e-9:
        step = -delta
      else:
        step = +delta if u[idx] < 0.5 else -delta
      u_next[idx] = float(np.clip(u[idx] + step, 0.0, 1.0))
      actual_step = u_next[idx] - u[idx]
      if abs(actual_step) < 1e-9:
        continue
      y_next = eval_fn(_denorm(u_next))
      for m_id, v1 in y_next.items():
        v0 = y_cur.get(m_id)
        if v0 is None or v1 is None or not (math.isfinite(v0) and math.isfinite(v1)):
          continue
        ee = (float(v1) - float(v0)) / actual_step
        ee_store[key].setdefault(m_id, []).append(ee)
      u = u_next
      y_cur = y_next

  summary: dict[str, dict[str, dict[str, float]]] = {}
  for key in keys:
    summary[key] = {}
    for m_id, vals in ee_store[key].items():
      if not vals:
        continue
      arr = np.asarray(vals, dtype=np.float64)
      mu = float(np.mean(arr))
      mu_star = float(np.mean(np.abs(arr)))
      sigma = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
      summary[key][m_id] = {
        "mu_signed": round(mu, 6),
        "mu_star": round(mu_star, 6),
        "sigma": round(sigma, 6),
        "n": int(arr.size),
      }
  return summary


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
  metric_ids: set[str] = set()
  for a_val in xs:
    row: list[Mapping[str, float | None]] = []
    for b_val in ys:
      res = eval_fn(float(a_val), float(b_val))
      row.append(res)
      metric_ids.update(res.keys())
    raw_grid.append(row)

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


# ---------------------------------------------------------------------------
# 2. Automatic Bug & Coupling Anomaly Detectors
# ---------------------------------------------------------------------------

def _expected_direct_or_path_sign(knob_id: str, metric_id: str) -> int:
  """Return physically unambiguous expected sign for `(knob_id, metric_id)`, or 0 if regime-dependent."""
  return int(EXPECTED_KNOB_METRIC_SIGNS.get((knob_id, metric_id), 0))


def detect_anomalies(
  regimes_data: Mapping[str, Any],
  *,
  knob_ids: Sequence[str],
  dead_tol: float = 1e-5,
  pushback_ratio_thresh: float = 0.45,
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

    # Compare active vs frozen for autotuner pushback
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
          scale = max(abs(float(base_f.get(m_id) or 0.0)), 0.05)
          f_mu = float(f_st.get("mu_signed", 0.0))
          a_mu = float(a_st.get("mu_signed", 0.0))
          if abs(f_mu) / scale < 0.08:
            continue
          reversed_sign = (f_mu * a_mu) < 0.0 and abs(a_mu) / scale >= 0.03
          attenuation = 1.0 - (abs(a_mu) / max(abs(f_mu), 1e-9))
          if reversed_sign or attenuation >= pushback_ratio_thresh:
            anomalies.append({
              "kind": "autotuner_pushback",
              "severity": "medium",
              "regime": rname,
              "knob_id": kid,
              "metric_id": m_id,
              "frozen_mu": round(f_mu, 5),
              "active_mu": round(a_mu, 5),
              "attenuation": round(attenuation, 3),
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
        sg = float(st.get("sigma", 0.0))
        scale = max(abs(float(ref_base.get(m_id) or 0.0)), 0.05)

        exp_sign = _expected_direct_or_path_sign(kid, m_id)
        if exp_sign != 0 and abs(mu) / scale >= 0.15 and abs(mu) >= 0.7 * ms:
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

        if ms / scale >= 0.12 and sg > 0.85 * ms and st.get("n", 0) >= 2:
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


DEFAULT_REGIMES: tuple[RegimeSpec, ...] = (
  RegimeSpec("hwy_straight_70", "Highway 70 mph (High Stiction)", "highway", 70.0, 95.0, 45.0, use_memory=False, curve_enabled=False),
  RegimeSpec("commute_twisty_55", "Twisty Commute 55 mph", "twisty", 55.0, 75.0, 95.0, use_memory=True, curve_enabled=True, curve_noise_rel=0.07),
  RegimeSpec("chained_s_curve_50", "Chained S-Curve 50 mph", "s_curve", 50.0, 75.0, 65.0, use_memory=True, curve_enabled=True, curve_noise_rel=0.07),
  RegimeSpec("low_speed_lkas_32", "Low-Speed LKAS Cliff (25-40 mph)", "side_streets", 35.0, 75.0, 55.0, use_memory=False, curve_enabled=False),
  RegimeSpec("wet_hydroplane_48", "Wet Road + Hydroplane Puddles (48 mph)", "wet_hydroplane", 48.0, 65.0, 85.0, use_memory=True, curve_enabled=True, curve_noise_rel=0.07, road_mu=0.65, puddle_severity=1.0),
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
) -> dict[str, Any]:
  """Execute one deterministic VirtualCX5World run with arbitrary knob overrides and return canonical metrics."""
  bootstrap_starpilot_paths(starpilot_root)
  from openpilot.common.params import Params
  from openpilot.starpilot.mazda_ti.preflight.world_runner import VirtualCX5World

  param_overrides: dict[str, Any] = {}
  world_kwargs: dict[str, Any] = {
    "init_speed_mph": regime.init_speed_mph,
    "rack_stiction_counts": regime.rack_stiction_counts,
    "use_memory": regime.use_memory,
    "slc_enabled": regime.slc_enabled,
    "curve_enabled": regime.curve_enabled,
    "curv_noise_std": regime.curv_noise_std,
    "curve_noise_rel": float(regime.curve_noise_rel),
    "road_mu": float(regime.road_mu),
    "puddle_severity": float(regime.puddle_severity),
    "sas_quantize": bool(sas_quantize),
    "freeze_online_autotuners": bool(freeze_online_autotuners),
    "seed": int(seed),
  }
  if base_plant is not None:
    world_kwargs["rlog_plant"] = base_plant
  if base_settings is not None:
    world_kwargs["rlog_settings"] = base_settings

  const_patches: list[tuple[str, str, float]] = []
  latcontrol_attr_overrides: dict[str, float] = {}

  for kid, val in knob_values.items():
    spec = NODE_BY_ID.get(kid)
    if spec is None or not spec.override_target:
      continue
    tgt = spec.override_target
    if tgt.startswith("param:"):
      pkey = tgt.split(":", 1)[1]
      if pkey == "TiCurveOn":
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

  if param_overrides:
    world_kwargs["param_overrides"] = param_overrides

  ticks: list[dict[str, Any]] = []
  world_kwargs["tick_observer"] = ticks.append

  track = track_override if track_override is not None else _build_track_for_regime(regime)

  with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
    params = Params(tmpdir)
    params.put_bool("TorqueInterceptorEnabled", True, block=True)
    params.put_bool("RedneckCruise", True, block=True)
    params.put_bool("SoftwareCruiseE2E", True, block=True)
    params.put_bool("CurveSpeedController", bool(regime.curve_enabled), block=True)
    params.put_bool("TiCurveOn", bool(regime.curve_enabled), block=True)
    params.put_bool("AlwaysOnLateral", True, block=True)

    with ExitStack() as stack:
      for mod_name, attr_name, fval in const_patches:
        mod = importlib.import_module(mod_name)
        stack.enter_context(patch.object(mod, attr_name, fval))

      world = VirtualCX5World(track, params, **world_kwargs)
      for attr, fval in latcontrol_attr_overrides.items():
        setattr(world.latcontrol, attr, fval)
      scorecard = world.run(max_duration_s=regime.max_duration_s)

  cm = metrics_from_world_ticks(ticks)
  cm["scorecard"] = {
    "distance_m": round(float(scorecard.distance_m), 1),
    "duration_s": round(float(scorecard.duration_s), 2),
    "lane_crossings": int(scorecard.lane_crossings),
    "min_curve_clearance_m": round(float(scorecard.min_curve_clearance_m), 4),
    "exit_opposing_p_ticks": int(scorecard.exit_opposing_p_ticks),
    "running_wide_alerts": int(scorecard.running_wide_alerts),
    "max_curve_apex_overspeed_mph": round(float(scorecard.max_curve_apex_overspeed_mph), 2),
  }
  return cm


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
) -> dict[str, Any]:
  """Run multi-regime Morris screening (active vs. frozen autotuners) + top-pair 2D interactions."""
  bootstrap_starpilot_paths(starpilot_root)

  if regimes is None:
    regimes = (DEFAULT_REGIMES[0], DEFAULT_REGIMES[1], DEFAULT_REGIMES[-1]) if mode == "quick" else DEFAULT_REGIMES
  if knob_ids is None:
    if mode == "quick":
      knob_ids = QUICK_KNOB_IDS
    else:
      knob_ids = tuple(n.id for n in sweepable_knobs(include_plant=True))
  traj_n = int(trajectories) if trajectories is not None else (2 if mode == "quick" else 4)

  bounds: dict[str, tuple[float, float]] = {}
  defaults: dict[str, float] = {}
  for kid in knob_ids:
    spec = NODE_BY_ID[kid]
    assert spec.sweep_low is not None and spec.sweep_high is not None
    bounds[kid] = (float(spec.sweep_low), float(spec.sweep_high))
    defaults[kid] = float(spec.default_value if spec.default_value is not None else 0.5 * (spec.sweep_low + spec.sweep_high))

  regimes_out: dict[str, Any] = {}
  for r_idx, regime in enumerate(regimes):
    track = _build_track_for_regime(regime)
    regime_defaults = dict(defaults)
    if "rack_stiction_counts" in regime_defaults:
      regime_defaults["rack_stiction_counts"] = float(regime.rack_stiction_counts)
    if "road_mu" in regime_defaults:
      regime_defaults["road_mu"] = float(regime.road_mu)
    if "puddle_severity" in regime_defaults:
      regime_defaults["puddle_severity"] = float(regime.puddle_severity)
    is_wet_regime = bool(regime.puddle_severity > 0.0 or regime.road_mu < 0.999)
    modes_out: dict[str, Any] = {}
    for freeze in (True, False):
      m_key = "frozen" if freeze else "active"
      base_res = run_virtual_cx5_point(
        regime,
        regime_defaults,
        freeze_online_autotuners=freeze,
        track_override=track,
        seed=seed + r_idx,
        starpilot_root=starpilot_root,
      )
      # Only sweep knobs active in this regime (skip TiCurveOn/LATE_SHED_MPH if curve_enabled is False;
      # skip wet/hydroplane knobs on dry regimes where slip_inhibit never fires)
      active_bounds = {
        k: v for k, v in bounds.items()
        if (regime.curve_enabled or k not in ("TiCurveOn", "LATE_SHED_MPH"))
        and (is_wet_regime or k not in WET_ONLY_KNOB_IDS)
      }

      def _eval(kv: Mapping[str, float]) -> Mapping[str, float | None]:
        merged = dict(regime_defaults)
        merged.update(kv)
        return run_virtual_cx5_point(
          regime,
          merged,
          freeze_online_autotuners=freeze,
          track_override=track,
          seed=seed + r_idx,
          starpilot_root=starpilot_root,
        )["metrics"]

      morris = morris_elementary_effects(
        _eval,
        active_bounds,
        trajectories=traj_n,
        grid_levels=4,
        seed=seed + r_idx * 17 + (0 if freeze else 101),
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
      "modes": modes_out,
    }

  # Stage B: 2D pairwise interaction surfaces on key coupled pairs (dry + wet hydroplane)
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

  interactions_out: list[dict[str, Any]] = []
  track_cache: dict[str, Any] = {}
  for focus_regime, a_id, b_id in pair_specs:
    if focus_regime.id not in track_cache:
      track_cache[focus_regime.id] = _build_track_for_regime(focus_regime)
    focus_track = track_cache[focus_regime.id]
    reg_defaults = dict(defaults)
    if "rack_stiction_counts" in reg_defaults:
      reg_defaults["rack_stiction_counts"] = float(focus_regime.rack_stiction_counts)
    if "road_mu" in reg_defaults:
      reg_defaults["road_mu"] = float(focus_regime.road_mu)
    if "puddle_severity" in reg_defaults:
      reg_defaults["puddle_severity"] = float(focus_regime.puddle_severity)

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

  anomalies = detect_anomalies(regimes_out, knob_ids=knob_ids)

  return {
    "schema_version": 1,
    "mode": mode,
    "seed": int(seed),
    "trajectories": traj_n,
    "knobs": list(knob_ids),
    "graph": build_graph_dict(),
    "regimes": regimes_out,
    "interactions": interactions_out,
    "anomalies": anomalies,
  }
