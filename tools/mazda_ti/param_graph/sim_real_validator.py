"""Sim-to-real digital-twin calibration, differential validation (Delta_sim vs Delta_real), and fault localization.

Strictly respects the Mazda CX-5 TI evidence boundaries:
  - Always records SHA-256 source_lock hashes of input rlogs.
  - Audits confounders (speed shift, stiction/temperature drift, driving model change, road load).
  - Never promotes `confounded` or `plant_drifted` pairs to `verified` confidence.
  - Zero GPS coordinates, LAN IPs, dongle IDs, VINs, or tokens in any output.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from . import bootstrap_starpilot_paths, graph_spec as _graph_spec
from .common_metrics import (
  CAR_HALF_WIDTH_M,
  DriveMetricsAccumulator,
  METRIC_BY_ID,
  MPH,
  TelemetryFrame,
  expand_rlog_inputs,
  iter_decoded_rlog_frames,
  metric_noise_floor,
  metrics_from_rlogs,
)
from .sensitivity_sweep import RegimeSpec, run_virtual_cx5_point

NODE_BY_ID = getattr(_graph_spec, "NODE_BY_ID", {n.id: n for n in _graph_spec.ALL_NODES})

# Backward-compatible alias for callers importing `_metric_noise_floor` from this module
_metric_noise_floor = metric_noise_floor

_SEG_PAIR_RE = re.compile(r"^(.*)--(\d+)$")


def check_segment_contiguity(paths: Sequence[Path]) -> dict[str, Any]:
  """Verify whether a list of rlog/qlog segment paths forms a single contiguous segment sequence.

  Never emits raw paths or route identifiers — returns only segment numbers, gap status, and
  privacy-safe 8-char SHA-256 route hashes. Sets `contiguous = False` if more than one distinct
  route prefix is mixed, even if segment numbers happen to be consecutive.
  """
  if not paths:
    return {"contiguous": True, "segment_numbers": [], "gaps": [], "route_hashes": [], "mixed_routes": False}

  seg_nums: list[int] = []
  route_hashes: list[str] = []
  seen_hashes: set[str] = set()

  for p in paths:
    m = _SEG_PAIR_RE.match(p.parent.name)
    if not m:
      stem = p.name
      if stem.endswith(".zst"):
        stem = stem[:-4]
      if stem.endswith((".rlog", ".qlog")):
        stem = stem.rsplit(".", 1)[0]
      m = _SEG_PAIR_RE.match(stem)
    if m:
      route_prefix, seg_str = m.group(1), m.group(2)
      seg_nums.append(int(seg_str))
      rh = hashlib.sha256(route_prefix.encode("utf-8")).hexdigest()[:8]
      if rh not in seen_hashes:
        seen_hashes.add(rh)
        route_hashes.append(rh)

  mixed_routes = len(route_hashes) > 1
  if len(paths) == 1:
    return {
      "contiguous": True,
      "segment_numbers": seg_nums,
      "gaps": [],
      "route_hashes": route_hashes,
      "mixed_routes": False,
    }
  if len(seg_nums) != len(paths):
    return {
      "contiguous": not mixed_routes,
      "segment_numbers": seg_nums,
      "gaps": [],
      "route_hashes": route_hashes,
      "mixed_routes": mixed_routes,
      "note": "unnumbered_segments",
    }

  gaps: list[tuple[int, int]] = []
  for a, b in zip(seg_nums, seg_nums[1:]):
    if b != a + 1:
      gaps.append((a, b))
  return {
    "contiguous": (len(gaps) == 0) and (not mixed_routes),
    "segment_numbers": seg_nums,
    "gaps": gaps,
    "route_hashes": route_hashes,
    "mixed_routes": mixed_routes,
  }


def compute_open_loop_command_deltas(
  rlog_paths: Iterable[str | Path],
  params_a: Mapping[str, Any],
  params_b: Mapping[str, Any],
  *,
  max_frames: int = 12000,
  starpilot_root: str | Path | None = None,
) -> dict[str, float]:
  """Fixed-motion command replay of recorded rlog frames through real LatControlTorque + TI limiters.

  Used by the 3-way fault localizer to separate controller/param-wiring bugs from VirtualCX5World
  physics/vision gaps whenever Delta_sim disagrees with Delta_real.
  """
  bootstrap_starpilot_paths(starpilot_root)
  from types import SimpleNamespace
  import zstandard as zstd
  from opendbc.car.lateral import apply_ti_steer_torque_limits
  from opendbc.car.mazda.interface import CarInterface
  from opendbc.car.mazda.values import CarControllerParams
  from opendbc.car.vehicle_model import VehicleModel
  from openpilot.cereal import log
  from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
  from openpilot.starpilot.mazda_ti.preflight.virtual_cx5 import build_mazda_cx5_ti_cp

  paths = expand_rlog_inputs(rlog_paths)
  if not paths:
    return {}

  def _make_arm(p_cfg: Mapping[str, Any]):
    cp = build_mazda_cx5_ti_cp(sw_cruise=True, aol=True).as_reader()
    ci = CarInterface(cp)
    vm = VehicleModel(cp)
    use_pruned = bool(p_cfg.get("MazdaTiPrunedControl", True))
    lac = LatControlTorque(cp, ci, 0.01, pruned_control=use_pruned)
    if use_pruned and (
      not bool(getattr(lac, "pruned_control_enabled", False))
      or getattr(lac, "pruned_controller", None) is None
    ):
      raise RuntimeError(
        "sim_real_validator: LatControlTorque did not activate production MazdaTiPrunedController "
        f"(pruned_control_enabled={getattr(lac, 'pruned_control_enabled', None)!r})"
      )
    ccp = CarControllerParams(cp)
    kp = float(p_cfg.get("SteerKP", 0.50))
    lac.pid._k_p = [[0.0], [min(max(kp, 0.2), 1.5)]]
    ti_max = int(round(float(p_cfg.get("TiSteerMax", 600.0))))
    ccp.TI_STEER_MAX = max(100, min(800, ti_max))
    lac.plant_ti_steer_max = float(ccp.TI_STEER_MAX)
    if getattr(lac, "plant", None) is not None:
      lac.plant.set_ti_steer_max(float(ccp.TI_STEER_MAX))
    if "TiSteerDeltaUp" in p_cfg:
      ccp.TI_STEER_DELTA_UP = max(1, min(15, int(round(float(p_cfg["TiSteerDeltaUp"])))))
    if "TiSteerDeltaDown" in p_cfg:
      ccp.TI_STEER_DELTA_DOWN = max(10, min(100, int(round(float(p_cfg["TiSteerDeltaDown"])))))
    return {
      "vm": vm, "lac": lac, "ccp": ccp, "ti_last": 0,
      "active": 0, "sat": 0, "rate_lim": 0, "breaker": 0,
      "str_ticks": 0, "str_rev": 0, "prev_cmd": None, "prev_sgn": 0,
      "str_steps": [], "curve_i": [],
    }

  arm_a = _make_arm(params_a)
  arm_b = _make_arm(params_b)

  dctx = zstd.ZstdDecompressor()
  frames = 0
  lat_act = False
  des_curv = 0.0
  lat_delay = 0.20
  vp = SimpleNamespace(roll=0.0, angleOffsetDeg=0.0, stiffnessFactor=1.0, steerRatio=15.5)
  mt = SimpleNamespace(lkasBlocked=False, lkasEffective=0.0, tiActive=True, columnTorque=0.0)

  for path in paths:
    if frames >= max_frames:
      break
    with path.open("rb") as fh:
      raw = dctx.stream_reader(fh).read() if path.suffix == ".zst" else fh.read()
    for ev in log.Event.read_multiple_bytes(raw):
      if frames >= max_frames:
        break
      w = ev.which()
      if w == "carControl":
        lat_act = bool(ev.carControl.latActive)
      elif w == "controlsState":
        dc = float(getattr(ev.controlsState, "desiredCurvature", float("nan")))
        if math.isfinite(dc):
          des_curv = dc
      elif w == "lateralDelay":
        ld = float(getattr(ev.lateralDelay, "lateralDelay", float("nan")))
        if math.isfinite(ld) and 0.02 <= ld <= 1.0:
          lat_delay = ld
      elif w in ("liveParameters", "vehicleParameters"):
        obj = getattr(ev, w)
        r = float(getattr(obj, "roll", 0.0))
        ao = float(getattr(obj, "angleOffsetDeg", 0.0))
        sr = float(getattr(obj, "steerRatio", 15.5))
        sf = float(getattr(obj, "stiffnessFactor", 1.0))
        if math.isfinite(r) and math.isfinite(ao):
          vp = SimpleNamespace(roll=r, angleOffsetDeg=ao, stiffnessFactor=sf if math.isfinite(sf) else 1.0, steerRatio=sr if math.isfinite(sr) else 15.5)
      elif w == "starpilotCarState":
        m_ti = getattr(ev.starpilotCarState, "mazdaTi", None)
        if m_ti is not None:
          mt = SimpleNamespace(
            lkasBlocked=bool(getattr(m_ti, "lkasBlocked", False)),
            lkasEffective=float(getattr(m_ti, "lkasEffective", 0.0) or 0.0),
            tiActive=bool(getattr(m_ti, "tiActive", True)),
            columnTorque=float(getattr(m_ti, "columnTorque", 0.0) or 0.0),
          )
      elif w == "carState":
        cs = ev.carState
        v = float(cs.vEgo)
        des_la = des_curv * (v ** 2)
        for arm in (arm_a, arm_b):
          arm["vm"].update_params(max(vp.stiffnessFactor, 0.1), max(vp.steerRatio, 0.1))
          req_tq, _, lac_log = arm["lac"].update(lat_act, cs, arm["vm"], vp, False, des_curv, False, lat_delay, mazda_ti=mt)
          req_tq = float(max(-1.0, min(1.0, req_tq)))
          if lat_act:
            ti_new = int(round(req_tq * arm["ccp"].TI_STEER_MAX))
            ti_app = apply_ti_steer_torque_limits(ti_new, arm["ti_last"], cs.steeringTorque, arm["ccp"])
            arm["ti_last"] = int(ti_app)
            app_tq = ti_app / max(arm["ccp"].TI_STEER_MAX, 1)
            arm["active"] += 1
            if bool(lac_log.saturated):
              arm["sat"] += 1
            if abs(ti_new - ti_app) > 1:
              arm["rate_lim"] += 1
            if abs(float(arm["lac"].plant_diag.get("breakerBoost", 0.0))) > 2.0:
              arm["breaker"] += 1
            if not cs.steeringPressed and abs(des_la) >= 0.6:
              arm["curve_i"].append(abs(float(lac_log.i)))
            if not cs.steeringPressed and v >= 18.0 and abs(float(cs.steeringAngleDeg)) < 3.5:
              arm["str_ticks"] += 1
              if arm["prev_cmd"] is not None:
                dcmd = app_tq - arm["prev_cmd"]
                arm["str_steps"].append(dcmd * arm["ccp"].TI_STEER_MAX)
                if abs(dcmd) > 0.015:
                  sgn = 1 if dcmd > 0.0 else -1
                  if arm["prev_sgn"] != 0 and sgn == -arm["prev_sgn"]:
                    arm["str_rev"] += 1
                  arm["prev_sgn"] = sgn
              arm["prev_cmd"] = app_tq
            else:
              arm["prev_cmd"] = None
              arm["prev_sgn"] = 0
          else:
            arm["ti_last"] = 0
            arm["prev_cmd"] = None
            arm["prev_sgn"] = 0
        frames += 1

  def _summarize(arm):
    n_act = max(1, arm["active"])
    str_s = max(arm["str_ticks"] * 0.01, 1e-6)
    steps = np.asarray(arm["str_steps"], dtype=np.float64) if arm["str_steps"] else np.array([], dtype=np.float64)
    ci = np.asarray(arm["curve_i"], dtype=np.float64) if arm["curve_i"] else np.array([], dtype=np.float64)
    return {
      "active_saturated_pct": 100.0 * arm["sat"] / n_act,
      "rate_limited_pct": 100.0 * arm["rate_lim"] / n_act,
      "breaker_active_pct": 100.0 * arm["breaker"] / n_act,
      "straight_chatter_rev_s": (arm["str_rev"] / str_s) if arm["str_ticks"] >= 10 else 0.0,
      "straight_cmd_hi_hz_rms": float(np.sqrt(np.mean(steps * steps))) if steps.size >= 10 else 0.0,
      "curve_i_peak_abs": float(np.percentile(ci, 99)) if ci.size >= 10 else 0.0,
    }

  sa = _summarize(arm_a)
  sb = _summarize(arm_b)
  return {k: round(sb[k] - sa[k], 5) for k in sa}


def _sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as fh:
    while True:
      chunk = fh.read(1024 * 1024)
      if not chunk:
        break
      h.update(chunk)
  return h.hexdigest()


def _source_lock(paths: Sequence[Path]) -> dict[str, Any]:
  """Privacy-safe input lock: anonymized segment hashes (never raw paths containing dongle IDs)."""
  return {
    "segment_count": len(paths),
    "segment_sha256": [_sha256_file(p)[:16] for p in paths],
  }


def score_baseline_parity(
  real_metrics: Mapping[str, float | None],
  sim_metrics: Mapping[str, float | None],
) -> dict[str, Any]:
  """Compare single-drive real metrics against digital-twin VirtualCX5World metrics."""
  per_metric: dict[str, Any] = {}
  good = moderate = divergent = 0

  for m_id in METRIC_BY_ID:
    r = real_metrics.get(m_id)
    s = sim_metrics.get(m_id)
    if r is None or s is None or not (math.isfinite(r) and math.isfinite(s)):
      per_metric[m_id] = {"real": r, "sim": s, "abs_err": None, "rel_err": None, "grade": "unavailable"}
      continue
    r_f, s_f = float(r), float(s)
    abs_err = s_f - r_f
    scale = max(abs(r_f), _metric_noise_floor(m_id, r_f) * 2.0)
    rel_err = abs(abs_err) / scale
    if rel_err <= 0.25 or abs(abs_err) <= _metric_noise_floor(m_id, r_f):
      grade = "good"
      good += 1
    elif rel_err <= 0.60:
      grade = "moderate"
      moderate += 1
    else:
      grade = "divergent"
      divergent += 1
    per_metric[m_id] = {
      "real": round(r_f, 5),
      "sim": round(s_f, 5),
      "abs_err": round(abs_err, 5),
      "rel_err": round(rel_err, 4),
      "grade": grade,
    }

  scored = good + moderate + divergent
  return {
    "scored_metrics": scored,
    "good_count": good,
    "moderate_count": moderate,
    "divergent_count": divergent,
    "good_or_moderate_pct": round(100.0 * (good + moderate) / max(1, scored), 1),
    "per_metric": per_metric,
  }


def score_differential_prediction(
  real_a: Mapping[str, Any],
  real_b: Mapping[str, Any],
  sim_a: Mapping[str, Any],
  sim_b: Mapping[str, Any],
  *,
  pair_id: str,
  changed_knobs: Mapping[str, tuple[Any, Any]],
  source_lock: Mapping[str, Any],
  plant_a: Mapping[str, Any] | None = None,
  plant_b: Mapping[str, Any] | None = None,
  cmd_replay_deltas: Mapping[str, float] | None = None,
) -> dict[str, Any]:
  """Score how well simulator deltas (Sim B - Sim A) predict real-world deltas (Real B - Real A).

  Pure function so unit tests can exercise clean A/B pairs, plant-drifted pairs, confounded pairs,
  over-sensitive sims, and controller-vs-sim fault localization directly.
  """
  rm_a = real_a.get("metrics") or {}
  rm_b = real_b.get("metrics") or {}
  sm_a = sim_a.get("metrics") or {}
  sm_b = sim_b.get("metrics") or {}
  exp_a = real_a.get("exposure") or {}
  exp_b = real_b.get("exposure") or {}
  sim_exp_a = sim_a.get("exposure") or {}
  sim_exp_b = sim_b.get("exposure") or {}
  meta_a = real_a.get("meta") or {}
  meta_b = real_b.get("meta") or {}

  # 1. Confounder audit (strict: missing exposure or qlog decimation -> confounded, never clean_ab)
  confounders: list[str] = []
  drifts: list[str] = []

  at_a = exp_a.get("active_ticks")
  at_b = exp_b.get("active_ticks")
  va, vb = exp_a.get("mean_v_ego_ms"), exp_b.get("mean_v_ego_ms")
  if (
    at_a is None
    or at_b is None
    or va is None
    or vb is None
    or int(at_a) <= 0
    or int(at_b) <= 0
  ):
    confounders.append("missing_exposure_metadata")

  if bool(meta_a.get("qlog_decimated")) or bool(meta_b.get("qlog_decimated")):
    confounders.append("qlog_decimated")

  if va is not None and vb is not None and abs(float(vb) - float(va)) > 3.0:
    confounders.append(f"speed_shift:{float(vb) - float(va):+.2f}m/s")

  la_a, la_b = exp_a.get("p90_abs_des_la"), exp_b.get("p90_abs_des_la")
  if la_a is not None and la_b is not None and abs(float(la_b) - float(la_a)) > 0.45:
    confounders.append(f"road_load_shift:{float(la_b) - float(la_a):+.2f}m/s^2")

  ma, mb = str(meta_a.get("driving_model") or ""), str(meta_b.get("driving_model") or "")
  if ma and mb and ma != "(not logged)" and mb != "(not logged)" and ma != mb:
    confounders.append(f"driving_model_changed:{ma}->{mb}")

  ca, cb = str(meta_a.get("git_commit") or ""), str(meta_b.get("git_commit") or "")
  if ca and cb and ca != cb:
    confounders.append(f"git_commit_changed:{ca}->{cb}")

  if plant_a and plant_b:
    sa_p = float(plant_a.get("rack_stiction_counts") or 0.0)
    sb_p = float(plant_b.get("rack_stiction_counts") or 0.0)
    if sa_p > 0.0 and sb_p > 0.0 and abs(sb_p - sa_p) > 20.0:
      drifts.append(f"stiction_drift:{sb_p - sa_p:+.1f}counts")

  if confounders:
    confounder_status = "confounded"
  elif drifts:
    confounder_status = "plant_drifted"
  else:
    confounder_status = "clean_ab"

  # Relative arm exposure difference (used to exclude extreme-value metrics when arms differ by >15%)
  arm_exp_diff_rel: float | None = None
  if at_a is not None and at_b is not None and int(at_a) > 0 and int(at_b) > 0:
    arm_exp_diff_rel = abs(float(at_b) - float(at_a)) / max(float(at_a), float(at_b), 1.0)

  # 2. Per-metric differential scoring
  per_metric: dict[str, Any] = {}
  active_comparisons = 0
  sign_matches = 0
  gain_ratios: list[float] = []
  fault_counts = {
    "aligned": 0,
    "sim_physics_or_vision_gap": 0,
    "controller_or_param_bug": 0,
    "sim_under_sensitive_or_unresolved": 0,
    "unresolved_no_replay": 0,
    "excluded_exposure_mismatch": 0,
    "below_noise": 0,
  }

  for m_id in METRIC_BY_ID:
    ra, rb = rm_a.get(m_id), rm_b.get(m_id)
    sa, sb = sm_a.get(m_id), sm_b.get(m_id)
    if None in (ra, rb, sa, sb):
      continue

    ra_f, rb_f, sa_f, sb_f = float(ra), float(rb), float(sa), float(sb)
    d_real_raw = rb_f - ra_f
    d_sim_raw = sb_f - sa_f
    extra_fields: dict[str, Any] = {}

    # Exposure-normalize breakaway_events to rate per active minute when active_ticks are available
    if m_id == "breakaway_events" and at_a is not None and at_b is not None and int(at_a) > 0 and int(at_b) > 0:
      min_a = max(float(at_a) * 0.01 / 60.0, 0.1)
      min_b = max(float(at_b) * 0.01 / 60.0, 0.1)
      ra_eff = ra_f / min_a
      rb_eff = rb_f / min_b
      d_real = rb_eff - ra_eff
      sim_at_a = sim_exp_a.get("active_ticks")
      sim_at_b = sim_exp_b.get("active_ticks")
      if sim_at_a is not None and sim_at_b is not None and int(sim_at_a) > 0 and int(sim_at_b) > 0:
        s_min_a = max(float(sim_at_a) * 0.01 / 60.0, 0.1)
        s_min_b = max(float(sim_at_b) * 0.01 / 60.0, 0.1)
        d_sim = (sb_f / s_min_b) - (sa_f / s_min_a)
      else:
        d_sim = d_sim_raw
      floor = metric_noise_floor(m_id, ra_eff)
      extra_fields = {
        "exposure_normalized": True,
        "raw_delta_real": round(d_real_raw, 5),
        "raw_delta_sim": round(d_sim_raw, 5),
      }
    else:
      d_real = d_real_raw
      d_sim = d_sim_raw
      floor = metric_noise_floor(m_id, ra_f)

    # Exclude extreme-value metrics (slip_max_*) from differential scoring when arm exposures differ by >15%
    if m_id.startswith("slip_max_") and arm_exp_diff_rel is not None and arm_exp_diff_rel > 0.15:
      fault_counts["excluded_exposure_mismatch"] += 1
      per_metric[m_id] = {
        "delta_real": round(d_real, 5),
        "delta_sim": round(d_sim, 5),
        "sign_match": None,
        "gain_ratio": None,
        "localization": "excluded_exposure_mismatch",
        "exposure_diff_pct": round(100.0 * arm_exp_diff_rel, 1),
      }
      continue

    if abs(d_real) < floor and abs(d_sim) < floor:
      fault_counts["below_noise"] += 1
      per_metric[m_id] = {
        "delta_real": round(d_real, 5),
        "delta_sim": round(d_sim, 5),
        "sign_match": None,
        "gain_ratio": None,
        "localization": "below_noise",
        **extra_fields,
      }
      continue

    active_comparisons += 1
    ratio = (d_real / d_sim) if abs(d_sim) >= floor else None
    same_sign = bool(ratio is not None and abs(d_real) >= floor and (d_real * d_sim) > 0.0)
    if same_sign:
      sign_matches += 1
    if ratio is not None and math.isfinite(ratio):
      gain_ratios.append(ratio)

    # Honest 3-way fault localization: never blame sim physics/vision without replay coverage
    cmd_d_raw = cmd_replay_deltas.get(m_id) if (cmd_replay_deltas and m_id in cmd_replay_deltas) else None
    cmd_d = float(cmd_d_raw) if (cmd_d_raw is not None and math.isfinite(float(cmd_d_raw))) else None

    if ratio is None:
      # |d_real| >= floor while |d_sim| < floor: sim is under-sensitive; never mark aligned
      if cmd_d is not None:
        cmd_agrees = (cmd_d * d_real > 0.0) and (abs(cmd_d - d_real) <= max(floor * 2.0, 0.5 * abs(d_real)))
        loc = "sim_physics_or_vision_gap" if cmd_agrees else "controller_or_param_bug"
      else:
        loc = "sim_under_sensitive_or_unresolved"
    elif same_sign and 0.5 <= ratio <= 2.0:
      loc = "aligned"
    elif cmd_d is None:
      loc = "unresolved_no_replay"
    else:
      cmd_agrees = (
        abs(cmd_d - d_real) <= max(floor * 2.0, 0.5 * abs(d_real))
        and ((cmd_d * d_real > 0.0) or (abs(d_real) < floor and abs(cmd_d) < floor))
      )
      loc = "sim_physics_or_vision_gap" if cmd_agrees else "controller_or_param_bug"

    fault_counts[loc] += 1

    per_metric[m_id] = {
      "delta_real": round(d_real, 5),
      "delta_sim": round(d_sim, 5),
      "sign_match": bool(same_sign),
      "gain_ratio": round(float(ratio), 4) if ratio is not None else None,
      "localization": loc,
      **extra_fields,
    }

  sign_rate = (sign_matches / active_comparisons) if active_comparisons > 0 else None
  pos_ratios = [r for r in gain_ratios if r > 0.0]
  med_gain = round(float(np.median(pos_ratios)), 4) if pos_ratios else None

  # Strict evidence boundaries:
  # - Never promote confounded or plant_drifted pairs to verified.
  # - Require active_comparisons >= 3 AND med_gain in [0.5, 2.0] (not None) for verified.
  if confounder_status == "confounded":
    confidence = "confounded_unqualified"
  elif confounder_status == "plant_drifted":
    confidence = "directional_only"
  elif sign_rate is None or active_comparisons == 0:
    confidence = "insufficient_signal"
  elif active_comparisons < 3:
    if sign_rate < 0.5:
      confidence = "mismatch_flagged"
    elif sign_rate >= 0.75 and med_gain is not None and 0.5 <= med_gain <= 2.0:
      confidence = "directional_only"
    else:
      confidence = "insufficient_signal"
  elif sign_rate >= 0.75 and med_gain is not None and 0.5 <= med_gain <= 2.0:
    confidence = "verified"
  else:
    confidence = "mismatch_flagged"

  return {
    "pair_id": pair_id,
    "changed_knobs": {k: [v[0], v[1]] for k, v in changed_knobs.items()},
    "source_lock": dict(source_lock),
    "confounder_status": confounder_status,
    "confounders": confounders + drifts,
    "confidence": confidence,
    "summary": {
      "active_comparisons": active_comparisons,
      "sign_matches": sign_matches,
      "sign_agreement_rate": round(float(sign_rate), 4) if sign_rate is not None else None,
      "median_gain_ratio": med_gain,
      "fault_counts": fault_counts,
    },
    "per_metric": per_metric,
  }


def check_twin_plausibility(
  real_exposure: Mapping[str, Any],
  sim_exposure: Mapping[str, Any],
  sim_scorecard: Mapping[str, Any],
  *,
  track_length_m: float = 0.0,
  sim_metrics: Mapping[str, Any] | None = None,
) -> list[str]:
  """Check digital-twin physical plausibility; return explicit invalid reasons if the twin diverged."""
  invalid_reasons: list[str] = []
  dist_m = float(sim_scorecard.get("distance_m") or track_length_m or 0.0)
  dist_km = dist_m / 1000.0
  lane_crossings = int(sim_scorecard.get("lane_crossings") or 0)
  max_allowed_crossings = max(50, int(20 * max(dist_km, 1.0)))
  if lane_crossings > max_allowed_crossings:
    invalid_reasons.append(
      f"excessive_lane_crossings:{lane_crossings}>{max_allowed_crossings} (dist_km={dist_km:.2f})"
    )

  sim_p90_des_la = sim_exposure.get("p90_abs_des_la")
  real_p90_des_la = real_exposure.get("p90_abs_des_la")
  if (
    sim_p90_des_la is not None
    and real_p90_des_la is not None
    and math.isfinite(float(sim_p90_des_la))
    and math.isfinite(float(real_p90_des_la))
    and abs(float(sim_p90_des_la) - float(real_p90_des_la)) > 0.45
  ):
    invalid_reasons.append(
      f"road_load_mismatch:sim={float(sim_p90_des_la):.3f} vs real={float(real_p90_des_la):.3f} "
      f"(diff={float(sim_p90_des_la) - float(real_p90_des_la):+.3f} m/s^2)"
    )

  sim_min_clear = sim_scorecard.get("min_curve_clearance_m")
  if sim_min_clear is None and sim_metrics is not None:
    sim_min_clear = sim_metrics.get("curve_min_clearance_m")
  if sim_min_clear is not None and math.isfinite(float(sim_min_clear)) and float(sim_min_clear) < -5.0:
    invalid_reasons.append(f"unphysical_min_clearance:{float(sim_min_clear):.3f}m<-5.0m")

  return invalid_reasons


def validate_baseline_twin(
  rlog_paths: Iterable[str | Path],
  *,
  label: str = "real_route",
  max_segments: int = 3,
  max_duration_s: float = 180.0,
  seed: int = 0,
  starpilot_root: str | Path | None = None,
) -> dict[str, Any]:
  """Fit VirtualCX5World to a real rlog route and score baseline sim-to-real metric parity."""
  bootstrap_starpilot_paths(starpilot_root)
  from openpilot.starpilot.mazda_ti.preflight import world_physics as wp

  paths = expand_rlog_inputs(rlog_paths)[:max(1, int(max_segments))]
  if not paths:
    raise FileNotFoundError("No readable rlog/qlog files found for baseline twin validation.")
  str_paths = [str(p) for p in paths]

  real_res = metrics_from_rlogs(paths, starpilot_root=starpilot_root)
  track = wp.extract_road_from_rlog(str_paths, name=label)
  plant_cfg = wp.fit_plant_from_rlog(str_paths)
  sess_cfg = wp.extract_settings_from_rlog(str_paths)

  mean_v_ms = real_res["exposure"].get("mean_v_ego_ms") or 22.0
  init_mph = float(np.clip(float(mean_v_ms) / MPH, 25.0, 75.0))
  curve_on = str(sess_cfg.params.get("TiCurveOn", "1")).strip().lower() in ("1", "true", "on", "yes")
  regime = RegimeSpec(
    id=f"twin_{label}",
    label=f"Twin: {label}",
    track_builder="rlog",
    init_speed_mph=round(init_mph, 1),
    rack_stiction_counts=float(plant_cfg.rack_stiction_counts),
    max_duration_s=float(max_duration_s),
    use_memory=curve_on,
    slc_enabled=False,
    curve_enabled=curve_on,
    curv_noise_std=float(plant_cfg.curv_noise_std) if plant_cfg.curv_noise_std is not None else 0.00003,
  )

  sim_res = run_virtual_cx5_point(
    regime,
    {},
    freeze_online_autotuners=False,
    track_override=track,
    base_plant=plant_cfg,
    base_settings=sess_cfg,
    seed=seed,
    starpilot_root=starpilot_root,
  )

  parity = score_baseline_parity(real_res["metrics"], sim_res["metrics"])
  contiguity = check_segment_contiguity(paths)
  active_ticks = int(real_res["exposure"].get("active_ticks") or 0)
  invalid_reasons = check_twin_plausibility(
    real_res["exposure"],
    sim_res["exposure"],
    sim_res["scorecard"],
    track_length_m=float(track.length_m),
    sim_metrics=sim_res["metrics"],
  )
  parity["invalid_reasons"] = invalid_reasons
  if active_ticks < 500:
    parity["status"] = "insufficient_active_exposure"
  elif not contiguity["contiguous"]:
    parity["status"] = "non_contiguous_segments"
  elif invalid_reasons:
    parity["status"] = "twin_invalid"
  else:
    parity["status"] = "scored"

  fitted_plant = asdict(plant_cfg)
  clip_pinned = list(getattr(plant_cfg, "clip_pinned_fields", ()) or ())
  fitted_plant["clip_pinned_fields"] = clip_pinned
  warnings: list[str] = []
  if clip_pinned:
    warnings.append(
      f"Plant fit hit clip bounds on fields: {', '.join(str(x) for x in clip_pinned)}; "
      "digital-twin plant parameters may be boundary-pinned."
    )
  if real_res.get("meta", {}).get("qlog_decimated"):
    warnings.append("Real input contains decimated qlog data; high-frequency metrics may be degraded.")
  if invalid_reasons:
    warnings.append(f"Baseline digital twin failed plausibility gate: {'; '.join(invalid_reasons)}")

  return {
    "label": label,
    "source_lock": _source_lock(paths),
    "contiguity": contiguity,
    "track_length_m": round(float(track.length_m), 1),
    "fitted_plant": fitted_plant,
    "warnings": warnings,
    "real_meta": real_res.get("meta", {}),
    "real_exposure": real_res["exposure"],
    "sim_exposure": sim_res["exposure"],
    "sim_scorecard": sim_res["scorecard"],
    "parity": parity,
  }


def validate_differential_rlogs(
  base_rlogs: Iterable[str | Path],
  mod_rlogs: Iterable[str | Path],
  *,
  pair_id: str = "diff_pair",
  max_segments: int = 3,
  max_duration_s: float = 180.0,
  seed: int = 0,
  starpilot_root: str | Path | None = None,
) -> dict[str, Any]:
  """Validate VirtualCX5World's predicted parameter-change delta against two real rlog sets A and B."""
  bootstrap_starpilot_paths(starpilot_root)
  from openpilot.starpilot.mazda_ti.preflight import world_physics as wp

  paths_a = expand_rlog_inputs(base_rlogs)[:max(1, int(max_segments))]
  paths_b = expand_rlog_inputs(mod_rlogs)[:max(1, int(max_segments))]
  if not paths_a or not paths_b:
    raise FileNotFoundError("Both base_rlogs and mod_rlogs must resolve to existing rlog/qlog files.")

  real_a = metrics_from_rlogs(paths_a, starpilot_root=starpilot_root)
  real_b = metrics_from_rlogs(paths_b, starpilot_root=starpilot_root)

  track_a = wp.extract_road_from_rlog([str(p) for p in paths_a], name=f"{pair_id}_base")
  plant_a = wp.fit_plant_from_rlog([str(p) for p in paths_a])
  plant_b = wp.fit_plant_from_rlog([str(p) for p in paths_b])
  sess_a = wp.extract_settings_from_rlog([str(p) for p in paths_a])
  sess_b = wp.extract_settings_from_rlog([str(p) for p in paths_b])

  # Identify all changed parameters between A and B
  all_keys = sorted(set(sess_a.params.keys()) | set(sess_b.params.keys()))
  changed: dict[str, tuple[Any, Any]] = {}
  for k in all_keys:
    va, vb = sess_a.params.get(k), sess_b.params.get(k)
    if va != vb:
      changed[k] = (va, vb)

  mean_v_ms = real_a["exposure"].get("mean_v_ego_ms") or 22.0
  init_mph = float(np.clip(float(mean_v_ms) / MPH, 25.0, 75.0))

  def _run_sim(sess_cfg):
    curve_on = str(sess_cfg.params.get("TiCurveOn", "1")).strip().lower() in ("1", "true", "on", "yes")
    reg = RegimeSpec(
      id=f"{pair_id}_sim",
      label=pair_id,
      track_builder="rlog",
      init_speed_mph=round(init_mph, 1),
      rack_stiction_counts=float(plant_a.rack_stiction_counts),
      max_duration_s=float(max_duration_s),
      use_memory=curve_on,
      slc_enabled=False,
      curve_enabled=curve_on,
      curv_noise_std=float(plant_a.curv_noise_std) if plant_a.curv_noise_std is not None else 0.00003,
    )
    return run_virtual_cx5_point(
      reg,
      {},
      freeze_online_autotuners=False,
      track_override=track_a,
      base_plant=plant_a,
      base_settings=sess_cfg,
      seed=seed,
      starpilot_root=starpilot_root,
    )

  sim_a = _run_sim(sess_a)
  sim_b = _run_sim(sess_b)

  cmd_deltas = None
  if changed:
    try:
      cmd_deltas = compute_open_loop_command_deltas(
        paths_a,
        sess_a.params,
        sess_b.params,
        starpilot_root=starpilot_root,
      )
    except Exception:
      cmd_deltas = None

  lock = {
    "base": _source_lock(paths_a),
    "mod": _source_lock(paths_b),
  }
  return score_differential_prediction(
    real_a,
    real_b,
    sim_a,
    sim_b,
    pair_id=pair_id,
    changed_knobs=changed,
    source_lock=lock,
    plant_a=asdict(plant_a),
    plant_b=asdict(plant_b),
    cmd_replay_deltas=cmd_deltas,
  )


def _compute_ab_block_stats(
  completed_blocks: Mapping[str, list[dict[str, Any]]],
  *,
  voided_blocks: int,
  unclosed_blocks: int,
  config_resets: int,
  n_boot: int = 1000,
) -> dict[str, Any]:
  """Compute per-block paired stats and deterministic 95% bootstrap CI on d_real (B - A)."""
  blocks_a = completed_blocks.get("A", [])
  blocks_b = completed_blocks.get("B", [])
  per_metric: dict[str, Any] = {}

  if len(blocks_a) >= 2 and len(blocks_b) >= 2:
    rng = np.random.default_rng(42)
    for m_id in METRIC_BY_ID:
      vals_a = [
        float(b["metrics"][m_id])
        for b in blocks_a
        if b["metrics"].get(m_id) is not None and math.isfinite(float(b["metrics"][m_id]))
      ]
      vals_b = [
        float(b["metrics"][m_id])
        for b in blocks_b
        if b["metrics"].get(m_id) is not None and math.isfinite(float(b["metrics"][m_id]))
      ]
      if len(vals_a) < 2 or len(vals_b) < 2:
        continue
      n_pairs = min(len(vals_a), len(vals_b))
      paired_diffs = np.asarray([vals_b[k] - vals_a[k] for k in range(n_pairs)], dtype=np.float64)
      mean_diff = float(np.mean(paired_diffs))
      std_diff = float(np.std(paired_diffs, ddof=1))
      idx_samples = rng.integers(0, n_pairs, size=(n_boot, n_pairs))
      boot_means = np.mean(paired_diffs[idx_samples], axis=1)
      ci_lo = float(np.percentile(boot_means, 2.5))
      ci_hi = float(np.percentile(boot_means, 97.5))
      per_metric[m_id] = {
        "n_blocks_a": len(vals_a),
        "n_blocks_b": len(vals_b),
        "n_pairs": n_pairs,
        "mean_a": round(float(np.mean(vals_a)), 5),
        "mean_b": round(float(np.mean(vals_b)), 5),
        "mean_diff": round(mean_diff, 5),
        "std_diff": round(std_diff, 5),
        "ci95_low": round(ci_lo, 5),
        "ci95_high": round(ci_hi, 5),
        "ci_excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
      }

  return {
    "completed_blocks": {"A": len(blocks_a), "B": len(blocks_b)},
    "voided_blocks": voided_blocks,
    "unclosed_blocks": unclosed_blocks,
    "config_resets": config_resets,
    "per_metric": per_metric,
  }


def split_ab_metrics_from_event_stream(
  events: Iterable[Any],
  *,
  starpilot_root: str | Path | None = None,
  is_qlog_hint: bool = False,
  require_block_end_done: bool = False,
) -> dict[str, Any]:
  """Split a single drive's event stream into Arm A vs. Arm B canonical metrics using logged `ti_ab` events.

  Uses the unified `iter_decoded_rlog_frames` decoder so all lateral, longitudinal, and wet/traction
  metrics match `metrics_from_event_stream` identically. Buffers each block's post-wash frames and
  only commits completed blocks, resetting accumulator temporal state between blocks so temporal
  differentiators never bleed across A/B boundaries.
  """
  acc: dict[str, DriveMetricsAccumulator] = {
    "A": DriveMetricsAccumulator(dt_nominal=0.01),
    "B": DriveMetricsAccumulator(dt_nominal=0.01),
  }
  completed_block_records: dict[str, list[dict[str, Any]]] = {"A": [], "B": []}
  ab_cfg: dict[str, Any] | None = None
  ab_events_seen = 0
  voided_blocks = 0
  unclosed_blocks = 0
  config_resets = 0
  seen_reasoned_block_end = False

  cur_arm: str | None = None
  in_block = False
  cur_block_arm: str | None = None
  cur_block_idx: int | None = None
  cur_block_frames: list[TelemetryFrame] = []
  wash_until_ns = 0
  wash_remaining_s = 0.0

  def _commit_current_block() -> None:
    nonlocal cur_block_frames, cur_block_arm, cur_block_idx
    if cur_block_arm not in ("A", "B") or not cur_block_frames:
      cur_block_frames = []
      cur_block_arm = None
      cur_block_idx = None
      return
    arm = cur_block_arm
    acc[arm].reset_temporal_state()
    b_acc = DriveMetricsAccumulator(dt_nominal=0.01)
    for f in cur_block_frames:
      acc[arm].add(f)
      b_acc.add(f)
    b_res = b_acc.finalize()
    completed_block_records[arm].append({
      "idx": cur_block_idx,
      "arm": arm,
      "metrics": b_res["metrics"],
      "exposure": b_res["exposure"],
    })
    cur_block_frames = []
    cur_block_arm = None
    cur_block_idx = None

  def _discard_current_block(*, count_voided: bool = True) -> None:
    nonlocal cur_block_frames, cur_block_arm, cur_block_idx, voided_blocks
    if count_voided and (cur_block_arm in ("A", "B") or cur_block_frames):
      voided_blocks += 1
    cur_block_frames = []
    cur_block_arm = None
    cur_block_idx = None

  def _handle_ti_ab_event(ev_t_ns: int, ctx: dict[str, Any]) -> None:
    nonlocal ab_cfg, ab_events_seen, cur_arm, in_block, cur_block_arm, cur_block_idx
    nonlocal cur_block_frames, wash_until_ns, wash_remaining_s, acc, completed_block_records
    nonlocal voided_blocks, unclosed_blocks, config_resets, seen_reasoned_block_end

    ab_events_seen += 1
    kind = ctx.get("kind")
    ev_mono = int(ctx.get("mono_ns") or ev_t_ns or 0)

    if kind == "config":
      new_cfg = {
        "setting": str(ctx.get("setting", "")),
        "a": ctx.get("a"),
        "b": ctx.get("b"),
        "block_s": float(ctx.get("block_s", 240.0)),
        "wash_in_s": float(ctx.get("wash_in_s", 12.0)),
        "seed": ctx.get("seed"),
      }
      if ab_cfg is None:
        ab_cfg = new_cfg
        cur_arm = "A"
        in_block = False
      elif (
        ab_cfg.get("setting") != new_cfg["setting"]
        or ab_cfg.get("a") != new_cfg["a"]
        or ab_cfg.get("b") != new_cfg["b"]
      ):
        # New experiment config: reset accumulators rather than mixing two different experiments
        acc = {
          "A": DriveMetricsAccumulator(dt_nominal=0.01),
          "B": DriveMetricsAccumulator(dt_nominal=0.01),
        }
        completed_block_records = {"A": [], "B": []}
        voided_blocks = 0
        unclosed_blocks = 0
        seen_reasoned_block_end = False
        config_resets += 1
        ab_cfg = new_cfg
        cur_arm = "A"
        in_block = False
        cur_block_arm = None
        cur_block_idx = None
        cur_block_frames = []
        wash_until_ns = 0
        wash_remaining_s = 0.0
    elif kind == "switch":
      s_to = float(ctx.get("s_to", 0.0))
      cur_arm = "A" if s_to == 0.0 else "B"
      wash_frames = int(ctx.get("wash_frames", 0) or 0)
      wash_in_s_cfg = float((ab_cfg or {}).get("wash_in_s", 0.0) or 0.0)
      if wash_frames > 0:
        wash_until_ns = (ev_mono + wash_frames * 10_000_000) if ev_mono > 0 else 0
        wash_remaining_s = wash_frames * 0.01
      elif wash_in_s_cfg > 0.0:
        wash_until_ns = (ev_mono + int(round(wash_in_s_cfg * 1e9))) if ev_mono > 0 else 0
        wash_remaining_s = wash_in_s_cfg
      else:
        wash_until_ns = 0
        wash_remaining_s = 0.0
    elif kind == "block_start":
      if in_block:
        # Prior block never received a clean block_end; discard it before starting a new block
        _discard_current_block(count_voided=True)
      arm = str(ctx.get("arm", ""))
      if arm in ("A", "B"):
        cur_arm = arm
        in_block = True
        cur_block_arm = arm
        idx_raw = ctx.get("idx")
        cur_block_idx = int(idx_raw) if idx_raw is not None else None
        cur_block_frames = []
    elif kind == "block_end":
      reason_raw = ctx.get("reason")
      if reason_raw is not None and str(reason_raw) != "":
        seen_reasoned_block_end = True
      reason = str(reason_raw) if reason_raw is not None else ""
      is_done = (reason == "done") if require_block_end_done else (reason in ("", "done"))
      if in_block:
        if is_done:
          _commit_current_block()
        else:
          _discard_current_block(count_voided=True)
      elif not is_done:
        voided_blocks += 1
      in_block = False
    elif kind in ("release", "error"):
      if in_block:
        _discard_current_block(count_voided=True)
      in_block = False

  meta_out: dict[str, Any] = {}
  for t_ns, frame, aux in iter_decoded_rlog_frames(
    events,
    starpilot_root=starpilot_root,
    is_qlog_hint=is_qlog_hint,
    meta_out=meta_out,
  ):
    for ev_t_ns, ctx in aux.get("ti_ab_events", ()):
      _handle_ti_ab_event(ev_t_ns, ctx)

    if not (in_block and cur_block_arm in ("A", "B")):
      continue

    # Enforce wash-in strictly for both monotonic t_ns > 0 and synthetic t_ns == 0 streams
    if t_ns > 0 and wash_until_ns > 0:
      if t_ns < wash_until_ns:
        continue
    elif wash_remaining_s > 1e-9:
      dt_step = float(frame.dt_s) if (frame.dt_s is not None and frame.dt_s > 0.0) else 0.01
      wash_remaining_s = max(0.0, wash_remaining_s - dt_step)
      continue

    cur_block_frames.append(frame)

  # Process any ti_ab events emitted after the final carState tick (e.g. final block_end)
  for ev_t_ns, ctx in meta_out.pop("trailing_ti_ab_events", ()):
    _handle_ti_ab_event(ev_t_ns, ctx)

  # Handle an unclosed trailing block at EOF
  if in_block and cur_block_frames:
    if (not require_block_end_done) and (not seen_reasoned_block_end) and voided_blocks == 0:
      _commit_current_block()
    else:
      unclosed_blocks += 1
      _discard_current_block(count_voided=False)

  meta = {
    "git_commit": meta_out.get("git_commit", ""),
    "git_branch": meta_out.get("git_branch", ""),
    "driving_model": meta_out.get("driving_model", "(not logged)"),
    "channel_counts": meta_out.get("channel_counts", {}),
    "qlog_decimated": bool(meta_out.get("qlog_decimated", False)),
    "median_carstate_dt_s": meta_out.get("median_carstate_dt_s"),
  }
  arm_a = {**acc["A"].finalize(), "meta": dict(meta)}
  arm_b = {**acc["B"].finalize(), "meta": dict(meta)}
  block_stats = _compute_ab_block_stats(
    completed_block_records,
    voided_blocks=voided_blocks,
    unclosed_blocks=unclosed_blocks,
    config_resets=config_resets,
  )
  return {
    "ab_config": ab_cfg,
    "ab_events_seen": ab_events_seen,
    "voided_blocks": voided_blocks,
    "block_stats": block_stats,
    "arm_a": arm_a,
    "arm_b": arm_b,
  }


def validate_single_drive_ab(
  rlog_paths: Iterable[str | Path],
  *,
  pair_id: str = "oncar_ab_drive",
  max_duration_s: float = 480.0,
  max_sim_segments: int = 8,
  seed: int = 0,
  starpilot_root: str | Path | None = None,
) -> dict[str, Any]:
  """Validate a single on-car `ti_ab` A/B alternation drive against VirtualCX5World (true clean A/B!)."""
  bootstrap_starpilot_paths(starpilot_root)
  import json
  import zstandard as zstd
  from openpilot.cereal import log
  from openpilot.starpilot.mazda_ti.preflight import world_physics as wp

  paths = expand_rlog_inputs(rlog_paths)
  if not paths:
    raise FileNotFoundError("No readable rlog/qlog files found for single-drive A/B validation.")

  dctx = zstd.ZstdDecompressor()
  seg_ab_indices: list[int] = []
  done_block_ranges: list[tuple[int, int]] = []
  cur_block_start_idx: int | None = None

  def _iter_events():
    nonlocal cur_block_start_idx
    for idx, path in enumerate(paths):
      seg_has_ab = False
      with path.open("rb") as fh:
        raw = dctx.stream_reader(fh).read() if path.suffix == ".zst" else fh.read()
      for ev in log.Event.read_multiple_bytes(raw):
        if ev.which() == "logMessage":
          rm = str(getattr(ev, "logMessage", ""))
          if "ti_ab" in rm:
            try:
              obj = json.loads(rm)
              ctx = obj.get("msg") if isinstance(obj.get("msg"), dict) else obj
              if isinstance(ctx, dict) and ctx.get("event") == "ti_ab":
                kind = ctx.get("kind")
                if kind == "block_start":
                  cur_block_start_idx = idx
                  seg_has_ab = True
                elif kind == "block_end":
                  seg_has_ab = True
                  if ctx.get("reason") == "done" and cur_block_start_idx is not None:
                    done_block_ranges.append((cur_block_start_idx, idx))
                  cur_block_start_idx = None
                elif kind == "hb" and ctx.get("block") is not None:
                  seg_has_ab = True
            except Exception:
              pass
        yield ev
      if seg_has_ab:
        seg_ab_indices.append(idx)

  is_qlog_hint = any("qlog" in p.name.lower() for p in paths)
  split = split_ab_metrics_from_event_stream(
    _iter_events(),
    starpilot_root=starpilot_root,
    is_qlog_hint=is_qlog_hint,
    require_block_end_done=True,
  )
  ab_cfg = split["ab_config"]
  if not ab_cfg or not ab_cfg.get("setting"):
    raise ValueError("No `ti_ab` config event found in the supplied rlogs.")

  setting = str(ab_cfg["setting"])
  val_a = float(ab_cfg["a"])
  val_b = float(ab_cfg["b"])

  # Guard against unsupported settings that would silently run sim_a == sim_b
  spec = NODE_BY_ID.get(setting)
  if spec is None or not getattr(spec, "override_target", ""):
    return {
      "pair_id": pair_id,
      "changed_knobs": {setting: [val_a, val_b]},
      "source_lock": {"single_drive_ab": _source_lock(paths)},
      "confounder_status": "unsupported_setting",
      "confounders": [],
      "confidence": "unsupported_setting",
      "warning": (
        f"Setting {setting!r} is not in graph_spec.NODE_BY_ID with an active override_target; "
        "skipping VirtualCX5World simulation to avoid a degenerate sim_a == sim_b run."
      ),
      "ab_config": ab_cfg,
      "arm_exposure": {"A": split["arm_a"]["exposure"], "B": split["arm_b"]["exposure"]},
      "block_stats": split.get("block_stats"),
      "real_metrics": {"A": split["arm_a"]["metrics"], "B": split["arm_b"]["metrics"]},
      "sim_metrics": None,
      "summary": {
        "active_comparisons": 0,
        "sign_matches": 0,
        "sign_agreement_rate": None,
        "median_gain_ratio": None,
        "fault_counts": {},
      },
      "per_metric": {},
    }

  # Slice simulator road & plant fit to the cleanest contiguous active A/B blocks (preferring completed `done` blocks
  # so town pullout / pre-A/B segments are excluded from VirtualCX5World comparison).
  if done_block_ranges:
    start_idx = done_block_ranges[0][0]
    end_idx = min(done_block_ranges[-1][1], start_idx + max(1, int(max_sim_segments)) - 1)
    sim_paths = paths[start_idx:end_idx + 1]
  elif seg_ab_indices:
    start_idx = seg_ab_indices[0]
    end_idx = min(seg_ab_indices[-1], start_idx + max(1, int(max_sim_segments)) - 1)
    sim_paths = paths[start_idx:end_idx + 1]
  else:
    sim_paths = paths[:max(1, int(max_sim_segments))]

  str_sim_paths = [str(p) for p in sim_paths]
  track = wp.extract_road_from_rlog(str_sim_paths, name=pair_id)
  plant = wp.fit_plant_from_rlog(str_sim_paths)
  sess = wp.extract_settings_from_rlog(str_sim_paths)

  mean_v_ms = split["arm_a"]["exposure"].get("mean_v_ego_ms") or split["arm_b"]["exposure"].get("mean_v_ego_ms") or 22.0
  init_mph = float(np.clip(float(mean_v_ms) / MPH, 25.0, 75.0))
  curve_on = str(sess.params.get("TiCurveOn", "1")).strip().lower() in ("1", "true", "on", "yes")
  reg = RegimeSpec(
    id=f"{pair_id}_sim",
    label=pair_id,
    track_builder="rlog",
    init_speed_mph=round(init_mph, 1),
    rack_stiction_counts=float(plant.rack_stiction_counts),
    max_duration_s=float(max_duration_s),
    use_memory=curve_on,
    slc_enabled=False,
    curve_enabled=curve_on,
    curv_noise_std=float(plant.curv_noise_std) if plant.curv_noise_std is not None else 0.00003,
  )

  sim_a = run_virtual_cx5_point(
    reg, {setting: val_a},
    freeze_online_autotuners=False, track_override=track,
    base_plant=plant, base_settings=sess, seed=seed, starpilot_root=starpilot_root,
  )
  sim_b = run_virtual_cx5_point(
    reg, {setting: val_b},
    freeze_online_autotuners=False, track_override=track,
    base_plant=plant, base_settings=sess, seed=seed, starpilot_root=starpilot_root,
  )

  params_a = {**sess.params, setting: str(val_a)}
  params_b = {**sess.params, setting: str(val_b)}
  cmd_deltas = None
  try:
    cmd_deltas = compute_open_loop_command_deltas(sim_paths[:4], params_a, params_b, starpilot_root=starpilot_root)
  except Exception:
    cmd_deltas = None

  res = score_differential_prediction(
    split["arm_a"],
    split["arm_b"],
    sim_a,
    sim_b,
    pair_id=pair_id,
    changed_knobs={setting: (val_a, val_b)},
    source_lock={"single_drive_ab": _source_lock(paths)},
    plant_a=asdict(plant),
    plant_b=asdict(plant),
    cmd_replay_deltas=cmd_deltas,
  )
  fitted_plant = asdict(plant)
  clip_pinned = list(getattr(plant, "clip_pinned_fields", ()) or ())
  fitted_plant["clip_pinned_fields"] = clip_pinned
  res["ab_config"] = ab_cfg
  res["arm_exposure"] = {"A": split["arm_a"]["exposure"], "B": split["arm_b"]["exposure"]}
  res["block_stats"] = split.get("block_stats")
  res["sim_segments"] = check_segment_contiguity(sim_paths)["segment_numbers"]
  res["fitted_plant"] = fitted_plant
  if clip_pinned:
    res["warning"] = (
      f"Plant fit hit clip bounds on fields: {', '.join(str(x) for x in clip_pinned)}; "
      "digital-twin plant parameters may be boundary-pinned."
    )
  res["cmd_replay_deltas"] = cmd_deltas
  res["real_metrics"] = {"A": split["arm_a"]["metrics"], "B": split["arm_b"]["metrics"]}
  res["sim_metrics"] = {"A": sim_a["metrics"], "B": sim_b["metrics"]}
  return res
