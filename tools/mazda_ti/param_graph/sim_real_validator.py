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

from . import bootstrap_starpilot_paths
from .common_metrics import (
  CAR_HALF_WIDTH_M,
  DriveMetricsAccumulator,
  METRIC_BY_ID,
  MPH,
  TelemetryFrame,
  expand_rlog_inputs,
  metrics_from_rlogs,
)
from .sensitivity_sweep import RegimeSpec, run_virtual_cx5_point

_SEG_NUM_RE = re.compile(r"--(\d+)(?:[/\\]rlog\.zst)?$")


def check_segment_contiguity(paths: Sequence[Path]) -> dict[str, Any]:
  """Verify whether a list of rlog segment paths forms a single contiguous segment sequence.

  Never emits raw paths or route identifiers — returns only segment numbers and gap status.
  """
  if len(paths) <= 1:
    return {"contiguous": True, "segment_numbers": [], "gaps": []}
  seg_nums: list[int] = []
  for p in paths:
    m = _SEG_NUM_RE.search(str(p.parent.name))
    if not m:
      m = _SEG_NUM_RE.search(str(p))
    if m:
      seg_nums.append(int(m.group(1)))
  if len(seg_nums) != len(paths):
    return {"contiguous": True, "segment_numbers": seg_nums, "gaps": [], "note": "unnumbered_segments"}
  gaps: list[tuple[int, int]] = []
  for a, b in zip(seg_nums, seg_nums[1:]):
    if b != a + 1:
      gaps.append((a, b))
  return {
    "contiguous": len(gaps) == 0,
    "segment_numbers": seg_nums,
    "gaps": gaps,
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
    lac = LatControlTorque(cp, ci, 0.01)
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


def _metric_noise_floor(metric_id: str, base_val: float | None) -> float:
  """Minimum meaningful delta threshold per metric so tiny numerical noise isn't scored as a sign flip."""
  abs_floors = {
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
  floor = abs_floors.get(metric_id, 0.02)
  if base_val is not None and math.isfinite(base_val):
    floor = max(floor, 0.03 * abs(float(base_val)))
  return floor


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
  meta_a = real_a.get("meta") or {}
  meta_b = real_b.get("meta") or {}

  # 1. Confounder audit
  confounders: list[str] = []
  drifts: list[str] = []

  va, vb = exp_a.get("mean_v_ego_ms"), exp_b.get("mean_v_ego_ms")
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
    sa = float(plant_a.get("rack_stiction_counts") or 0.0)
    sb = float(plant_b.get("rack_stiction_counts") or 0.0)
    if sa > 0.0 and sb > 0.0 and abs(sb - sa) > 20.0:
      drifts.append(f"stiction_drift:{sb - sa:+.1f}counts")

  if confounders:
    confounder_status = "confounded"
  elif drifts:
    confounder_status = "plant_drifted"
  else:
    confounder_status = "clean_ab"

  # 2. Per-metric differential scoring
  per_metric: dict[str, Any] = {}
  active_comparisons = 0
  sign_matches = 0
  gain_ratios: list[float] = []
  fault_counts = {"aligned": 0, "sim_physics_or_vision_gap": 0, "controller_or_param_bug": 0, "below_noise": 0}

  for m_id in METRIC_BY_ID:
    ra, rb = rm_a.get(m_id), rm_b.get(m_id)
    sa, sb = sm_a.get(m_id), sm_b.get(m_id)
    if None in (ra, rb, sa, sb):
      continue
    d_real = float(rb) - float(ra)
    d_sim = float(sb) - float(sa)
    floor = _metric_noise_floor(m_id, float(ra))

    if abs(d_real) < floor and abs(d_sim) < floor:
      fault_counts["below_noise"] += 1
      per_metric[m_id] = {
        "delta_real": round(d_real, 5),
        "delta_sim": round(d_sim, 5),
        "sign_match": None,
        "gain_ratio": None,
        "localization": "below_noise",
      }
      continue

    active_comparisons += 1
    same_sign = (d_real * d_sim) > 0.0
    if same_sign:
      sign_matches += 1
    ratio = (d_real / d_sim) if abs(d_sim) >= floor else None
    if ratio is not None and math.isfinite(ratio):
      gain_ratios.append(ratio)

    # 3-way fault localization
    cmd_d = cmd_replay_deltas.get(m_id) if cmd_replay_deltas else None
    if same_sign and (ratio is None or 0.5 <= ratio <= 2.0):
      loc = "aligned"
    elif cmd_d is not None and abs(cmd_d - d_real) > max(floor * 2.0, 0.5 * abs(d_real)):
      loc = "controller_or_param_bug"
    else:
      loc = "sim_physics_or_vision_gap"
    fault_counts[loc] += 1

    per_metric[m_id] = {
      "delta_real": round(d_real, 5),
      "delta_sim": round(d_sim, 5),
      "sign_match": bool(same_sign),
      "gain_ratio": round(float(ratio), 4) if ratio is not None else None,
      "localization": loc,
    }

  sign_rate = (sign_matches / active_comparisons) if active_comparisons > 0 else None
  med_gain = round(float(np.median(gain_ratios)), 4) if gain_ratios else None

  # Strict evidence boundary: never promote confounded or plant_drifted pairs to verified!
  if confounder_status == "confounded":
    confidence = "confounded_unqualified"
  elif confounder_status == "plant_drifted":
    confidence = "directional_only"
  elif sign_rate is None:
    confidence = "insufficient_signal"
  elif sign_rate >= 0.75 and (med_gain is None or 0.5 <= med_gain <= 2.0):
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
  if active_ticks < 500:
    parity["status"] = "insufficient_active_exposure"
  elif not contiguity["contiguous"]:
    parity["status"] = "non_contiguous_segments"
  else:
    parity["status"] = "scored"
  return {
    "label": label,
    "source_lock": _source_lock(paths),
    "contiguity": contiguity,
    "track_length_m": round(float(track.length_m), 1),
    "fitted_plant": asdict(plant_cfg),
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


def split_ab_metrics_from_event_stream(events: Iterable[Any]) -> dict[str, Any]:
  """Split a single drive's event stream into Arm A vs. Arm B canonical metrics using logged `ti_ab` events.

  Excludes transition ramps and wash-in intervals so only steady, clean Arm A and Arm B frames are scored.
  """
  from collections import deque
  import json

  acc = {"A": DriveMetricsAccumulator(dt_nominal=0.01), "B": DriveMetricsAccumulator(dt_nominal=0.01)}
  ab_cfg: dict[str, Any] | None = None
  ab_events_seen = 0
  cur_arm: str | None = None
  in_block = False
  wash_until_ns = 0

  git_commit = ""
  git_branch = ""
  active_model = ""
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
        app_cts = int(round(app_tq * max(ti_max, 1.0)))
        diffs = [
          abs(int(round(r_val * max(ti_max, 1.0))) - app_cts)
          for cc_t, r_val in req_hist
          if (t_ns == 0 or cc_t == 0 or (-2_000_000 <= (t_ns - cc_t) <= 30_000_000))
        ]
        co_rate_limited = (min(diffs) > 1) if diffs else (abs(int(round(req_tq * max(ti_max, 1.0))) - app_cts) > 1)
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
            last_y_err = -0.5 * (ly + ry)
            last_lane_w = ry - ly
          else:
            last_y_err = last_lane_w = None
        else:
          last_y_err = last_lane_w = None
      except Exception:
        last_y_err = last_lane_w = None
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
      if not any(tok in raw_msg for tok in ("ti_ab", "ti_curve_plan", "onlineFriction")):
        continue
      try:
        obj = json.loads(raw_msg)
        ctx = obj.get("msg") if isinstance(obj.get("msg"), dict) else obj
        if not isinstance(ctx, dict):
          continue
        ev_name = ctx.get("event")
        if ev_name == "ti_ab":
          ab_events_seen += 1
          kind = ctx.get("kind")
          ev_mono = int(ctx.get("mono_ns") or t_ns)
          if kind == "config":
            ab_cfg = {
              "setting": str(ctx.get("setting", "")),
              "a": ctx.get("a"),
              "b": ctx.get("b"),
              "block_s": float(ctx.get("block_s", 240.0)),
              "wash_in_s": float(ctx.get("wash_in_s", 12.0)),
              "seed": ctx.get("seed"),
            }
            cur_arm = "A"
            in_block = False
          elif kind == "switch":
            s_to = float(ctx.get("s_to", 0.0))
            cur_arm = "A" if s_to == 0.0 else "B"
            wash_frames = int(ctx.get("wash_frames", 0) or 0)
            wash_until_ns = ev_mono + wash_frames * 10_000_000
          elif kind == "block_start":
            arm = str(ctx.get("arm", ""))
            if arm in ("A", "B"):
              cur_arm = arm
              in_block = True
          elif kind in ("block_end", "release", "error"):
            in_block = False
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
      if not (in_block and cur_arm in ("A", "B") and (t_ns == 0 or t_ns >= wash_until_ns)):
        continue
      cs = ev.carState
      v = float(cs.vEgo)
      sd = float(cs.steeringAngleDeg)
      sr = float(cs.steeringRateDeg)
      sp = bool(cs.steeringPressed)
      cluster_ms = set_ms = 0.0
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
      acc[cur_arm].add(TelemetryFrame(
        t_s=t_s, v_ego=v, lat_active=lat, steering_pressed=sp,
        steer_angle_deg=sd, steer_rate_deg=sr,
        req_torque=req_tq, applied_torque=app_tq if has_app_tq else req_tq,
        rate_limited_override=co_rate_limited if has_app_tq else None,
        ti_max=ti_max, lkas_blocked=lkas_blocked, lkas_effective=lkas_eff,
        des_la=des_la, setpoint_la=setpoint_la, act_la=act_la,
        y_err=last_y_err, lane_width_m=last_lane_w, clearance_m=clr,
        pid_p=pid_p, pid_i=pid_i, saturated=saturated, breaker_boost=breaker_boost,
        online_friction=online_fric, online_angle_floor=online_floor, online_alpha=online_alpha,
        plan_stage=last_plan_stage, plan_ceil=last_plan_ceil,
        v_ego_mph=v / MPH, cluster_mph=cluster_ms / MPH, set_mph=set_ms / MPH,
        lead_present=last_lead, lp_source=last_lp_source, a_target=last_a_target,
      ))

  meta = {
    "git_commit": git_commit,
    "git_branch": git_branch,
    "driving_model": active_model or "(not logged)",
  }
  arm_a = {**acc["A"].finalize(), "meta": dict(meta)}
  arm_b = {**acc["B"].finalize(), "meta": dict(meta)}
  return {
    "ab_config": ab_cfg,
    "ab_events_seen": ab_events_seen,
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

  split = split_ab_metrics_from_event_stream(_iter_events())
  ab_cfg = split["ab_config"]
  if not ab_cfg or not ab_cfg.get("setting"):
    raise ValueError("No `ti_ab` config event found in the supplied rlogs.")

  setting = str(ab_cfg["setting"])
  val_a = float(ab_cfg["a"])
  val_b = float(ab_cfg["b"])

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
  res["ab_config"] = ab_cfg
  res["arm_exposure"] = {"A": split["arm_a"]["exposure"], "B": split["arm_b"]["exposure"]}
  res["sim_segments"] = check_segment_contiguity(sim_paths)["segment_numbers"]
  res["fitted_plant"] = asdict(plant)
  res["cmd_replay_deltas"] = cmd_deltas
  res["real_metrics"] = {"A": split["arm_a"]["metrics"], "B": split["arm_b"]["metrics"]}
  res["sim_metrics"] = {"A": sim_a["metrics"], "B": sim_b["metrics"]}
  return res
