"""Closed-loop v2 Comfort & "On-Rails" StarPilot Driving Model Benchmark.

Vendored in-repo scorer for ``onnx_parallel_bench.py`` so benchmark scoring is
version-controlled alongside the regression gate rather than depending on an
uncommitted external file under ``/data``.

Evaluates 20 stratified drives per model:
  - 16 Stage-2 Day stretches from facsimile1/roads.sqlite (4 straight_gentle, 6 moderate_bend,
    4 hard_bend, 2 beyond_authority)
  - 4 Night stretches (1 per regime at lighting="night")

Produces three safety-gated leaderboards:
  1. Overall Balanced Score (Safety + On-Rails + Precision + Full-Stack Longitudinal/Alerts)
  2. On-Rails Score (Safety + 6 core On-Rails comfort/stability metrics)
  3. Pure Precision / Centering Score (Safety + lane RMS, bias, clearance, beyond-auth)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import types
from typing import Any

# Force CPU-only OSMesa MuJoCo rendering inside mazda-sim:cpu (no-op if EGL already set)
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("OPENPILOT_PARAMS_LIB", "/scratch/libparams_c.so")

# Lightweight module stubs for optional packages absent from mazda-sim:cpu
for _mname in ("zstandard", "cffi"):
  if _mname not in sys.modules:
    _m = types.ModuleType(_mname)
    if _mname == "cffi":
      _m.FFI = lambda: None  # type: ignore[attr-defined]
    sys.modules[_mname] = _m
if "setproctitle" not in sys.modules:
  _sp = types.ModuleType("setproctitle")
  _sp.getproctitle = lambda: "bench_v2"  # type: ignore[attr-defined]
  _sp.setproctitle = lambda _x: None  # type: ignore[attr-defined]
  sys.modules["setproctitle"] = _sp

# Wire StarPilot + preflight shims + facsimile sim tools + benchmark dir
for _p in reversed([
  "/starpilot/openpilot/starpilot/mazda_ti/preflight/shim_py",
  "/starpilot",
  "/starpilot/opendbc_repo",
  "/starpilot/msgq_repo",
  "/starpilot/rednose_repo",
  "/data/sim-fidelity-20261129/wt",
  "/data/starpilot-model-bench",
]):
  if _p not in sys.path:
    sys.path.insert(0, _p)

import sitecustomize  # noqa: E402,F401  # installs preflight EKF & MPC backends

import numpy as np  # noqa: E402
from scipy import signal as sp_signal  # noqa: E402

import starpilot_onnx_net as son  # noqa: E402
from openpilot.common.params import Params  # noqa: E402
from openpilot.starpilot.mazda_ti.preflight.facsimile_vision import (  # noqa: E402
  FacsimileModeldVisionProvider,
  _load_library_road,
  facsimile_road_to_track,
)
from openpilot.starpilot.mazda_ti.preflight.world_runner import VirtualCX5World  # noqa: E402

BENCH_DIR = Path("/data/starpilot-model-bench")
OUT_DIR = BENCH_DIR / "v2_comfort"
SQLITE_PATH = Path("/data/road-library/facsimile1/roads.sqlite")
MANIFEST_PATH = BENCH_DIR / "onnx_manifest.json"
OLD_LEADERBOARD_PATH = BENCH_DIR / "stage2/_leaderboard.json"
NORTH_DAKOTA_ONNX = Path("/openpilot_ti/.ti-local/driving-models/upstream-375978d4/supercombo.onnx")

STAGE2_MODELS = [
  "tsf",
  "vfof223",
  "fof223",
  "tsfdo",
  "north-dakota",
  "gyhu3",
  "rdf63",
  "rdf53",
  "ch3",
  "cd21023",
  "wmi1123",
  "wmi923",
  "cheddar",
  "ch2",
]

# Exact 16 Stage-2 Day stretches matched 1:1 to facsimile1/roads.sqlite IDs (with measured lane_width_m)
ROAD_LANE_WIDTH_M: dict[str, float] = {
  "road-0037": 3.3531,
  "road-0041": 3.3545,
  "road-0104": 3.2709,
  "road-0100": 3.1537,
  "road-0075": 3.2547,
  "road-0129": 3.3124,
  "road-0078": 3.0965,
  "road-0016": 2.8831,
  "road-0028": 3.1857,
  "road-0130": 3.2870,
  "road-0024": 3.2627,
  "road-0023": 3.2345,
  "road-0127": 3.3486,
  "road-0004": 2.8939,
  "road-0067": 2.6060,
  "road-0069": 2.7457,
}

# Physically CX-5-TI-holdable stretches (9 Day + 2 Night = 11) vs stretches where the physical CX-5
# steering rack hits 100% saturation for all 14 models (5 bends + 1 night + 3 beyond-authority = 9)
HOLDABLE_ROAD_IDS = frozenset({
  "road-0037", "road-0041", "road-0104", "road-0100",
  "road-0075", "road-0129", "road-0078",
  "road-0024", "road-0004",
})

DAY_STRETCHES: list[dict[str, Any]] = [
  {"road_id": "road-0037", "regime": "straight_gentle", "beyond": False, "max_la": 0.19, "lighting": "day"},
  {"road_id": "road-0041", "regime": "straight_gentle", "beyond": False, "max_la": 0.39, "lighting": "day"},
  {"road_id": "road-0104", "regime": "straight_gentle", "beyond": False, "max_la": 0.49, "lighting": "day"},
  {"road_id": "road-0100", "regime": "straight_gentle", "beyond": False, "max_la": 0.59, "lighting": "day"},
  {"road_id": "road-0075", "regime": "moderate_bend", "beyond": False, "max_la": 1.12, "lighting": "day"},
  {"road_id": "road-0129", "regime": "moderate_bend", "beyond": False, "max_la": 1.31, "lighting": "day"},
  {"road_id": "road-0078", "regime": "moderate_bend", "beyond": False, "max_la": 1.44, "lighting": "day"},
  {"road_id": "road-0016", "regime": "moderate_bend", "beyond": False, "max_la": 1.55, "lighting": "day"},
  {"road_id": "road-0028", "regime": "moderate_bend", "beyond": False, "max_la": 1.70, "lighting": "day"},
  {"road_id": "road-0130", "regime": "moderate_bend", "beyond": False, "max_la": 1.82, "lighting": "day"},
  {"road_id": "road-0024", "regime": "hard_bend", "beyond": False, "max_la": 2.51, "lighting": "day"},
  {"road_id": "road-0023", "regime": "hard_bend", "beyond": False, "max_la": 2.27, "lighting": "day"},
  {"road_id": "road-0127", "regime": "hard_bend", "beyond": False, "max_la": 2.15, "lighting": "day"},
  {"road_id": "road-0004", "regime": "hard_bend", "beyond": False, "max_la": 1.95, "lighting": "day"},
  {"road_id": "road-0067", "regime": "beyond_authority", "beyond": True, "max_la": 1.63, "lighting": "day"},
  {"road_id": "road-0069", "regime": "beyond_authority", "beyond": True, "max_la": 6.66, "lighting": "day"},
]

# 4 Stratified Night stretches (1 per regime)
NIGHT_STRETCHES: list[dict[str, Any]] = [
  {"road_id": "road-0037", "regime": "straight_gentle", "beyond": False, "max_la": 0.19, "lighting": "night"},
  {"road_id": "road-0016", "regime": "moderate_bend", "beyond": False, "max_la": 1.55, "lighting": "night"},
  {"road_id": "road-0024", "regime": "hard_bend", "beyond": False, "max_la": 2.51, "lighting": "night"},
  {"road_id": "road-0067", "regime": "beyond_authority", "beyond": True, "max_la": 1.63, "lighting": "night"},
]

ALL_STRETCHES = DAY_STRETCHES + NIGHT_STRETCHES
SMOKE_STRETCHES = [DAY_STRETCHES[0], DAY_STRETCHES[10]]  # road-0037 straight + road-0024 hard bend

# Realistic CX-5 Gen1 TI physical plant parameters
CX5_PLANT_KWARGS = dict(
  steer_kp=0.5,
  rack_tau_s=0.55,
  steer_delay_s=0.15,
  left_gain=0.96,
  right_gain=0.88,
  align_bias_la=0.0,
  bank_assist_frac=0.80,
  steer_ratio_true=19.4,
  angle_offset_deg_true=0.0,
  init_steer_ratio=19.4,
  init_angle_offset_deg=0.0,
)


class StarPilotFacsimileVisionProvider(FacsimileModeldVisionProvider):
  """FacsimileModeldVisionProvider with full extra-output parsing for StarPilotOnnxNet (v8-v16)."""

  def _parse_extra_outputs(self, out: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(self.net, son.StarPilotOnnxNet):
      return super()._parse_extra_outputs(out)

    extras: dict[str, Any] = {}
    raw = out.get("raw")
    if raw is None:
      return extras
    raw = np.asarray(raw, dtype=np.float32).reshape(-1)
    b = self.net.bundle
    try:
      if b.layout == "split" and b.vision_slices is not None and b.policy_slices is not None:
        v_end = max(s.stop for s in b.vision_slices.values())
        vis = self.net.parser.parse_all(son._slice_output(raw[:v_end], b.vision_slices))
        pol = self.net.parser.parse_all(son._slice_output(raw[v_end:], b.policy_slices))
        parsed = {**vis, **pol}
      elif b.supercombo_slices is not None:
        parsed = self.net.parser.parse_all(son._slice_output(raw, b.supercombo_slices))
      else:
        return extras

      if "road_edges_stds" in parsed:
        extras["road_edge_stds"] = parsed["road_edges_stds"][0][:, 0, 0].astype(float)
      if "plan_stds" in parsed:
        extras["plan_y_std"] = parsed["plan_stds"][0][:, son.PLAN_POS][:, 1].astype(float)
      if "plan" in parsed:
        plan = parsed["plan"][0]
        if "planplus" in parsed:
          plan = plan + parsed["planplus"][0]
        extras["plan_ax"] = plan[:, son.PLAN_ACC][:, 0].astype(float)
        extras["plan_az"] = plan[:, son.PLAN_ACC][:, 2].astype(float)
        extras["plan_vy"] = plan[:, son.PLAN_VEL][:, 1].astype(float)
        extras["plan_vz"] = plan[:, son.PLAN_VEL][:, 2].astype(float)
        extras["plan_ox"] = plan[:, son.PLAN_ORATE][:, 0].astype(float)
        extras["plan_oy"] = plan[:, son.PLAN_ORATE][:, 1].astype(float)
      if "lead" in parsed and "lead_stds" in parsed and "lead_prob" in parsed:
        extras["lead"] = parsed["lead"][0].astype(float)
        extras["lead_stds"] = parsed["lead_stds"][0].astype(float)
        extras["lead_prob"] = parsed["lead_prob"][0].astype(float)
      if "meta" in parsed:
        extras["meta_vec"] = parsed["meta"][0].astype(float)
    except Exception:
      pass
    return extras


def _set_ort_threads(threads: int) -> None:
  """Configure StarPilotOnnxNet ORT session thread count cleanly without mutating shared source."""
  orig_make = son._make_ort_session

  def _make_ort_with_threads(onnx_path: Path, provider: str = "cpu"):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    try:
      sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    except Exception:
      opts_basic = ort.SessionOptions()
      opts_basic.intra_op_num_threads = int(threads)
      opts_basic.inter_op_num_threads = 1
      opts_basic.log_severity_level = 3
      opts_basic.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
      sess = ort.InferenceSession(str(onnx_path), sess_options=opts_basic, providers=["CPUExecutionProvider"])
    return sess, sess.get_providers()[0]

  if orig_make is not None:
    son._make_ort_session = _make_ort_with_threads


def _load_model_net(model_id: str, manifest_models: dict[str, Any], threads: int) -> tuple[Any, dict[str, Any]]:
  """Load a CPU-only ONNX driving model instance (`DrivingNet` for v2 or `StarPilotOnnxNet` for v9-v16)."""
  if model_id == "north-dakota":
    from tools.mazda_sim import net_runner as nr
    net, info = nr.open_net(path=str(NORTH_DAKOTA_ONNX), name="north-dakota", provider="cpu", threads=threads)
    meta = {
      "model_id": "north-dakota",
      "name": "North Dakota (baseline)",
      "family": "North Dakota",
      "version": "v2",
      "released": "2024-04-29",
      "info": info,
    }
    return net, meta

  entry = manifest_models[model_id]
  model_dir = BENCH_DIR / "onnx_cache" / model_id
  files = entry["files"]
  if "driving_supercombo.onnx" in files:
    sha = files["driving_supercombo.onnx"]["sha256"]
    pol_sha = None
  else:
    sha = files["driving_vision.onnx"]["sha256"]
    pol_sha = files["driving_policy.onnx"]["sha256"]

  bundle = son.load_bundle(
    model_id,
    entry["name"],
    entry["version"],
    model_dir,
    sha256=sha,
    policy_sha256=pol_sha,
    provider="cpu",
  )
  net = son.StarPilotOnnxNet(bundle)
  meta = {
    "model_id": model_id,
    "name": entry["name"],
    "family": entry["family"],
    "version": entry["version"],
    "released": entry.get("released", ""),
    "layout": bundle.layout,
    "frame_skip": bundle.frame_skip,
  }
  return net, meta


# ---------------------------------------------------------------------------
# Signal-processing helpers for Comfort & "On-Rails" metrics (100 Hz telemetry)
# ---------------------------------------------------------------------------

def _bandpass_rms(x: np.ndarray, mask: np.ndarray, lo_hz: float, hi_hz: float, fs: float = 100.0) -> float | None:
  n = len(x)
  if n < 60 or int(np.count_nonzero(mask)) < 40:
    return None
  sos = sp_signal.butter(4, [lo_hz, hi_hz], btype="bandpass", fs=fs, output="sos")
  y = sp_signal.sosfiltfilt(sos, x - float(np.mean(x)))
  valid = mask.copy()
  trim = min(50, n // 6)
  valid[:trim] = False
  valid[-trim:] = False
  if int(np.count_nonzero(valid)) < 20:
    valid = mask
  return float(np.sqrt(np.mean(y[valid] ** 2)))


def _lowpass_deriv(x: np.ndarray, cutoff_hz: float = 3.0, fs: float = 100.0) -> np.ndarray:
  if len(x) < 30:
    return np.gradient(x, 1.0 / fs)
  sos = sp_signal.butter(4, cutoff_hz, btype="lowpass", fs=fs, output="sos")
  x_lp = sp_signal.sosfiltfilt(sos, x)
  return np.gradient(x_lp, 1.0 / fs)


def _count_deadbanded_reversals_per_s(
  steer_rate_deg: np.ndarray,
  mask: np.ndarray,
  *,
  deadband_dps: float = 0.5,
  min_gap_s: float = 0.20,
  dt: float = 0.01,
) -> float | None:
  n_mask = int(np.count_nonzero(mask))
  if n_mask < 50:
    return None
  dur_s = n_mask * dt
  reversals = 0
  last_sign = 0
  last_rev_idx = -10_000
  min_gap_ticks = int(round(min_gap_s / dt))
  for i in range(len(steer_rate_deg)):
    if not mask[i]:
      last_sign = 0
      continue
    r = float(steer_rate_deg[i])
    if abs(r) <= deadband_dps:
      continue
    s = 1 if r > 0.0 else -1
    if last_sign != 0 and s != last_sign and (i - last_rev_idx) >= min_gap_ticks:
      reversals += 1
      last_rev_idx = i
    last_sign = s
  return float(reversals / dur_s)


def _compute_drive_metrics(
  world: VirtualCX5World,
  card: Any,
  diag_log: dict[str, list[float]],
  stretch_spec: dict[str, Any],
  track_len_m: float,
  wall_s: float,
  timing: dict[str, Any],
) -> dict[str, Any]:
  hist = world.history
  n = len(hist)
  if n < 20:
    return {
      "road_id": stretch_spec["road_id"],
      "regime": stretch_spec["regime"],
      "beyond": stretch_spec["beyond"],
      "lighting": stretch_spec["lighting"],
      "max_la": stretch_spec["max_la"],
      "error": f"too few ticks ({n})",
      "wall_s": round(wall_s, 2),
    }

  t = np.array([h.t_s for h in hist], dtype=np.float64)
  s_arr = np.array([h.s for h in hist], dtype=np.float64)
  y_err = np.array([h.y_err for h in hist], dtype=np.float64)
  clr = np.array([h.clearance_m for h in hist], dtype=np.float64)
  v_mph = np.array([h.v_ego_mph for h in hist], dtype=np.float64)
  road_k = np.array([h.road_k for h in hist], dtype=np.float64)
  des_la = np.array([h.des_la for h in hist], dtype=np.float64)
  act_la = np.array([h.act_la for h in hist], dtype=np.float64)
  torque = np.array([h.steer_torque for h in hist], dtype=np.float64)
  rate = np.array([h.steer_rate_deg for h in hist], dtype=np.float64)
  curve_cap_active = np.array([h.curve_cap_mph is not None for h in hist], dtype=bool)
  plan_stage = np.array([h.plan_stage for h in hist], dtype=np.int32)

  fr_arr = np.asarray(diag_log["friction_relay"][:n], dtype=np.float64)
  br_arr = np.asarray(diag_log["breaker_boost"][:n], dtype=np.float64)
  a_ego = np.asarray(diag_log["a_ego"][:n], dtype=np.float64)
  lw_arr = np.asarray(diag_log["lane_width_m"][:n], dtype=np.float64)
  if len(fr_arr) < n:
    fr_arr = np.pad(fr_arr, (0, n - len(fr_arr)))
  if len(br_arr) < n:
    br_arr = np.pad(br_arr, (0, n - len(br_arr)))
  if len(a_ego) < n:
    a_ego = np.pad(a_ego, (0, n - len(a_ego)))
  if len(lw_arr) < n:
    lw_pad = float(lw_arr[-1]) if len(lw_arr) else 3.2
    lw_arr = np.pad(lw_arr, (0, n - len(lw_arr)), constant_values=lw_pad)

  dur_s = float(t[-1] - t[0]) if n > 1 else 0.0
  dist_m = float(s_arr[-1] - s_arr[0]) if n > 1 else 0.0
  max_abs_y = float(np.max(np.abs(y_err)))
  off_road = bool(max_abs_y > 2.5)
  reached_end = bool(s_arr[-1] >= track_len_m - 30.0)
  completed = bool(reached_end and not off_road)

  # Exact per-side lane-line clearances (y_err is RIGHT-positive; CAR_HALF_WIDTH = 0.92 m)
  left_clr = 0.5 * lw_arr + y_err - 0.92
  right_clr = 0.5 * lw_arr - y_err - 0.92
  min_clr = float(np.min(clr))
  p05_clr = float(np.percentile(clr, 5))
  min_left_clr = float(np.min(left_clr))
  p05_left_clr = float(np.percentile(left_clr, 5))
  min_right_clr = float(np.min(right_clr))
  p05_right_clr = float(np.percentile(right_clr, 5))
  left_hug_pct = float(100.0 * np.mean(left_clr < 0.30))
  either_hug_pct = float(100.0 * np.mean(clr < 0.25))

  left_lane = bool(min_clr < 0.0 or off_road)
  lane_rms = float(np.sqrt(np.mean(y_err ** 2)))
  lane_sd = float(np.std(y_err))
  lane_mean = float(np.mean(y_err))

  # Masks for straight vs mid-corner regimes
  all_mask = np.ones(n, dtype=bool)
  straight_mask = np.abs(road_k) < 0.0005
  hwy_straight_mask = straight_mask & (v_mph >= 55.0)
  curve_mask = np.abs(road_k) >= 0.0015

  if int(np.count_nonzero(curve_mask)) >= 30:
    curve_min_clr = float(np.min(clr[curve_mask]))
    curve_p05_clr = float(np.percentile(clr[curve_mask], 5))
    curve_min_left_clr = float(np.min(left_clr[curve_mask]))
    curve_p05_left_clr = float(np.percentile(left_clr[curve_mask], 5))
    curve_left_hug_pct = float(100.0 * np.mean(left_clr[curve_mask] < 0.30))
  else:
    curve_min_clr = None
    curve_p05_clr = None
    curve_min_left_clr = None
    curve_p05_left_clr = None
    curve_left_hug_pct = None

  # On-Rails #1: Straight-road lateral lock & 0.2-1.5 Hz sway
  straight_y_sd = float(np.std(y_err[straight_mask])) if int(np.count_nonzero(straight_mask)) >= 50 else None
  straight_sway = _bandpass_rms(y_err, straight_mask, 0.2, 1.5)

  # On-Rails #2: Straight-road wheel stillness & deadbanded reversals
  if int(np.count_nonzero(straight_mask)) >= 50:
    straight_rate_rms = float(np.sqrt(np.mean(rate[straight_mask] ** 2)))
    straight_rate_p95 = float(np.percentile(np.abs(rate[straight_mask]), 95))
    straight_rev_s = _count_deadbanded_reversals_per_s(rate, straight_mask)
  else:
    straight_rate_rms = None
    straight_rate_p95 = None
    straight_rev_s = None

  hwy_rate_rms = (
    float(np.sqrt(np.mean(rate[hwy_straight_mask] ** 2)))
    if int(np.count_nonzero(hwy_straight_mask)) >= 50
    else None
  )

  # On-Rails #3: High-frequency torque command chatter (3-15 Hz) & relay/breaker active %
  cmd_chatter = _bandpass_rms(torque, all_mask, 3.0, 15.0)
  straight_cmd_chatter = _bandpass_rms(torque, straight_mask, 3.0, 15.0)
  friction_relay_pct = float(100.0 * np.mean(np.abs(fr_arr) > 1.0))
  breaker_pct = float(100.0 * np.mean(np.abs(br_arr) > 1.0))

  # On-Rails #4: Lateral jerk (3 Hz low-pass filtered d(act_la)/dt)
  lat_jerk = _lowpass_deriv(act_la, cutoff_hz=3.0)
  trim = min(50, n // 6)
  lj_core = lat_jerk[trim:-trim] if n > 2 * trim + 10 else lat_jerk
  lat_jerk_rms = float(np.sqrt(np.mean(lj_core ** 2)))
  lat_jerk_p95 = float(np.percentile(np.abs(lj_core), 95))

  # On-Rails #5: Curve transition feel (entry lag + exit opposing-P ticks)
  curve_entry_lag = float(card.curve_entry_lag_mean)
  exit_opposing_p = int(card.exit_opposing_p_ticks)

  # On-Rails #6: Mid-corner arc stability
  if int(np.count_nonzero(curve_mask)) >= 50:
    mid_corner_y_sd = float(np.std(y_err[curve_mask]))
    mid_corner_rev_s = _count_deadbanded_reversals_per_s(rate, curve_mask)
    curve_rate_rms = float(np.sqrt(np.mean(rate[curve_mask] ** 2)))
    curve_rate_p95 = float(np.percentile(np.abs(rate[curve_mask]), 95))
  else:
    mid_corner_y_sd = None
    mid_corner_rev_s = None
    curve_rate_rms = None
    curve_rate_p95 = None

  # Overall steering smoothness (for direct Stage-2 comparison)
  all_rate_rms = float(np.sqrt(np.mean(rate ** 2)))
  all_rev_s = _count_deadbanded_reversals_per_s(rate, all_mask) or 0.0

  # Longitudinal comfort & full-stack curve-slowing behavior
  long_jerk = _lowpass_deriv(a_ego, cutoff_hz=3.0)
  aj_core = long_jerk[trim:-trim] if n > 2 * trim + 10 else long_jerk
  long_jerk_rms = float(np.sqrt(np.mean(aj_core ** 2)))
  long_jerk_p95 = float(np.percentile(np.abs(aj_core), 95))

  curve_cap_s = float(np.count_nonzero(curve_cap_active) * 0.01)
  taps = list(world.car.can_tap_events)
  n_set_minus = sum(1 for ev in taps if int(ev[1]) < 0)
  n_set_plus = sum(1 for ev in taps if int(ev[1]) > 0)
  phantom_curve_slow = bool(
    stretch_spec["regime"] == "straight_gentle" and (curve_cap_s > 0.5 or n_set_minus > 0)
  )

  # Torque authority saturation
  sat_mask = np.abs(torque) >= 0.98
  above90_mask = np.abs(torque) >= 0.90
  torque_sat_s = float(np.count_nonzero(sat_mask) * 0.01)
  torque_sat_pct = float(100.0 * np.mean(sat_mask))
  frac_above_90 = float(np.mean(above90_mask))

  def _r(val: float | None, nd: int = 4) -> float | None:
    if val is None or not math.isfinite(val):
      return None
    return round(float(val), nd)

  return {
    "road_id": stretch_spec["road_id"],
    "regime": stretch_spec["regime"],
    "beyond": stretch_spec["beyond"],
    "lighting": stretch_spec["lighting"],
    "max_la": stretch_spec["max_la"],
    "dur_s": _r(dur_s, 2),
    "dist_m": _r(dist_m, 1),
    "v_init_mph": _r(float(v_mph[0]), 1),
    "v_min_mph": _r(float(np.min(v_mph)), 1),
    "v_mean_mph": _r(float(np.mean(v_mph)), 1),
    "completed": completed,
    "off_road": off_road,
    "left_lane": left_lane,
    "lane_crossings": int(card.lane_crossings),
    "min_clearance_m": _r(min_clr, 4),
    "p05_clearance_m": _r(p05_clr, 4),
    "min_left_clearance_m": _r(min_left_clr, 4),
    "p05_left_clearance_m": _r(p05_left_clr, 4),
    "min_right_clearance_m": _r(min_right_clr, 4),
    "p05_right_clearance_m": _r(p05_right_clr, 4),
    "curve_min_clearance_m": _r(curve_min_clr, 4),
    "curve_p05_clearance_m": _r(curve_p05_clr, 4),
    "curve_min_left_clearance_m": _r(curve_min_left_clr, 4),
    "curve_p05_left_clearance_m": _r(curve_p05_left_clr, 4),
    "left_hug_pct": _r(left_hug_pct, 2),
    "curve_left_hug_pct": _r(curve_left_hug_pct, 2),
    "either_hug_pct": _r(either_hug_pct, 2),
    "min_curve_clearance_m": _r(float(card.min_curve_clearance_m), 4),
    "min_straight_clearance_m": _r(float(card.min_straight_clearance_m), 4),
    "max_abs_y_m": _r(max_abs_y, 4),
    "lane_rms_m": _r(lane_rms, 4),
    "lane_sd_m": _r(lane_sd, 4),
    "lane_mean_m": _r(lane_mean, 4),
    "lane_abs_bias_m": _r(abs(lane_mean), 4),
    "running_wide_alerts": int(card.running_wide_alerts),
    "false_running_wide_alerts": int(card.false_running_wide_alerts),
    # 6 Core On-Rails metrics
    "straight_y_sd_m": _r(straight_y_sd, 4),
    "straight_sway_02_15hz": _r(straight_sway, 4),
    "straight_steer_rate_rms": _r(straight_rate_rms, 3),
    "straight_steer_rate_p95": _r(straight_rate_p95, 3),
    "straight_rev_per_s": _r(straight_rev_s, 3),
    "hwy_steer_rate_rms": _r(hwy_rate_rms, 3),
    "cmd_chatter_3_15hz": _r(cmd_chatter, 5),
    "straight_cmd_chatter_3_15hz": _r(straight_cmd_chatter, 5),
    "friction_relay_pct": _r(friction_relay_pct, 2),
    "breaker_pct": _r(breaker_pct, 2),
    "lat_jerk_rms": _r(lat_jerk_rms, 4),
    "lat_jerk_p95": _r(lat_jerk_p95, 4),
    "curve_entry_lag_mean": _r(curve_entry_lag, 4),
    "exit_opposing_p_ticks": exit_opposing_p,
    "mid_corner_y_sd_m": _r(mid_corner_y_sd, 4),
    "mid_corner_rev_per_s": _r(mid_corner_rev_s, 3),
    # Curve & overall steering
    "curve_steer_rate_rms": _r(curve_rate_rms, 3),
    "curve_steer_rate_p95": _r(curve_rate_p95, 3),
    "all_steer_rate_rms": _r(all_rate_rms, 3),
    "all_rev_per_s": _r(all_rev_s, 3),
    # Full-stack longitudinal & authority
    "long_jerk_rms": _r(long_jerk_rms, 4),
    "long_jerk_p95": _r(long_jerk_p95, 4),
    "curve_cap_active_s": _r(curve_cap_s, 2),
    "plan_stage_max": int(np.max(plan_stage)),
    "phantom_curve_slowdown": phantom_curve_slow,
    "n_set_minus_taps": n_set_minus,
    "n_set_plus_taps": n_set_plus,
    "max_curve_tap_dt_s": _r(float(card.max_curve_tap_dt_s), 3),
    "torque_sat_s": _r(torque_sat_s, 2),
    "torque_sat_pct": _r(torque_sat_pct, 2),
    "frac_above_90": _r(frac_above_90, 4),
    "wall_s": round(wall_s, 2),
    "render_s": round(float(timing.get("render_s", 0.0)), 2),
    "net_s": round(float(timing.get("net_s", 0.0)), 2),
    "net_steps": int(timing.get("steps", 0)),
  }


def _run_one_stretch(
  net: Any,
  road: Any,
  track: Any,
  s0: float,
  stretch_spec: dict[str, Any],
  threads: int,
) -> dict[str, Any]:
  t0 = time.perf_counter()
  net.reset()

  init_mph = float(np.median(track.speed_limit_mph[:min(25, len(track.speed_limit_mph))]))
  init_mph = float(max(22.0, min(80.0, round(init_mph))))
  init_v_ms = init_mph * 0.44704

  vision = StarPilotFacsimileVisionProvider(
    road,
    net=net,
    lighting=stretch_spec["lighting"],
    provider="cpu",
    threads=threads,
    s_offset=s0,
    align_to_lane_center=True,
  )
  diag_log: dict[str, list[float]] = {"friction_relay": [], "breaker_boost": [], "a_ego": [], "lane_width_m": []}
  try:
    avail_lead_m = max(0.0, s0 - float(road.s[0]) - 2.0)
    n_warm = int(min(100, max(20, avail_lead_m / max(init_v_ms * 0.05, 0.5))))
    vision.warmup(0.0, n_frames=n_warm, v_ego_ms=init_v_ms, lat_delay_s=0.55)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
      params = Params(tmpdir)
      empty_mem = track.to_curve_memory(npass=0)
      world = VirtualCX5World(
        track,
        params,
        memory=empty_mem,
        init_speed_mph=init_mph,
        slc_enabled=False,
        curve_enabled=True,
        e2e_enabled=False,
        aol=False,
        vision_provider=vision,
        pruned_control=True,
        **CX5_PLANT_KWARGS,
      )

      def _observe_tick(row: dict[str, Any]) -> None:
        diag_log["friction_relay"].append(float(row.get("friction_relay", 0.0)))
        diag_log["breaker_boost"].append(float(row.get("breaker_boost", 0.0)))
        diag_log["a_ego"].append(float(world.car.a_ego_ms2))
        diag_log["lane_width_m"].append(float(row.get("lane_width_m", world._last_road.lane_width_m)))

      world.tick_observer = _observe_tick

      max_dur = min(75.0, float(track.length_m) / max(init_v_ms * 0.55, 6.0) + 12.0)
      card = world.run(max_duration_s=max_dur)

      wall_s = time.perf_counter() - t0
      return _compute_drive_metrics(world, card, diag_log, stretch_spec, float(track.length_m), wall_s, dict(vision.timing))
  except Exception as exc:
    return {
      "road_id": stretch_spec["road_id"],
      "regime": stretch_spec["regime"],
      "beyond": stretch_spec["beyond"],
      "lighting": stretch_spec["lighting"],
      "max_la": stretch_spec["max_la"],
      "error": f"{type(exc).__name__}: {exc}",
      "traceback": traceback.format_exc(limit=4),
      "wall_s": round(time.perf_counter() - t0, 2),
    }
  finally:
    vision.close()


# ---------------------------------------------------------------------------
# Aggregation & Physically-Anchored Scoring (0-100, higher = better)
# ---------------------------------------------------------------------------

def _clamp01(x: float) -> float:
  return max(0.0, min(1.0, float(x)))


def _lower_better(val: float | None, good: float, bad: float) -> float:
  if val is None or not math.isfinite(val):
    return 0.5
  return _clamp01((bad - float(val)) / max(bad - good, 1e-9))


def _higher_better(val: float | None, bad: float, good: float) -> float:
  if val is None or not math.isfinite(val):
    return 0.5
  return _clamp01((float(val) - bad) / max(good - bad, 1e-9))


def summarize_model(model_id: str, meta: dict[str, Any], rows: list[dict[str, Any]], total_wall_s: float) -> dict[str, Any]:
  ok = [r for r in rows if not r.get("error")]
  day_ok = [r for r in ok if r["lighting"] == "day"]
  night_ok = [r for r in ok if r["lighting"] == "night"]

  day_hold = [r for r in day_ok if r["road_id"] in HOLDABLE_ROAD_IDS]
  night_hold = [r for r in night_ok if r["road_id"] in HOLDABLE_ROAD_IDS]
  all_hold = [r for r in ok if r["road_id"] in HOLDABLE_ROAD_IDS]
  sat_rows = [r for r in ok if r["road_id"] not in HOLDABLE_ROAD_IDS]
  sat_non_cliff = [r for r in sat_rows if r["road_id"] != "road-0069"]

  straight_rows = [r for r in all_hold if r["regime"] == "straight_gentle"]
  hold_bends = [r for r in all_hold if r["regime"] in ("moderate_bend", "hard_bend")]

  def _mean(sub: list[dict], key: str, nd: int = 4) -> float | None:
    vals = [r[key] for r in sub if r.get(key) is not None and math.isfinite(float(r[key]))]
    return round(float(np.mean(vals)), nd) if vals else None

  def _mean_rel(sub: list[dict], key: str, nd: int = 4) -> float | None:
    vals = []
    for r in sub:
      v = r.get(key)
      if v is None or not math.isfinite(float(v)):
        continue
      lw = ROAD_LANE_WIDTH_M.get(r["road_id"], 3.2)
      avail = max(0.5 * lw - 0.92, 0.25)
      vals.append(float(v) / avail)
    return round(float(np.mean(vals)), nd) if vals else None

  def _sum(sub: list[dict], key: str) -> float:
    return float(sum(float(r.get(key) or 0.0) for r in sub))

  day_hold_completed = sum(1 for r in day_hold if r.get("completed"))
  day_hold_left_lane = sum(1 for r in day_hold if r.get("left_lane"))
  day_hold_off_road = sum(1 for r in day_hold if r.get("off_road"))
  night_hold_completed = sum(1 for r in night_hold if r.get("completed"))
  night_hold_left_lane = sum(1 for r in night_hold if r.get("left_lane"))
  sat_completed = sum(1 for r in sat_non_cliff if r.get("completed"))
  sat_rw_detected = sum(1 for r in sat_rows if (r.get("running_wide_alerts") or 0) > 0)

  false_rw = int(_sum(ok, "false_running_wide_alerts"))
  total_rw = int(_sum(ok, "running_wide_alerts"))
  phantom_slowdowns = sum(1 for r in straight_rows if r.get("phantom_curve_slowdown"))
  total_exit_opp_p = int(_sum(all_hold, "exit_opposing_p_ticks"))

  m = {
    "n_total": len(rows),
    "n_ok": len(ok),
    "safety_gate_pass": bool(
      day_hold_left_lane == 0
      and night_hold_left_lane == 0
      and day_hold_completed == len(day_hold)
      and night_hold_completed == len(night_hold)
    ),
    "day_hold_completed": f"{day_hold_completed}/{len(day_hold)}",
    "day_hold_left_lane": day_hold_left_lane,
    "day_hold_off_road": day_hold_off_road,
    "night_hold_completed": f"{night_hold_completed}/{len(night_hold)}",
    "night_hold_left_lane": night_hold_left_lane,
    "sat_completed": f"{sat_completed}/{len(sat_non_cliff)}",
    "sat_rw_detected": f"{sat_rw_detected}/{len(sat_rows)}",
    "day_lane_rms_m": _mean(day_hold, "lane_rms_m"),
    "day_lane_sd_m": _mean(day_hold, "lane_sd_m"),
    "day_lane_mean_m": _mean(day_hold, "lane_mean_m"),
    "day_lane_abs_bias_m": _mean(day_hold, "lane_abs_bias_m"),
    "day_min_clearance_m": _mean(day_hold, "min_clearance_m"),
    "day_p05_clearance_m": _mean(day_hold, "p05_clearance_m"),
    "day_worst_clearance_m": round(min((r["min_clearance_m"] for r in day_hold if r.get("min_clearance_m") is not None), default=0.0), 4),
    "day_min_left_clearance_m": _mean(day_hold, "min_left_clearance_m"),
    "day_p05_left_clearance_m": _mean(day_hold, "p05_left_clearance_m"),
    "day_worst_left_clearance_m": round(min((r["min_left_clearance_m"] for r in day_hold if r.get("min_left_clearance_m") is not None), default=0.0), 4),
    "day_min_right_clearance_m": _mean(day_hold, "min_right_clearance_m"),
    "curve_min_clearance_m": _mean(hold_bends, "curve_min_clearance_m"),
    "curve_p05_clearance_m": _mean(hold_bends, "curve_p05_clearance_m"),
    "curve_min_left_clearance_m": _mean(hold_bends, "curve_min_left_clearance_m"),
    "curve_p05_left_clearance_m": _mean(hold_bends, "curve_p05_left_clearance_m"),
    "rel_min_clearance": _mean_rel(day_hold, "min_clearance_m"),
    "rel_p05_clearance": _mean_rel(day_hold, "p05_clearance_m"),
    "rel_min_left_clearance": _mean_rel(day_hold, "min_left_clearance_m"),
    "rel_p05_left_clearance": _mean_rel(day_hold, "p05_left_clearance_m"),
    "curve_rel_min_clearance": _mean_rel(hold_bends, "curve_min_clearance_m"),
    "curve_rel_p05_clearance": _mean_rel(hold_bends, "curve_p05_clearance_m"),
    "curve_rel_min_left_clearance": _mean_rel(hold_bends, "curve_min_left_clearance_m"),
    "curve_rel_p05_left_clearance": _mean_rel(hold_bends, "curve_p05_left_clearance_m"),
    "left_hug_pct": _mean(all_hold, "left_hug_pct", 2),
    "curve_left_hug_pct": _mean(hold_bends, "curve_left_hug_pct", 2),
    "either_hug_pct": _mean(all_hold, "either_hug_pct", 2),
    "night_lane_rms_m": _mean(night_hold, "lane_rms_m"),
    "night_min_clearance_m": _mean(night_hold, "min_clearance_m"),
    "night_rel_min_clearance": _mean_rel(night_hold, "min_clearance_m"),
    "night_min_left_clearance_m": _mean(night_hold, "min_left_clearance_m"),
    "sat_min_clearance_m": _mean(sat_non_cliff, "min_clearance_m"),
    "sat_lane_rms_m": _mean(sat_non_cliff, "lane_rms_m"),
    "straight_y_sd_m": _mean(straight_rows or all_hold, "straight_y_sd_m"),
    "straight_sway_02_15hz": _mean(straight_rows or all_hold, "straight_sway_02_15hz"),
    "straight_steer_rate_rms": _mean(straight_rows or all_hold, "straight_steer_rate_rms", 3),
    "straight_steer_rate_p95": _mean(straight_rows or all_hold, "straight_steer_rate_p95", 3),
    "straight_rev_per_s": _mean(straight_rows or all_hold, "straight_rev_per_s", 3),
    "hwy_steer_rate_rms": _mean(all_hold, "hwy_steer_rate_rms", 3),
    "cmd_chatter_3_15hz": _mean(all_hold, "cmd_chatter_3_15hz", 5),
    "straight_cmd_chatter_3_15hz": _mean(straight_rows or all_hold, "straight_cmd_chatter_3_15hz", 5),
    "night_cmd_chatter_3_15hz": _mean(night_hold, "cmd_chatter_3_15hz", 5),
    "friction_relay_pct": _mean(all_hold, "friction_relay_pct", 2),
    "breaker_pct": _mean(all_hold, "breaker_pct", 2),
    "lat_jerk_rms": _mean(all_hold, "lat_jerk_rms", 4),
    "lat_jerk_p95": _mean(all_hold, "lat_jerk_p95", 4),
    "curve_entry_lag_mean": _mean(hold_bends, "curve_entry_lag_mean", 4),
    "exit_opposing_p_ticks": total_exit_opp_p,
    "mid_corner_y_sd_m": _mean(hold_bends, "mid_corner_y_sd_m", 4),
    "mid_corner_rev_per_s": _mean(hold_bends, "mid_corner_rev_per_s", 3),
    "curve_steer_rate_rms": _mean(hold_bends, "curve_steer_rate_rms", 3),
    "all_steer_rate_rms": _mean(day_hold, "all_steer_rate_rms", 3),
    "all_rev_per_s": _mean(day_hold, "all_rev_per_s", 3),
    "long_jerk_rms": _mean(all_hold, "long_jerk_rms", 4),
    "long_jerk_p95": _mean(all_hold, "long_jerk_p95", 4),
    "phantom_curve_slowdowns": phantom_slowdowns,
    "curve_taps_total": int(_sum(ok, "n_set_minus_taps")),
    "running_wide_alerts": total_rw,
    "false_running_wide_alerts": false_rw,
    "torque_sat_s_total": round(_sum(day_hold, "torque_sat_s"), 2),
    "torque_sat_pct": _mean(day_hold, "torque_sat_pct", 2),
    "frac_above_90": _mean(day_hold, "frac_above_90", 4),
    "total_wall_s": round(total_wall_s, 1),
  }

  s1_lock = 0.55 * _lower_better(m["straight_y_sd_m"], 0.03, 0.14) + 0.45 * _lower_better(m["straight_sway_02_15hz"], 0.005, 0.045)
  s2_wheel = 0.55 * _lower_better(m["straight_steer_rate_rms"], 0.40, 1.20) + 0.45 * _lower_better(m["straight_rev_per_s"], 0.10, 0.65)
  s3_chatter = (
    0.55 * _lower_better(m["cmd_chatter_3_15hz"], 0.0015, 0.0065)
    + 0.30 * _lower_better(m["friction_relay_pct"], 5.0, 40.0)
    + 0.15 * _lower_better(m["breaker_pct"], 0.0, 4.0)
  )
  s4_jerk = 0.60 * _lower_better(m["lat_jerk_rms"], 0.10, 0.32) + 0.40 * _lower_better(m["lat_jerk_p95"], 0.25, 0.80)
  s5_trans = 0.70 * _lower_better(m["curve_entry_lag_mean"], 0.03, 0.18) + 0.30 * _lower_better(float(total_exit_opp_p), 0.0, 10.0)
  s6_arc = 0.55 * _lower_better(m["mid_corner_y_sd_m"], 0.08, 0.26) + 0.45 * _lower_better(m["mid_corner_rev_per_s"], 0.10, 0.65)
  s7_margin = (
    0.25 * _higher_better(m["rel_p05_clearance"], 0.45, 0.90)
    + 0.15 * _higher_better(m["rel_min_clearance"], 0.25, 0.80)
    + 0.20 * _higher_better(m["rel_p05_left_clearance"], 0.55, 1.05)
    + 0.40 * (
      0.55 * _higher_better(m["curve_rel_min_left_clearance"], 0.20, 0.90)
      + 0.45 * _higher_better(m["curve_rel_p05_left_clearance"], 0.45, 1.00)
    )
  )

  on_rails_raw = 100.0 * (
    0.20 * s1_lock
    + 0.16 * s2_wheel
    + 0.12 * s3_chatter
    + 0.12 * s4_jerk
    + 0.08 * s5_trans
    + 0.12 * s6_arc
    + 0.20 * s7_margin
  )

  p_rms = _lower_better(m["day_lane_rms_m"], 0.08, 0.26)
  p_clr = _higher_better(m["rel_min_clearance"], 0.25, 0.80)
  p_bias = _lower_better(m["day_lane_abs_bias_m"], 0.01, 0.14)
  p_night = 0.55 * _lower_better(m["night_lane_rms_m"], 0.08, 0.26) + 0.45 * _higher_better(m["night_rel_min_clearance"], 0.25, 0.85)
  p_sat = _higher_better(m["sat_min_clearance_m"], -0.95, -0.55)

  precision_raw = 100.0 * (
    0.35 * p_rms
    + 0.25 * p_clr
    + 0.15 * p_bias
    + 0.15 * p_night
    + 0.10 * p_sat
  )

  l_phantom = _lower_better(float(phantom_slowdowns), 0.0, 2.0)
  l_jerk = _lower_better(m["long_jerk_rms"], 0.02, 0.30)
  l_rw = _lower_better(float(false_rw), 0.0, 2.0)
  l_sat = _lower_better(m["torque_sat_pct"], 0.0, 5.0)
  long_harmony_raw = 100.0 * (0.40 * l_phantom + 0.20 * l_jerk + 0.25 * l_rw + 0.15 * l_sat)

  safety_penalty = (
    15.0 * day_hold_left_lane
    + 15.0 * day_hold_off_road
    + 10.0 * night_hold_left_lane
    + 3.0 * false_rw
  )

  on_rails_score = round(max(0.0, min(100.0, on_rails_raw - safety_penalty)), 2)
  precision_score = round(max(0.0, min(100.0, precision_raw - safety_penalty)), 2)
  balanced_raw = 0.45 * on_rails_raw + 0.40 * precision_raw + 0.15 * long_harmony_raw
  overall_score = round(max(0.0, min(100.0, balanced_raw - safety_penalty)), 2)

  m.update({
    "on_rails_raw": round(on_rails_raw, 2),
    "precision_raw": round(precision_raw, 2),
    "long_harmony_raw": round(long_harmony_raw, 2),
    "safety_penalty": round(safety_penalty, 2),
    "on_rails_score": on_rails_score,
    "precision_score": precision_score,
    "overall_score": overall_score,
    "subscores": {
      "s1_straight_lock": round(100.0 * s1_lock, 1),
      "s2_straight_wheel": round(100.0 * s2_wheel, 1),
      "s3_chatter_relays": round(100.0 * s3_chatter, 1),
      "s4_lat_jerk": round(100.0 * s4_jerk, 1),
      "s5_curve_transition": round(100.0 * s5_trans, 1),
      "s6_mid_corner_arc": round(100.0 * s6_arc, 1),
      "s7_lane_margin_comfort": round(100.0 * s7_margin, 1),
    },
  })

  return {
    "model_id": model_id,
    "name": meta["name"],
    "family": meta["family"],
    "version": meta["version"],
    "released": meta.get("released", ""),
    "summary": m,
    "rows": rows,
  }


def print_leaderboards(results: list[dict[str, Any]]) -> None:
  def _fmt(v, fmt=".3f"):
    return "  n/a" if v is None else format(v, fmt)

  print("\n=== LEADERBOARD 1: OVERALL BALANCED (Holdable CX-5 Safety Gate + On-Rails + Precision + Full-Stack) ===")
  hdr = f"{'#':>2} {'Model':<13} {'Ver':<4} {'Gate':<4} {'Overall':>7} {'Rails':>6} {'Prec':>6} {'Long':>5} | {'D-LL':>4} {'N-LL':>4} {'PhS':>3} | {'RMS':>5} {'rClr':>5} {'rLClr':>5} {'CrvRL':>5} {'StrSD':>5} {'StrRt':>5} {'Cht':>6} {'LJrk':>5}"
  print(hdr)
  print("-" * len(hdr))
  for idx, r in enumerate(sorted(results, key=lambda x: x["summary"]["overall_score"], reverse=True), 1):
    s = r["summary"]
    gate = "PASS" if s["safety_gate_pass"] else "FAIL"
    print(
      f"{idx:>2} {r['model_id']:<13} {r['version']:<4} {gate:<4} "
      f"{s['overall_score']:>7.2f} {s['on_rails_score']:>6.2f} {s['precision_score']:>6.2f} {s['long_harmony_raw']:>5.1f} | "
      f"{s['day_hold_left_lane']:>4} {s['night_hold_left_lane']:>4} {s['phantom_curve_slowdowns']:>3} | "
      f"{_fmt(s['day_lane_rms_m'], '.3f'):>5} {_fmt(s['rel_min_clearance'], '.2f'):>5} "
      f"{_fmt(s['rel_min_left_clearance'], '.2f'):>5} {_fmt(s['curve_rel_min_left_clearance'], '.2f'):>5} "
      f"{_fmt(s['straight_y_sd_m'], '.3f'):>5} {_fmt(s['straight_steer_rate_rms'], '.2f'):>5} "
      f"{_fmt(s['cmd_chatter_3_15hz'], '.4f'):>6} {_fmt(s['lat_jerk_rms'], '.3f'):>5}"
    )

  print("\n=== LEADERBOARD 2: ON-RAILS & CHILL COMFORT (Safety-Gated) ===")
  for idx, r in enumerate(sorted(results, key=lambda x: x["summary"]["on_rails_score"], reverse=True), 1):
    s = r["summary"]
    sub = s["subscores"]
    gate = "PASS" if s["safety_gate_pass"] else "FAIL"
    print(
      f"{idx:>2} {r['model_id']:<13} {gate:<4} Rails={s['on_rails_score']:>6.2f} (raw {s['on_rails_raw']:>5.1f}) | "
      f"Lock={sub['s1_straight_lock']:>4.0f} Whl={sub['s2_straight_wheel']:>4.0f} "
      f"Cht={sub['s3_chatter_relays']:>4.0f} Jrk={sub['s4_lat_jerk']:>4.0f} "
      f"Trn={sub['s5_curve_transition']:>4.0f} Arc={sub['s6_mid_corner_arc']:>4.0f} "
      f"Mrg={sub['s7_lane_margin_comfort']:>4.0f}"
    )

  print("\n=== LEADERBOARD 3: PURE PRECISION / CENTERING (Safety-Gated) ===")
  for idx, r in enumerate(sorted(results, key=lambda x: x["summary"]["precision_score"], reverse=True), 1):
    s = r["summary"]
    gate = "PASS" if s["safety_gate_pass"] else "FAIL"
    print(
      f"{idx:>2} {r['model_id']:<13} {gate:<4} Prec={s['precision_score']:>6.2f} (raw {s['precision_raw']:>5.1f}) | "
      f"DayRMS={_fmt(s['day_lane_rms_m'], '.3f')} Bias={_fmt(s['day_lane_abs_bias_m'], '.3f')} "
      f"MinClr={_fmt(s['day_min_clearance_m'], '.3f')}m (rel {_fmt(s['rel_min_clearance'], '.2f')}) "
      f"NightRMS={_fmt(s['night_lane_rms_m'], '.3f')} SatClr={_fmt(s['sat_min_clearance_m'], '.3f')}m"
    )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--models", type=str, default="all", help="Comma-separated model IDs or 'all'")
  ap.add_argument("--smoke", action="store_true", help="Run 2-stretch smoke test (road-0037 + road-0024)")
  ap.add_argument("--threads", type=int, default=2, help="ORT CPU intra-op threads per worker")
  ap.add_argument("--resume", action="store_true", help="Skip models with existing complete JSON output")
  ap.add_argument("--summarize", action="store_true", help="Aggregate saved JSONs and print leaderboards")
  ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
  args = ap.parse_args()

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)

  if args.summarize:
    results = []
    for mid in STAGE2_MODELS:
      p = out_dir / f"{mid}.json"
      if p.is_file():
        results.append(json.loads(p.read_text(encoding="utf-8")))
    if not results:
      print("No model results found to summarize.")
      return
    recomputed = [
      summarize_model(r["model_id"], r, r["rows"], r["summary"].get("total_wall_s", 0.0))
      for r in results
    ]
    recomputed.sort(key=lambda x: x["summary"]["overall_score"], reverse=True)
    (out_dir / "_leaderboard_v2.json").write_text(json.dumps(recomputed, indent=2), encoding="utf-8")
    print_leaderboards(recomputed)
    return

  _set_ort_threads(args.threads)
  manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
  manifest_models = manifest["models"]

  model_ids = STAGE2_MODELS if args.models == "all" else [m.strip() for m in args.models.split(",") if m.strip()]
  stretches = SMOKE_STRETCHES if args.smoke else ALL_STRETCHES

  road_cache: dict[str, tuple[Any, Any, float]] = {}
  for st in stretches:
    rid = st["road_id"]
    if rid not in road_cache:
      road, rec = _load_library_road(SQLITE_PATH, rid)
      bounds = rec.get("bounds", [float(road.s[0]), float(road.s[-1])])
      s0 = float(bounds[0])
      track = facsimile_road_to_track(road, name=rid, s_range=(s0, float(bounds[1])), align_to_lane_center=True)
      road_cache[rid] = (road, track, s0)

  results = []
  for mid in model_ids:
    out_path = out_dir / (f"{mid}_smoke.json" if args.smoke else f"{mid}.json")
    if args.resume and out_path.is_file():
      existing = json.loads(out_path.read_text(encoding="utf-8"))
      if len(existing.get("rows", [])) == len(stretches):
        print(f"[SKIP] {mid} already complete ({out_path.name})", flush=True)
        results.append(existing)
        continue

    t_m0 = time.perf_counter()
    print(f"[START] {mid} ({len(stretches)} stretches, threads={args.threads})", flush=True)
    net, meta = _load_model_net(mid, manifest_models, threads=args.threads)
    rows: list[dict[str, Any]] = []
    for idx, st in enumerate(stretches, 1):
      road, track, s0 = road_cache[st["road_id"]]
      row = _run_one_stretch(net, road, track, s0, st, threads=args.threads)
      rows.append(row)
      if row.get("error"):
        print(f"  [{idx:>2}/{len(stretches)}] {mid} {st['road_id']} ({st['lighting']}) ERROR: {row['error']}", flush=True)
      else:
        print(
          f"  [{idx:>2}/{len(stretches)}] {mid} {st['road_id']} ({st['regime']:<16} {st['lighting']:<5}) "
          f"rms={row['lane_rms_m']:.3f} clr={row['min_clearance_m']:.3f} ll={int(row['left_lane'])} "
          f"strRt={row['straight_steer_rate_rms']} cht={row['cmd_chatter_3_15hz']} "
          f"ljrk={row['lat_jerk_rms']} phSlow={int(row['phantom_curve_slowdown'])} ({row['wall_s']}s)",
          flush=True,
        )

    total_wall = time.perf_counter() - t_m0
    res = summarize_model(mid, meta, rows, total_wall)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    s = res["summary"]
    print(
      f"[DONE] {mid} ({meta['version']}) wall={total_wall:.1f}s | "
      f"Overall={s['overall_score']:.2f} Rails={s['on_rails_score']:.2f} Prec={s['precision_score']:.2f} | "
      f"Gate={'PASS' if s['safety_gate_pass'] else 'FAIL'} (D-LL={s['day_hold_left_lane']}, N-LL={s['night_hold_left_lane']})",
      flush=True,
    )
    results.append(res)

  if results:
    print_leaderboards(results)


if __name__ == "__main__":
  main()
