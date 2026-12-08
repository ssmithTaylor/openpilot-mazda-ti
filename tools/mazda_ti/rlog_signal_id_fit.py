"""Empirical Mazda CX-5 Gen1 Torque Interceptor physics & CAN signal-ID investigator.

Reads real StarPilot/openpilot rlogs (`.zst`) inside Docker (`starpilot-preflight:latest`)
and measures four empirical physical questions to anchor Tier B (B2/B3/B4) & Tier C:

  1. CAN 0x075 signal identity disambiguation (bytes 2-3 and bytes 4-5) across
     straight, curve, standstill/crawl, low-speed, high-speed, and wet-slip regimes.
  2. CAN 0x240 STEER_TORQUE_MOTOR characterization (cadence, sign, latency, OLS R^2,
     and stuck-vs-moving stiction separation test).
  3. Speed-binned rack lag tau(v) and transport delay theta(v) (25-40, 40-55, 55-65,
     65-75 mph) via causal FOPDT identification on clean engaged hands-off dry driving.
  4. Low-torque (0.43 -> 0.85) shape error vs physical Coulomb friction deadzone
     f(u - F_c), split by cold start (0-5 min) vs warmed-up (>15 min) and left vs right.

PRIVACY (NON-NEGOTIABLE):
  Never reads, prints, or persists GPS coordinates, LAN IPs, dongle IDs, route hashes,
  or VINs. All drives are keyed exclusively by anonymized labels (e.g. `drive_002f`,
  `drive_0026_wet`, `drive_0030`) and numeric segment indices.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any

import numpy as np
from scipy import signal as sp_signal

# Auto-bootstrap StarPilot cereal & opendbc paths when inside starpilot-preflight container
for _p in (
  "/starpilot/openpilot/starpilot/mazda_ti/preflight/shim_py",
  "/starpilot",
  "/starpilot/openpilot",
  "/starpilot/opendbc_repo",
  "/starpilot/msgq_repo",
):
  if Path(_p).exists() and _p not in sys.path:
    sys.path.insert(0, _p)

MPH_TO_MS = 0.44704
GRAVITY = 9.81

# Reference Mazda CX-5 Gen1 TI lateral plant tables (matches opendbc/car/mazda/lateral_plant.py)
V_BP = np.array([7.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 35.0], dtype=np.float64)
Q_BP = np.array([2.79e-6, 3.14e-6, 3.49e-6, 4.00e-6, 4.51e-6, 4.96e-6, 4.96e-6, 4.96e-6], dtype=np.float64)
GS_BP = np.array([1.21e-3, 1.21e-3, 1.31e-3, 1.88e-3, 2.14e-3, 2.34e-3, 2.41e-3, 2.41e-3], dtype=np.float64)
PLANT_K_EFF = 0.90
PLANT_EFF_MAX = 308.0
PLANT_U_KNEE = 150.0
PLANT_TI_MAX = 600.0

# Reference existing firmware/code constants to compare empirical fits against
PLANNER_YAW_SCALE = -0.00017243215217366658
PLANNER_YAW_OFF = 3.103220229446863
CARSTATE_LAT_ACCEL_OFF = 14.31
CARSTATE_LAT_ACCEL_DIV = 93.857

SPEED_BINS_MPH: tuple[tuple[str, float, float], ...] = (
  ("25_40_mph", 25.0, 40.0),
  ("40_55_mph", 40.0, 55.0),
  ("55_65_mph", 55.0, 65.0),
  ("65_75_mph", 65.0, 75.0),
)

TORQUE_BINS_COUNTS: tuple[tuple[str, float, float], ...] = (
  ("40_80", 40.0, 80.0),
  ("80_120", 80.0, 120.0),
  ("120_160", 120.0, 160.0),
  ("160_200", 160.0, 200.0),
  ("200_250", 200.0, 250.0),
  ("250_300", 250.0, 300.0),
  ("300_400", 300.0, 400.0),
  ("400_550", 400.0, 550.0),
)


# ---------------------------------------------------------------------------
# Privacy helpers
# ---------------------------------------------------------------------------

def sanitize_drive_label(raw: str) -> str:
  """Return a privacy-safe anonymized drive label (strips route hashes / paths)."""
  base = Path(raw).name if raw else "drive"
  # Strip any 8-hex--10-hex route hash pattern if inadvertently passed
  base = re.sub(r"[0-9a-fA-F]{8}--[0-9a-fA-F]{8,16}", "route", base)
  base = re.sub(r"[^a-zA-Z0-9_]+", "_", base).strip("_").lower()
  if base.startswith("rlogs_"):
    base = "drive_" + base[len("rlogs_"):]
  elif not base.startswith("drive_"):
    base = "drive_" + base
  return base


def _segment_index_from_path(path: Path) -> int:
  s = str(path)
  m = re.search(r"--(\d+)(?:[/\\]|--|$)", s)
  if m:
    return int(m.group(1))
  m2 = re.search(r"seg[_-]?(\d+)", s, re.IGNORECASE)
  if m2:
    return int(m2.group(1))
  return 0


# ---------------------------------------------------------------------------
# Pure CAN decoders (bit-exact against opendbc/dbc/mazda_2017.dbc)
# ---------------------------------------------------------------------------

def decode_0x075(dat: bytes) -> dict[str, int]:
  """Decode candidate interpretations of CAN 0x075 (STEER_RELATED, bus 0)."""
  if len(dat) < 6:
    raise ValueError("0x075 frame must have >= 6 bytes")
  b23_u16_be = (dat[2] << 8) | dat[3]
  b23_12_raw = ((dat[2] & 0x0F) << 8) | dat[3]
  b23_12_off2000 = b23_12_raw - 2000
  b23_top4 = (dat[2] >> 4) & 0x0F
  b23_s16_be = struct.unpack(">h", dat[2:4])[0]
  b23_u16_le = (dat[3] << 8) | dat[2]
  b45_u16_be = (dat[4] << 8) | dat[5]
  b45_s16_be = struct.unpack(">h", dat[4:6])[0]
  b45_u16_le = (dat[5] << 8) | dat[4]
  b45_s16_le = struct.unpack("<h", dat[4:6])[0]
  return {
    "ctr": int(dat[0]),
    "b23_u16_be": int(b23_u16_be),
    "b23_12_off2000": int(b23_12_off2000),
    "b23_top4": int(b23_top4),
    "b23_s16_be": int(b23_s16_be),
    "b23_u16_le": int(b23_u16_le),
    "b45_u16_be": int(b45_u16_be),
    "b45_s16_be": int(b45_s16_be),
    "b45_u16_le": int(b45_u16_le),
    "b45_s16_le": int(b45_s16_le),
  }


def decode_0x078_ay(dat: bytes) -> float:
  """Decode 0x078 BRAKE.VEHICLE_ACC_Y (8|13@0+ scale=0.001 offset=-4.096)."""
  raw_y = ((dat[1] & 0x01) << 12) | (dat[2] << 4) | (dat[3] >> 4)
  return float(raw_y * 0.001 - 4.096)


def decode_0x240(dat: bytes) -> tuple[float, float, float]:
  """Decode 0x240 STEER_TORQUE -> (steer_torque_motor, steer_torque_sensor, sensor1)."""
  sensor = float(dat[0] - 127)
  sensor1 = float(dat[4] - 128)
  raw15 = ((dat[5] & 0x7F) << 8) | dat[6]
  if raw15 >= 0x4000:
    raw15 -= 0x8000
  motor = float(raw15 * 0.1)
  return motor, sensor, sensor1


def decode_0x241(dat: bytes) -> tuple[float, float, float, bool]:
  """Decode 0x241 STEER_RATE -> (lkas_effective, lkas_request_echo, steer_angle_rate, lkas_block)."""
  lkas_req = float((((dat[0] & 0x0F) << 8) | dat[1]) - 2048)
  rate = float(((dat[2] << 8) | dat[3]) * 0.25 - 8192.0)
  eff = float((((dat[4] << 4) | (dat[5] >> 4)) - 2048))
  blocked = bool((dat[6] >> 2) & 1)
  return eff, lkas_req, rate, blocked


def decode_lkas_req_12(dat: bytes) -> float:
  """Decode 12-bit signed LKAS_REQUEST (3|12@0+ offset=-2048) from 0x243 or 0x249."""
  return float((((dat[0] & 0x0F) << 8) | dat[1]) - 2048)


def decode_0x24a(dat: bytes) -> tuple[float, int, bool]:
  """Decode 0x24A TI_FEEDBACK -> (ti_torque_sensor, state, ramp_down)."""
  return float(dat[0] - 127), int(dat[3]), bool(dat[6] == 1)


def decode_0x09a_wiper(dat: bytes) -> bool:
  """Decode 0x09A BLINK_INFO front wiper active (WIPER_LO or WIPER_HI)."""
  return bool(((dat[4] >> 1) & 1) or ((dat[4] >> 2) & 1))


# ---------------------------------------------------------------------------
# Vectorized Mazda CX-5 Gen1 TI steady-state lateral plant forward model
# ---------------------------------------------------------------------------

def plant_forward_vec(
  u_ti_left: np.ndarray,
  v_ego: np.ndarray,
  *,
  u_stock_left: np.ndarray | None = None,
  lkas_effective: np.ndarray | None = None,
  lkas_blocked: np.ndarray | None = None,
  use_measured_eff: bool = False,
) -> np.ndarray:
  """Steady-state lateral acceleration (m/s^2, LEFT+) from commanded TI + stock torque."""
  u_ti = np.clip(np.asarray(u_ti_left, dtype=np.float64), -PLANT_TI_MAX, PLANT_TI_MAX)
  v = np.asarray(v_ego, dtype=np.float64)
  q = np.interp(v, V_BP, Q_BP)
  gs = np.interp(v, V_BP, GS_BP)

  ti_la = np.sign(u_ti) * q * np.abs(u_ti) * np.maximum(np.abs(u_ti), PLANT_U_KNEE)

  if use_measured_eff and lkas_effective is not None:
    eff = np.clip(np.asarray(lkas_effective, dtype=np.float64), -PLANT_EFF_MAX, PLANT_EFF_MAX)
    stock_la = gs * eff
  else:
    u_st = u_ti if u_stock_left is None else np.asarray(u_stock_left, dtype=np.float64)
    eff = np.clip(PLANT_K_EFF * u_st, -PLANT_EFF_MAX, PLANT_EFF_MAX)
    if lkas_blocked is not None:
      eff = np.where(np.asarray(lkas_blocked, dtype=bool), 0.0, eff)
    stock_la = gs * eff
  return ti_la + stock_la


# ---------------------------------------------------------------------------
# Pure statistical & system-identification primitives (unit-tested directly)
# ---------------------------------------------------------------------------

def linear_fit_stats(raw: np.ndarray, ref: np.ndarray) -> dict[str, Any]:
  """Closed-form OLS fit `ref = slope * raw + intercept` with correlation and RMSE."""
  x = np.asarray(raw, dtype=np.float64)
  y = np.asarray(ref, dtype=np.float64)
  m = np.isfinite(x) & np.isfinite(y)
  x = x[m]
  y = y[m]
  n = int(x.size)
  if n < 10:
    return {"n": n, "r": None, "r2": None, "slope": None, "intercept": None, "zero_raw": None, "rmse": None}
  xm = float(np.mean(x))
  ym = float(np.mean(y))
  dx = x - xm
  dy = y - ym
  sxx = float(np.dot(dx, dx))
  syy = float(np.dot(dy, dy))
  if sxx <= 1e-18 or syy <= 1e-18:
    return {"n": n, "r": 0.0, "r2": 0.0, "slope": 0.0, "intercept": ym, "zero_raw": None, "rmse": float(np.sqrt(syy / n))}
  sxy = float(np.dot(dx, dy))
  r = float(np.clip(sxy / math.sqrt(sxx * syy), -1.0, 1.0))
  slope = sxy / sxx
  intercept = ym - slope * xm
  pred = slope * x + intercept
  rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
  zero_raw = float(-intercept / slope) if abs(slope) > 1e-12 else None
  return {
    "n": n,
    "r": round(r, 6),
    "r2": round(r * r, 6),
    "slope": slope,
    "intercept": intercept,
    "zero_raw": round(zero_raw, 4) if zero_raw is not None else None,
    "rmse": round(rmse, 6),
  }


def estimate_lag_ms(
  x: np.ndarray,
  y: np.ndarray,
  *,
  dt: float = 0.01,
  max_lag_samples: int = 35,
  use_diff: bool = False,
) -> dict[str, Any]:
  """Estimate lag (ms) of `y` behind `x` via cross-correlation with parabolic peak refinement.

  Positive `lag_ms` means `y` lags `x` (i.e. `x[k]` aligns with `y[k + lag]`).
  """
  xa = np.asarray(x, dtype=np.float64)
  ya = np.asarray(y, dtype=np.float64)
  if use_diff:
    xa = np.diff(xa)
    ya = np.diff(ya)
  n = min(xa.size, ya.size)
  if n < 2 * max_lag_samples + 20:
    return {"lag_ms": None, "r_at_best_lag": None, "r_at_zero_lag": None, "n": int(n)}
  xa = xa[:n]
  ya = ya[:n]
  m = max_lag_samples
  x0 = xa[m:n - m]
  lags = np.arange(-m, m + 1, dtype=int)
  corrs = np.zeros(lags.size, dtype=np.float64)
  for idx, lag in enumerate(lags):
    y_shift = ya[m + lag:n - m + lag]
    valid = np.isfinite(x0) & np.isfinite(y_shift)
    if np.count_nonzero(valid) < 20:
      continue
    xv = x0[valid]
    yv = y_shift[valid]
    xv = xv - np.mean(xv)
    yv = yv - np.mean(yv)
    denom = math.sqrt(float(np.dot(xv, xv) * np.dot(yv, yv)))
    if denom > 1e-18:
      corrs[idx] = float(np.dot(xv, yv) / denom)
  abs_c = np.abs(corrs)
  k = int(np.argmax(abs_c))
  best_lag = float(lags[k])
  # Sub-sample parabolic interpolation around peak if strictly interior
  if 0 < k < abs_c.size - 1:
    c_m, c_0, c_p = float(abs_c[k - 1]), float(abs_c[k]), float(abs_c[k + 1])
    denom = c_m - 2.0 * c_0 + c_p
    if abs(denom) > 1e-12:
      delta = 0.5 * (c_m - c_p) / denom
      if abs(delta) <= 1.0:
        best_lag += delta
  return {
    "lag_ms": round(best_lag * dt * 1000.0, 2),
    "r_at_best_lag": round(float(corrs[k]), 6),
    "r_at_zero_lag": round(float(corrs[m]), 6),
    "n": int(n - 2 * m),
  }


def disambiguate_0x075_signal(
  raw: np.ndarray,
  refs: dict[str, np.ndarray],
  regimes: dict[str, np.ndarray],
) -> dict[str, Any]:
  """Correlate a candidate CAN signal against multiple physical references across regimes."""
  out: dict[str, Any] = {"by_regime": {}, "overall_best_ref": None}
  for reg_name, mask in regimes.items():
    m = np.asarray(mask, dtype=bool)
    reg_stats: dict[str, Any] = {"n_mask": int(np.count_nonzero(m))}
    if reg_stats["n_mask"] < 20:
      out["by_regime"][reg_name] = reg_stats
      continue
    for ref_name, ref_arr in refs.items():
      reg_stats[ref_name] = linear_fit_stats(raw[m], ref_arr[m])
    out["by_regime"][reg_name] = reg_stats

  # Determine overall best reference on `all_moving` (both across all refs and physical IMU/SAS refs only)
  base_reg = out["by_regime"].get("all_moving") or next(iter(out["by_regime"].values()), {})
  best_ref = None
  best_r2 = -1.0
  phys_best_ref = None
  phys_best_r2 = -1.0
  for ref_name in refs:
    st = base_reg.get(ref_name)
    if isinstance(st, dict) and st.get("r2") is not None:
      r2_val = float(st["r2"])
      if r2_val > best_r2:
        best_r2 = r2_val
        best_ref = ref_name
      if not ref_name.startswith("can_") and r2_val > phys_best_r2:
        phys_best_r2 = r2_val
        phys_best_ref = ref_name
  out["overall_best_ref"] = phys_best_ref if phys_best_ref is not None else best_ref
  out["overall_best_r2"] = round(phys_best_r2, 6) if phys_best_r2 >= 0.0 else (round(best_r2, 6) if best_r2 >= 0.0 else None)
  out["all_refs_best_ref"] = best_ref
  out["all_refs_best_r2"] = round(best_r2, 6) if best_r2 >= 0.0 else None
  return out


def ols_regression(X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> dict[str, Any]:
  """Multiple OLS regression `y ~ intercept + X @ beta` with R^2, RMSE, and drop-one delta R^2."""
  Xa = np.asarray(X, dtype=np.float64)
  ya = np.asarray(y, dtype=np.float64)
  m = np.isfinite(ya) & np.all(np.isfinite(Xa), axis=1)
  Xa = Xa[m]
  ya = ya[m]
  n = int(ya.size)
  p = int(Xa.shape[1])
  if n <= p + 5:
    return {"n": n, "r2": None, "rmse": None, "intercept": None, "coefs": {}}
  design = np.column_stack([np.ones(n, dtype=np.float64), Xa])
  beta, *_ = np.linalg.lstsq(design, ya, rcond=None)
  pred = design @ beta
  resid = ya - pred
  ss_res = float(np.dot(resid, resid))
  y_c = ya - float(np.mean(ya))
  ss_tot = float(np.dot(y_c, y_c))
  r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else 0.0
  rmse = math.sqrt(ss_res / n)

  # Drop-one partial delta R^2 for each feature
  delta_r2: dict[str, float] = {}
  for j, name in enumerate(feature_names):
    cols = [0] + [k + 1 for k in range(p) if k != j]
    d_sub = design[:, cols]
    b_sub, *_ = np.linalg.lstsq(d_sub, ya, rcond=None)
    r_sub = ya - d_sub @ b_sub
    r2_sub = 1.0 - float(np.dot(r_sub, r_sub)) / ss_tot if ss_tot > 1e-18 else 0.0
    delta_r2[name] = round(max(0.0, r2 - r2_sub), 6)

  return {
    "n": n,
    "r2": round(r2, 6),
    "rmse": round(rmse, 4),
    "intercept": round(float(beta[0]), 6),
    "coefs": {name: round(float(beta[i + 1]), 6) for i, name in enumerate(feature_names)},
    "drop_one_delta_r2": delta_r2,
  }


def filter_fopdt(u: np.ndarray, delay_samples: int, tau_s: float, dt: float = 0.01) -> np.ndarray:
  """Apply exact causal discrete-time first-order lag + pure delay to 1D input `u`."""
  ua = np.asarray(u, dtype=np.float64)
  n = ua.size
  if n == 0:
    return np.empty(0, dtype=np.float64)
  d = max(0, int(delay_samples))
  if d == 0:
    u_del = ua
  elif d >= n:
    u_del = np.full(n, ua[0], dtype=np.float64)
  else:
    u_del = np.empty(n, dtype=np.float64)
    u_del[:d] = ua[0]
    u_del[d:] = ua[:-d]
  if tau_s <= 1e-6:
    return u_del.copy()
  alpha = 1.0 - math.exp(-dt / float(tau_s))
  # y[k] = (1 - alpha) * y[k-1] + alpha * u_del[k], initialized at u_del[0]
  b = np.array([alpha], dtype=np.float64)
  a = np.array([1.0, -(1.0 - alpha)], dtype=np.float64)
  zi = sp_signal.lfilter_zi(b, a) * u_del[0]
  y_f, _ = sp_signal.lfilter(b, a, u_del, zi=zi)
  return y_f


def fit_fopdt_dynamics(
  u_segments: list[np.ndarray],
  y_segments: list[np.ndarray],
  mask_segments: list[np.ndarray],
  *,
  dt: float = 0.01,
  max_delay_s: float = 0.50,
  tau_grid: np.ndarray | None = None,
) -> dict[str, Any]:
  """Identify best-fit FOPDT parameters `(theta, tau, gain, offset)` across continuous segments.

  Filters each continuous segment causally before applying `mask_segments`, eliminating
  boundary transients when evaluating speed-binned or clean-engaged subsets.
  """
  if not u_segments:
    return {"n": 0, "theta_s": None, "tau_s": None, "gain": None, "offset": None, "rmse": None, "r2": None}

  # Pre-stack valid targets once
  y_valid_list = []
  nonempty_idx = []
  for idx, (u, y, m) in enumerate(zip(u_segments, y_segments, mask_segments)):
    mm = np.asarray(m, dtype=bool) & np.isfinite(u) & np.isfinite(y)
    if np.count_nonzero(mm) > 0:
      nonempty_idx.append((idx, mm))
      y_valid_list.append(y[mm])
  if not y_valid_list:
    return {"n": 0, "theta_s": None, "tau_s": None, "gain": None, "offset": None, "rmse": None, "r2": None}

  y_all = np.concatenate(y_valid_list)
  n_total = int(y_all.size)
  if n_total < 50:
    return {"n": n_total, "theta_s": None, "tau_s": None, "gain": None, "offset": None, "rmse": None, "r2": None}

  y_mean = float(np.mean(y_all))
  y_c = y_all - y_mean
  ss_tot = float(np.dot(y_c, y_c))
  if ss_tot <= 1e-12:
    return {"n": n_total, "theta_s": None, "tau_s": None, "gain": None, "offset": None, "rmse": None, "r2": None}

  max_d = int(round(max_delay_s / dt))
  if tau_grid is None:
    coarse_taus = np.concatenate([
      np.arange(0.02, 0.20, 0.02),
      np.arange(0.20, 1.00, 0.05),
      np.arange(1.00, 1.85, 0.10),
    ])
  else:
    coarse_taus = np.asarray(tau_grid, dtype=np.float64)

  # Precompute causal filtered signals for each tau (delay shift is a free slice after filtering
  # because FOPDT is LTI: delay commutes with 1st-order low-pass!).
  def _eval_tau_and_delays(taus: np.ndarray, d_vals: np.ndarray) -> tuple[float, int, float, float, float]:
    best_sse = float("inf")
    best_d = 0
    best_tau = float(taus[0])
    best_gain = 1.0
    best_off = 0.0
    for tau in taus:
      filtered_segs = [filter_fopdt(u_segments[idx], 0, float(tau), dt=dt) for idx, _ in nonempty_idx]
      for d in d_vals:
        di = int(d)
        x_parts = []
        for (idx, mm), xf in zip(nonempty_idx, filtered_segs):
          if di == 0:
            xd = xf
          elif di >= xf.size:
            xd = np.full(xf.size, xf[0], dtype=np.float64)
          else:
            xd = np.empty_like(xf)
            xd[:di] = xf[0]
            xd[di:] = xf[:-di]
          x_parts.append(xd[mm])
        x_all = np.concatenate(x_parts)
        xm = float(np.mean(x_all))
        xc = x_all - xm
        sxx = float(np.dot(xc, xc))
        if sxx <= 1e-12:
          continue
        sxy = float(np.dot(xc, y_c))
        gain = sxy / sxx
        if gain <= 0.0:
          continue
        off = y_mean - gain * xm
        sse = ss_tot - gain * sxy
        if sse < best_sse:
          best_sse = sse
          best_d = di
          best_tau = float(tau)
          best_gain = float(gain)
          best_off = float(off)
    return best_sse, best_d, best_tau, best_gain, best_off

  coarse_delays = np.arange(0, max_d + 1, 2, dtype=int)
  _, c_d, c_tau, _, _ = _eval_tau_and_delays(coarse_taus, coarse_delays)

  # Fine local refinement around coarse optimum (1-sample delay = 10 ms, 0.01 s tau)
  fine_d = np.arange(max(0, c_d - 4), min(max_d, c_d + 4) + 1, 1, dtype=int)
  fine_tau = np.arange(max(0.01, c_tau - 0.12), min(2.00, c_tau + 0.12) + 1e-9, 0.01)
  best_sse, best_d, best_tau, best_gain, best_off = _eval_tau_and_delays(fine_tau, fine_d)

  # Also evaluate zero-offset gain at best (theta, tau)
  x_best_parts = []
  for idx, mm in nonempty_idx:
    xf = filter_fopdt(u_segments[idx], best_d, best_tau, dt=dt)
    x_best_parts.append(xf[mm])
  x_best = np.concatenate(x_best_parts)
  sxx_0 = float(np.dot(x_best, x_best))
  gain_zero_off = float(np.dot(x_best, y_all) / sxx_0) if sxx_0 > 1e-12 else 0.0
  rmse_zero_off = float(np.sqrt(np.mean((y_all - gain_zero_off * x_best) ** 2)))

  # Compare against pure static (theta=0, tau=0) baseline
  x_stat = np.concatenate([u_segments[idx][mm] for idx, mm in nonempty_idx])
  stat_fit = linear_fit_stats(x_stat, y_all)

  rmse = math.sqrt(max(0.0, best_sse) / n_total)
  r2 = 1.0 - max(0.0, best_sse) / ss_tot
  return {
    "n": n_total,
    "n_segments": len(nonempty_idx),
    "theta_s": round(best_d * dt, 3),
    "tau_s": round(best_tau, 3),
    "total_lag_s": round(best_d * dt + best_tau, 3),
    "gain": round(best_gain, 4),
    "offset_ms2": round(best_off, 4),
    "rmse_ms2": round(rmse, 4),
    "r2": round(r2, 5),
    "gain_zero_offset": round(gain_zero_off, 4),
    "rmse_zero_offset_ms2": round(rmse_zero_off, 4),
    "static_baseline_r2": stat_fit["r2"],
    "static_baseline_rmse_ms2": stat_fit["rmse"],
  }


def fit_coulomb_deadzone(
  u: np.ndarray,
  y: np.ndarray,
  *,
  v: np.ndarray | None = None,
  lkas_blocked: np.ndarray | None = None,
  fc_max: float = 200.0,
) -> dict[str, Any]:
  """Compare pure linear `g * u` vs physical Coulomb deadzone `g * sign(u) * max(0, |u| - F_c)`.

  When `v` is supplied, also compares `alpha * plant_forward(u, v)` vs
  `alpha * plant_forward(sign(u) * max(0, |u| - F_c), v)` and computes torque-binned ratios
  before and after subtracting `F_c`.
  """
  ua = np.asarray(u, dtype=np.float64)
  ya = np.asarray(y, dtype=np.float64)
  m = np.isfinite(ua) & np.isfinite(ya)
  if v is not None:
    va = np.asarray(v, dtype=np.float64)
    m &= np.isfinite(va)
  else:
    va = None
  if lkas_blocked is not None:
    lb = np.asarray(lkas_blocked, dtype=bool)[m]
  else:
    lb = None
  ua = ua[m]
  ya = ya[m]
  if va is not None:
    va = va[m]
  n = int(ua.size)
  if n < 30:
    return {"n": n, "linear": None, "coulomb_linear": None, "plant_scaled": None, "plant_coulomb": None}

  y_mean = float(np.mean(ya))
  ss_tot = float(np.dot(ya - y_mean, ya - y_mean))
  sgn = np.sign(ua)
  u_abs = np.abs(ua)

  def _fit_origin(x: np.ndarray) -> tuple[float, float, float]:
    sxx = float(np.dot(x, x))
    if sxx <= 1e-18:
      return 0.0, float("inf"), 0.0
    g = float(np.dot(x, ya) / sxx)
    if g <= 0.0:
      return 0.0, float("inf"), 0.0
    resid = ya - g * x
    sse = float(np.dot(resid, resid))
    r2 = 1.0 - sse / ss_tot if ss_tot > 1e-18 else 0.0
    return g, sse, r2

  # 1. Pure linear (through origin)
  g_lin, sse_lin, r2_lin = _fit_origin(ua)
  rmse_lin = math.sqrt(sse_lin / n) if math.isfinite(sse_lin) else None

  # 2. Coulomb deadzone linear: y = g * sign(u) * max(0, |u| - F_c)
  coarse_fc = np.arange(0.0, fc_max + 0.5, 2.0)
  best_fc = 0.0
  best_g = g_lin
  best_sse = sse_lin
  best_r2 = r2_lin
  for fc in coarse_fc:
    x_eff = sgn * np.maximum(0.0, u_abs - fc)
    g, sse, r2 = _fit_origin(x_eff)
    if sse < best_sse:
      best_sse, best_fc, best_g, best_r2 = sse, float(fc), g, r2
  # Fine 0.25-count refinement
  fine_fc = np.arange(max(0.0, best_fc - 4.0), min(fc_max, best_fc + 4.0) + 1e-9, 0.25)
  for fc in fine_fc:
    x_eff = sgn * np.maximum(0.0, u_abs - fc)
    g, sse, r2 = _fit_origin(x_eff)
    if sse < best_sse:
      best_sse, best_fc, best_g, best_r2 = sse, float(fc), g, r2

  rmse_coul = math.sqrt(best_sse / n) if math.isfinite(best_sse) else None
  rmse_improve_pct = (100.0 * (rmse_lin - rmse_coul) / rmse_lin) if (rmse_lin and rmse_coul is not None and rmse_lin > 0) else 0.0

  res: dict[str, Any] = {
    "n": n,
    "linear": {
      "gain_ms2_per_cnt": round(g_lin, 7),
      "rmse_ms2": round(rmse_lin, 4) if rmse_lin is not None else None,
      "r2": round(r2_lin, 5),
    },
    "coulomb_linear": {
      "fc_counts": round(best_fc, 2),
      "gain_ms2_per_cnt": round(best_g, 7),
      "rmse_ms2": round(rmse_coul, 4) if rmse_coul is not None else None,
      "r2": round(best_r2, 5),
      "rmse_improvement_pct": round(rmse_improve_pct, 2),
    },
  }

  # 3 & 4. Plant forward (with & without Coulomb deadzone) + torque-binned ratio curve
  if va is not None:
    p0 = plant_forward_vec(ua, va, lkas_blocked=lb)
    a_p0, sse_p0, r2_p0 = _fit_origin(p0)
    rmse_p0 = math.sqrt(sse_p0 / n) if math.isfinite(sse_p0) else None
    rmse_p0_raw = float(np.sqrt(np.mean((ya - p0) ** 2)))

    best_p_fc = 0.0
    best_p_alpha = a_p0
    best_p_sse = sse_p0
    best_p_r2 = r2_p0
    for fc in coarse_fc:
      u_shift = sgn * np.maximum(0.0, u_abs - fc)
      pf = plant_forward_vec(u_shift, va, lkas_blocked=lb)
      a_p, sse_p, r2_p = _fit_origin(pf)
      if sse_p < best_p_sse:
        best_p_sse, best_p_fc, best_p_alpha, best_p_r2 = sse_p, float(fc), a_p, r2_p
    fine_p_fc = np.arange(max(0.0, best_p_fc - 4.0), min(fc_max, best_p_fc + 4.0) + 1e-9, 0.25)
    for fc in fine_p_fc:
      u_shift = sgn * np.maximum(0.0, u_abs - fc)
      pf = plant_forward_vec(u_shift, va, lkas_blocked=lb)
      a_p, sse_p, r2_p = _fit_origin(pf)
      if sse_p < best_p_sse:
        best_p_sse, best_p_fc, best_p_alpha, best_p_r2 = sse_p, float(fc), a_p, r2_p

    rmse_pc = math.sqrt(best_p_sse / n) if math.isfinite(best_p_sse) else None
    p_improve_pct = (100.0 * (rmse_p0 - rmse_pc) / rmse_p0) if (rmse_p0 and rmse_pc is not None and rmse_p0 > 0) else 0.0

    # Also test plant_coulomb with alpha FIXED at 1.0 (pure Coulomb deadzone without rescaling plant)
    best_p1_fc = 0.0
    best_p1_sse = float(np.dot(ya - p0, ya - p0))
    for fc in np.arange(0.0, fc_max + 0.5, 1.0):
      u_shift = sgn * np.maximum(0.0, u_abs - fc)
      pf = plant_forward_vec(u_shift, va, lkas_blocked=lb)
      sse_1 = float(np.dot(ya - pf, ya - pf))
      if sse_1 < best_p1_sse:
        best_p1_sse, best_p1_fc = sse_1, float(fc)
    rmse_p1 = math.sqrt(best_p1_sse / n)
    r2_p1 = 1.0 - best_p1_sse / ss_tot if ss_tot > 1e-18 else 0.0

    # Torque-binned realized/predicted ratio (exposes the 0.43 -> 0.85 shape error!)
    p_corr = best_p_alpha * plant_forward_vec(sgn * np.maximum(0.0, u_abs - best_p_fc), va, lkas_blocked=lb)
    bins_out: dict[str, Any] = {}
    for bname, lo, hi in TORQUE_BINS_COUNTS:
      bm = (u_abs >= lo) & (u_abs < hi)
      bn = int(np.count_nonzero(bm))
      if bn < 20:
        continue
      y_signed = ya[bm] * sgn[bm]
      p0_signed = p0[bm] * sgn[bm]
      pc_signed = p_corr[bm] * sgn[bm]
      mean_p0 = float(np.mean(p0_signed))
      mean_pc = float(np.mean(pc_signed))
      mean_y = float(np.mean(y_signed))
      bins_out[bname] = {
        "n": bn,
        "mean_u": round(float(np.mean(u_abs[bm])), 1),
        "mean_y_ms2": round(mean_y, 4),
        "mean_plant_ms2": round(mean_p0, 4),
        "ratio_raw_y_over_plant": round(mean_y / mean_p0, 4) if mean_p0 > 1e-4 else None,
        "ratio_after_coulomb": round(mean_y / mean_pc, 4) if mean_pc > 1e-4 else None,
      }

    res["plant_scaled"] = {
      "alpha": round(a_p0, 4),
      "rmse_ms2": round(rmse_p0, 4) if rmse_p0 is not None else None,
      "r2": round(r2_p0, 5),
      "unscaled_rmse_ms2": round(rmse_p0_raw, 4),
    }
    res["plant_coulomb"] = {
      "fc_counts": round(best_p_fc, 2),
      "alpha": round(best_p_alpha, 4),
      "rmse_ms2": round(rmse_pc, 4) if rmse_pc is not None else None,
      "r2": round(best_p_r2, 5),
      "rmse_improvement_pct": round(p_improve_pct, 2),
      "alpha_fixed_1_fc_counts": round(best_p1_fc, 2),
      "alpha_fixed_1_rmse_ms2": round(rmse_p1, 4),
      "alpha_fixed_1_r2": round(r2_p1, 5),
    }
    res["torque_bins"] = bins_out

  return res


# ---------------------------------------------------------------------------
# Rlog segment extractor (runs inside Docker with openpilot.cereal + zstd)
# ---------------------------------------------------------------------------

def _cadence_stats(ts: np.ndarray) -> dict[str, Any]:
  if ts.size < 5:
    return {"n": int(ts.size), "hz": None, "dt_median_ms": None, "dt_p95_ms": None}
  dt = np.diff(np.sort(ts))
  dt = dt[(dt > 1e-4) & (dt < 0.5)]
  if dt.size < 3:
    return {"n": int(ts.size), "hz": None, "dt_median_ms": None, "dt_p95_ms": None}
  mean_dt = float(np.mean(dt))
  return {
    "n": int(ts.size),
    "hz": round(1.0 / mean_dt, 2) if mean_dt > 0 else None,
    "dt_median_ms": round(float(np.median(dt)) * 1000.0, 2),
    "dt_p95_ms": round(float(np.percentile(dt, 95)) * 1000.0, 2),
  }


def extract_segment_signals(args: tuple[str, int]) -> dict[str, Any] | None:
  """Extract unified 100 Hz signals + raw CAN timing stats from a single rlog.zst segment."""
  path_str, seg_idx = args
  import zstandard as zstd
  from openpilot.cereal import log

  path = Path(path_str)
  dctx = zstd.ZstdDecompressor()
  with path.open("rb") as fh:
    raw = dctx.stream_reader(fh).read()

  # Raw streams (never touch GPS / dongleId / VIN)
  cs_t, cs_v, cs_sa, cs_sr, cs_sp, cs_esp, cs_brk, cs_blnk, cs_eps, cs_tq = [], [], [], [], [], [], [], [], [], []
  cc_t, cc_lat, cc_wz, cc_tq = [], [], [], []
  ctrl_t, ctrl_curv, ctrl_dcurv, ctrl_sat, ctrl_la = [], [], [], [], []
  vp_t, vp_roll, vp_sr, vp_ao, vp_stiff = [], [], [], [], []
  ltp_t, ltp_off = [], []
  dm_t, dm_wz, dm_ay, dm_roll = [], [], [], []
  gy_t, gy_v0 = [], []
  ac_t, ac_v1 = [], []

  c075_t, c075_b23_u16, c075_b23_12, c075_b23_top4, c075_b23_le = [], [], [], [], []
  c075_b45_u16, c075_b45_s16, c075_b45_le, c075_b45_sle = [], [], [], []
  c078_t, c078_ay = [], []
  c240_t, c240_motor, c240_sens, c240_s1 = [], [], [], []
  c241_t, c241_eff, c241_req, c241_rate, c241_blk = [], [], [], [], []
  c24a_t, c24a_tq, c24a_st, c24a_rd = [], [], [], []
  s243_t, s243_req = [], []
  s249_t, s249_req = [], []
  wiper_ticks = 0
  wiper_total = 0

  for ev in log.Event.read_multiple_bytes(raw):
    w = ev.which()
    tm = ev.logMonoTime * 1e-9
    if w == "carState":
      cs = ev.carState
      cs_t.append(tm)
      cs_v.append(float(cs.vEgo))
      cs_sa.append(float(cs.steeringAngleDeg))
      cs_sr.append(float(cs.steeringRateDeg))
      cs_sp.append(1.0 if cs.steeringPressed else 0.0)
      cs_esp.append(1.0 if cs.espActive else 0.0)
      cs_brk.append(1.0 if cs.brakePressed else 0.0)
      cs_blnk.append(1.0 if (cs.leftBlinker or cs.rightBlinker) else 0.0)
      cs_eps.append(float(cs.steeringTorqueEps))
      cs_tq.append(float(cs.steeringTorque))
    elif w == "carControl":
      cc = ev.carControl
      cc_t.append(tm)
      cc_lat.append(1.0 if cc.latActive else 0.0)
      av = cc.angularVelocity
      cc_wz.append(float(av[2]) if len(av) >= 3 else float("nan"))
      cc_tq.append(float(cc.actuators.torque))
    elif w == "controlsState":
      st = ev.controlsState
      ctrl_t.append(tm)
      ctrl_curv.append(float(st.curvature))
      ctrl_dcurv.append(float(st.desiredCurvature))
      if st.lateralControlState.which() == "torqueState":
        ts = st.lateralControlState.torqueState
        ctrl_sat.append(1.0 if ts.saturated else 0.0)
        ctrl_la.append(float(ts.actualLateralAccel))
      else:
        ctrl_sat.append(0.0)
        ctrl_la.append(float("nan"))
    elif w == "vehicleParameters":
      vp = ev.vehicleParameters
      vp_t.append(tm)
      vp_roll.append(float(vp.roll))
      vp_sr.append(float(vp.steerRatio))
      vp_ao.append(float(vp.angleOffsetDeg))
      vp_stiff.append(float(vp.stiffnessFactor))
    elif w == "lateralTorqueParameters":
      ltp_t.append(tm)
      ltp_off.append(float(ev.lateralTorqueParameters.latAccelOffsetFiltered))
    elif w == "deviceMotion":
      dm = ev.deviceMotion
      dm_t.append(tm)
      dm_wz.append(float(dm.angularVelocityDevice.z))
      dm_ay.append(float(dm.accelerationDevice.y))
      dm_roll.append(float(dm.orientationNED.x))
    elif w == "gyroscope":
      gv = ev.gyroscope.gyroUncalibrated.v
      if len(gv) >= 1:
        gy_t.append(tm)
        gy_v0.append(float(gv[0]))
    elif w == "accelerometer":
      av = ev.accelerometer.acceleration.v
      if len(av) >= 2:
        ac_t.append(tm)
        ac_v1.append(float(av[1]))
    elif w == "can":
      for f in ev.can:
        src = f.src
        addr = f.address
        dat = f.dat
        if src == 0:
          if addr == 0x75 and len(dat) >= 6:
            dec = decode_0x075(dat)
            c075_t.append(tm)
            c075_b23_u16.append(dec["b23_u16_be"])
            c075_b23_12.append(dec["b23_12_off2000"])
            c075_b23_top4.append(dec["b23_top4"])
            c075_b23_le.append(dec["b23_u16_le"])
            c075_b45_u16.append(dec["b45_u16_be"])
            c075_b45_s16.append(dec["b45_s16_be"])
            c075_b45_le.append(dec["b45_u16_le"])
            c075_b45_sle.append(dec["b45_s16_le"])
          elif addr == 0x78 and len(dat) >= 4:
            c078_t.append(tm)
            c078_ay.append(decode_0x078_ay(dat))
          elif addr == 0x240 and len(dat) >= 7:
            mot, sens, s1 = decode_0x240(dat)
            c240_t.append(tm)
            c240_motor.append(mot)
            c240_sens.append(sens)
            c240_s1.append(s1)
          elif addr == 0x241 and len(dat) >= 7:
            eff, req, rate, blk = decode_0x241(dat)
            c241_t.append(tm)
            c241_eff.append(eff)
            c241_req.append(req)
            c241_rate.append(rate)
            c241_blk.append(1.0 if blk else 0.0)
          elif addr == 0x9A and len(dat) >= 5:
            wiper_total += 1
            if decode_0x09a_wiper(dat):
              wiper_ticks += 1
        elif src == 1 and addr == 0x24A and len(dat) >= 7:
          ti_tq, ti_st, ti_rd = decode_0x24a(dat)
          c24a_t.append(tm)
          c24a_tq.append(ti_tq)
          c24a_st.append(float(ti_st))
          c24a_rd.append(1.0 if ti_rd else 0.0)
    elif w == "sendcan":
      for f in ev.sendcan:
        if f.src == 0 and f.address == 0x243 and len(f.dat) >= 2:
          s243_t.append(tm)
          s243_req.append(decode_lkas_req_12(f.dat))
        elif f.src == 1 and f.address == 0x249 and len(f.dat) >= 2:
          s249_t.append(tm)
          s249_req.append(decode_lkas_req_12(f.dat))

  if len(cs_t) < 100 or len(c075_t) < 100 or len(c240_t) < 100:
    return None

  def _interp(tg: np.ndarray, ts: list[float], vals: list[float], fill: float = float("nan")) -> np.ndarray:
    if len(ts) < 2:
      return np.full(tg.size, fill, dtype=np.float64)
    ta = np.asarray(ts, dtype=np.float64)
    va = np.asarray(vals, dtype=np.float64)
    if not np.all(np.diff(ta) >= 0):
      order = np.argsort(ta)
      ta = ta[order]
      va = va[order]
    return np.interp(tg, ta, va)

  def _zoh(tg: np.ndarray, ts: list[float], vals: list[float], fill: float = 0.0) -> np.ndarray:
    if len(ts) < 1:
      return np.full(tg.size, fill, dtype=np.float64)
    ta = np.asarray(ts, dtype=np.float64)
    va = np.asarray(vals, dtype=np.float64)
    idx = np.searchsorted(ta, tg, side="right") - 1
    idx = np.clip(idx, 0, va.size - 1)
    return va[idx]

  # Build uniform 100 Hz grid across segment overlap
  starts = [cs_t[0], c075_t[0], c240_t[0], c241_t[0]]
  ends = [cs_t[-1], c075_t[-1], c240_t[-1], c241_t[-1]]
  if dm_t:
    starts.append(dm_t[0])
    ends.append(dm_t[-1])
  if gy_t:
    starts.append(gy_t[0])
    ends.append(gy_t[-1])
  t0 = max(starts)
  t1 = min(ends)
  if t1 - t0 < 2.0:
    return None
  tg = np.arange(t0, t1, 0.01, dtype=np.float64)

  out: dict[str, Any] = {
    "seg_idx": int(seg_idx),
    "n": int(tg.size),
    "duration_s": float(tg[-1] - tg[0]),
    "wiper_active_frac": float(wiper_ticks / wiper_total) if wiper_total > 0 else 0.0,
    "b23_top4_unique": sorted({int(x) for x in c075_b23_top4}),
    "cadence": {
      "0x075": _cadence_stats(np.asarray(c075_t, dtype=np.float64)),
      "0x240": _cadence_stats(np.asarray(c240_t, dtype=np.float64)),
      "0x241": _cadence_stats(np.asarray(c241_t, dtype=np.float64)),
      "0x24a": _cadence_stats(np.asarray(c24a_t, dtype=np.float64)),
      "0x243_send": _cadence_stats(np.asarray(s243_t, dtype=np.float64)),
      "0x249_send": _cadence_stats(np.asarray(s249_t, dtype=np.float64)),
      "gyroscope": _cadence_stats(np.asarray(gy_t, dtype=np.float64)),
      "accelerometer": _cadence_stats(np.asarray(ac_t, dtype=np.float64)),
      "deviceMotion": _cadence_stats(np.asarray(dm_t, dtype=np.float64)),
    },
    # Core 100 Hz arrays (float32 where precision permits to keep IPC lightweight)
    "v": _interp(tg, cs_t, cs_v),
    "sa": _interp(tg, cs_t, cs_sa),
    "sr": _interp(tg, cs_t, cs_sr),
    "sp": _zoh(tg, cs_t, cs_sp) > 0.5,
    "esp": _zoh(tg, cs_t, cs_esp) > 0.5,
    "brk": _zoh(tg, cs_t, cs_brk) > 0.5,
    "blnk": _zoh(tg, cs_t, cs_blnk) > 0.5,
    "cs_eps": _interp(tg, cs_t, cs_eps),
    "cs_tq": _interp(tg, cs_t, cs_tq),
    "lat_active": _zoh(tg, cc_t, cc_lat) > 0.5,
    "cc_wz": _interp(tg, cc_t, cc_wz),
    "cc_tq": _interp(tg, cc_t, cc_tq),
    "curv": _interp(tg, ctrl_t, ctrl_curv),
    "dcurv": _interp(tg, ctrl_t, ctrl_dcurv),
    "sat": _zoh(tg, ctrl_t, ctrl_sat) > 0.5,
    "ctrl_la": _interp(tg, ctrl_t, ctrl_la),
    "roll": _interp(tg, vp_t, vp_roll, fill=0.0),
    "steer_ratio": _interp(tg, vp_t, vp_sr, fill=19.4),
    "stiffness": _interp(tg, vp_t, vp_stiff, fill=1.0),
    "la_offset": _interp(tg, ltp_t, ltp_off, fill=0.0),
    "dm_wz": _interp(tg, dm_t, dm_wz),
    "dm_ay": _interp(tg, dm_t, dm_ay),
    "gyro_yaw_left": _interp(tg, gy_t, gy_v0),
    "acc_lat_left": _interp(tg, ac_t, ac_v1),
    # 0x075 candidates
    "b23_u16_be": _interp(tg, c075_t, c075_b23_u16),
    "b23_12_off2000": _interp(tg, c075_t, c075_b23_12),
    "b23_u16_le": _interp(tg, c075_t, c075_b23_le),
    "b45_u16_be": _interp(tg, c075_t, c075_b45_u16),
    "b45_s16_be": _interp(tg, c075_t, c075_b45_s16),
    "b45_u16_le": _interp(tg, c075_t, c075_b45_le),
    "b45_s16_le": _interp(tg, c075_t, c075_b45_sle),
    "c078_ay": _interp(tg, c078_t, c078_ay),
    # 0x240 / 0x241 / 0x24A / sendcan
    "motor": _interp(tg, c240_t, c240_motor),
    "eps_sens": _interp(tg, c240_t, c240_sens),
    "eps_s1": _interp(tg, c240_t, c240_s1),
    "lkas_eff": _interp(tg, c241_t, c241_eff),
    "lkas_req_echo": _interp(tg, c241_t, c241_req),
    "lkas_blk": _zoh(tg, c241_t, c241_blk) > 0.5,
    "ti_sens": _interp(tg, c24a_t, c24a_tq),
    "ti_state": _zoh(tg, c24a_t, c24a_st),
    "u_stock": _zoh(tg, s243_t, s243_req),
    "u_ti": _zoh(tg, s249_t, s249_req),
  }
  return out


def load_drive_segments(drive_dir: Path, max_workers: int = 12, max_segments: int | None = None) -> list[dict[str, Any]]:
  """Load and extract all rlog.zst segments in a drive directory in parallel."""
  rlogs = sorted(drive_dir.rglob("rlog.zst"), key=_segment_index_from_path)
  if max_segments is not None and max_segments > 0:
    rlogs = rlogs[:max_segments]
  tasks = [(str(p), _segment_index_from_path(p)) for p in rlogs]
  if not tasks:
    return []
  workers = max(1, min(max_workers, len(tasks), os.cpu_count() or 4))
  if workers == 1:
    results = [extract_segment_signals(t) for t in tasks]
  else:
    with ProcessPoolExecutor(max_workers=workers) as ex:
      results = list(ex.map(extract_segment_signals, tasks))
  segs = [r for r in results if r is not None]
  segs.sort(key=lambda d: d["seg_idx"])
  return segs


# ---------------------------------------------------------------------------
# High-level empirical analysis orchestrators (Questions 1 - 4)
# ---------------------------------------------------------------------------

def _concat_field(segs: list[dict[str, Any]], key: str) -> np.ndarray:
  return np.concatenate([s[key] for s in segs])


def _aggregate_cadence(segs: list[dict[str, Any]], key: str) -> dict[str, Any]:
  hzs = [s["cadence"][key]["hz"] for s in segs if s["cadence"][key]["hz"] is not None]
  meds = [s["cadence"][key]["dt_median_ms"] for s in segs if s["cadence"][key]["dt_median_ms"] is not None]
  p95s = [s["cadence"][key]["dt_p95_ms"] for s in segs if s["cadence"][key]["dt_p95_ms"] is not None]
  total_n = sum(s["cadence"][key]["n"] for s in segs)
  if not hzs:
    return {"total_frames": total_n, "hz_median": None, "dt_median_ms": None, "dt_p95_ms": None}
  return {
    "total_frames": int(total_n),
    "hz_median": round(float(np.median(hzs)), 2),
    "dt_median_ms": round(float(np.median(meds)), 2),
    "dt_p95_ms": round(float(np.median(p95s)), 2),
  }


def analyze_q1_0x075(drives: dict[str, list[dict[str, Any]]], wet_labels: set[str]) -> dict[str, Any]:
  """Question 1: CAN 0x075 bytes 2-3 & bytes 4-5 signal identity, scale, offset, cadence, latency."""
  all_segs = [s for segs in drives.values() for s in segs]
  if not all_segs:
    return {}

  v = _concat_field(all_segs, "v")
  sa = _concat_field(all_segs, "sa")
  sr = _concat_field(all_segs, "sr")
  curv = _concat_field(all_segs, "curv")
  roll = _concat_field(all_segs, "roll")
  esp = _concat_field(all_segs, "esp")
  dm_wz = _concat_field(all_segs, "dm_wz")
  dm_ay = _concat_field(all_segs, "dm_ay")
  gyro_yaw_left = _concat_field(all_segs, "gyro_yaw_left")
  acc_lat_left = _concat_field(all_segs, "acc_lat_left")
  c078_ay = _concat_field(all_segs, "c078_ay")

  b23_u16_be = _concat_field(all_segs, "b23_u16_be")
  b23_12_off2000 = _concat_field(all_segs, "b23_12_off2000")
  b23_u16_le = _concat_field(all_segs, "b23_u16_le")
  b45_u16_be = _concat_field(all_segs, "b45_u16_be")
  b45_s16_be = _concat_field(all_segs, "b45_s16_be")
  b45_u16_le = _concat_field(all_segs, "b45_u16_le")
  b45_s16_le = _concat_field(all_segs, "b45_s16_le")

  is_wet_drive = np.concatenate([
    np.full(s["n"], label in wet_labels, dtype=bool)
    for label, segs in drives.items() for s in segs
  ])

  yaw_imu_left = -dm_wz  # LEFT-positive calibrated yaw rate (rad/s)
  centripetal_la_left = v * yaw_imu_left
  specific_la_left = centripetal_la_left + GRAVITY * np.sin(roll)
  yaw_mismatch_ms2 = np.abs((-curv * v * v) - centripetal_la_left)

  refs = {
    "yaw_imu_dm_left_rads": yaw_imu_left,
    "gyro_yaw_left_rads": gyro_yaw_left,
    "acc_lat_imu_left_ms2": acc_lat_left,
    "dm_accel_y_ms2": dm_ay,
    "sas_angle_deg_left": sa,
    "sas_rate_degs_left": sr,
    "centripetal_v_yaw_left_ms2": centripetal_la_left,
    "specific_la_left_ms2": specific_la_left,
    "can_0x078_ay_ms2": c078_ay,
  }

  regimes = {
    "all_moving": v >= 2.0,
    "standstill_crawl": (v < 1.5) & (np.abs(sa) >= 5.0),
    "low_speed_3_13ms": (v >= 3.0) & (v < 13.0),
    "high_speed_ge22ms": v >= 22.0,
    "straight": (v >= 13.0) & (np.abs(yaw_imu_left) < 0.015),
    "curve": (v >= 13.0) & (np.abs(yaw_imu_left) >= 0.03),
    "wet_slip": is_wet_drive & (v >= 8.0) & (esp | (yaw_mismatch_ms2 >= 0.35)),
    "wet_esp_only": is_wet_drive & esp,
  }

  # Evaluate top-4 bits of byte 2 across all frames
  top4_all = sorted({x for s in all_segs for x in s["b23_top4_unique"]})

  # Per-segment latency estimates (median & IQR across segments with dynamic excitation)
  b45_vs_gyro_lags, b45_vs_gyro_diff_lags, b45_vs_dm_lags = [], [], []
  b23_vs_acc_lags, b23_vs_acc_diff_lags, b23_vs_vyaw_lags = [], [], []
  for s in all_segs:
    if float(np.std(s["dm_wz"])) < 0.02:
      continue
    l1 = estimate_lag_ms(s["gyro_yaw_left"], s["b45_u16_be"], use_diff=False)
    l1d = estimate_lag_ms(s["gyro_yaw_left"], s["b45_u16_be"], use_diff=True)
    l2 = estimate_lag_ms(-s["dm_wz"], s["b45_u16_be"], use_diff=False)
    if l1["lag_ms"] is not None and abs(l1["r_at_best_lag"]) > 0.98:
      b45_vs_gyro_lags.append(l1["lag_ms"])
    if l1d["lag_ms"] is not None and abs(l1d["r_at_best_lag"]) > 0.50:
      b45_vs_gyro_diff_lags.append(l1d["lag_ms"])
    if l2["lag_ms"] is not None and abs(l2["r_at_best_lag"]) > 0.98:
      b45_vs_dm_lags.append(l2["lag_ms"])

    l3 = estimate_lag_ms(s["acc_lat_left"], s["b23_12_off2000"], use_diff=False)
    l3d = estimate_lag_ms(s["acc_lat_left"], s["b23_12_off2000"], use_diff=True)
    l4 = estimate_lag_ms(s["v"] * (-s["dm_wz"]), s["b23_12_off2000"], use_diff=False)
    if l3["lag_ms"] is not None and abs(l3["r_at_best_lag"]) > 0.85:
      b23_vs_acc_lags.append(l3["lag_ms"])
    if l3d["lag_ms"] is not None and abs(l3d["r_at_best_lag"]) > 0.30:
      b23_vs_acc_diff_lags.append(l3d["lag_ms"])
    if l4["lag_ms"] is not None and abs(l4["r_at_best_lag"]) > 0.85:
      b23_vs_vyaw_lags.append(l4["lag_ms"])

  def _lag_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
      return {"n_segs": 0, "median_ms": None, "p25_ms": None, "p75_ms": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
      "n_segs": int(a.size),
      "median_ms": round(float(np.median(a)), 2),
      "p25_ms": round(float(np.percentile(a, 25)), 2),
      "p75_ms": round(float(np.percentile(a, 75)), 2),
    }

  # Fit exact calibration equations on `all_moving`
  cal_b45_yaw = linear_fit_stats(b45_u16_be[regimes["all_moving"]], yaw_imu_left[regimes["all_moving"]])
  cal_b23_spec = linear_fit_stats(b23_12_off2000[regimes["all_moving"]], specific_la_left[regimes["all_moving"]])
  cal_b23_acc = linear_fit_stats(b23_12_off2000[regimes["all_moving"]], acc_lat_left[regimes["all_moving"]])
  cal_b23_cent = linear_fit_stats(b23_12_off2000[regimes["all_moving"]], centripetal_la_left[regimes["all_moving"]])

  return {
    "cadence_0x075": _aggregate_cadence(all_segs, "0x075"),
    "cadence_gyroscope": _aggregate_cadence(all_segs, "gyroscope"),
    "cadence_accelerometer": _aggregate_cadence(all_segs, "accelerometer"),
    "cadence_deviceMotion": _aggregate_cadence(all_segs, "deviceMotion"),
    "b23_top4_unique_values": top4_all,
    "bytes_4_5": {
      "u16_be": disambiguate_0x075_signal(b45_u16_be, refs, regimes),
      "s16_be_all_moving": {k: linear_fit_stats(b45_s16_be[regimes["all_moving"]], rv[regimes["all_moving"]]) for k, rv in refs.items()},
      "u16_le_all_moving": {k: linear_fit_stats(b45_u16_le[regimes["all_moving"]], rv[regimes["all_moving"]]) for k, rv in refs.items()},
      "s16_le_all_moving": {k: linear_fit_stats(b45_s16_le[regimes["all_moving"]], rv[regimes["all_moving"]]) for k, rv in refs.items()},
      "calibration_vs_yaw_left_rads": cal_b45_yaw,
      "planner_reference_comparison": {
        "planner_scale_left_rads_per_cnt": -PLANNER_YAW_SCALE,
        "planner_zero_raw": round(-PLANNER_YAW_OFF / PLANNER_YAW_SCALE, 3),
        "empirical_scale_left_rads_per_cnt": cal_b45_yaw["slope"],
        "empirical_zero_raw": cal_b45_yaw["zero_raw"],
        "scale_rel_diff_pct": round(100.0 * (cal_b45_yaw["slope"] - (-PLANNER_YAW_SCALE)) / (-PLANNER_YAW_SCALE), 3) if cal_b45_yaw["slope"] else None,
      },
      "latency_ms": {
        "behind_gyroscope_level": _lag_summary(b45_vs_gyro_lags),
        "behind_gyroscope_diff": _lag_summary(b45_vs_gyro_diff_lags),
        "behind_deviceMotion_level": _lag_summary(b45_vs_dm_lags),
      },
    },
    "bytes_2_3": {
      "low12_off2000": disambiguate_0x075_signal(b23_12_off2000, refs, regimes),
      "u16_be_equals_low12": bool(top4_all == [0]),
      "u16_le_all_moving": {k: linear_fit_stats(b23_u16_le[regimes["all_moving"]], rv[regimes["all_moving"]]) for k, rv in refs.items()},
      "calibration_vs_specific_la_left_ms2": cal_b23_spec,
      "calibration_vs_acc_imu_left_ms2": cal_b23_acc,
      "calibration_vs_centripetal_left_ms2": cal_b23_cent,
      "carstate_reference_comparison": {
        "carstate_scale_ms2_per_cnt": round(1.0 / CARSTATE_LAT_ACCEL_DIV, 7),
        "carstate_zero_off2000": -CARSTATE_LAT_ACCEL_OFF,
        "empirical_scale_vs_specific_la": cal_b23_spec["slope"],
        "empirical_counts_per_ms2": round(1.0 / cal_b23_spec["slope"], 3) if cal_b23_spec["slope"] else None,
        "empirical_zero_off2000": cal_b23_spec["zero_raw"],
      },
      "latency_ms": {
        "behind_accelerometer_level": _lag_summary(b23_vs_acc_lags),
        "behind_accelerometer_diff": _lag_summary(b23_vs_acc_diff_lags),
        "behind_centripetal_vyaw": _lag_summary(b23_vs_vyaw_lags),
      },
    },
  }


def analyze_q2_0x240_motor(drives: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
  """Question 2: CAN 0x240 STEER_TORQUE_MOTOR cadence, sign, latency, OLS R^2, stiction separation."""
  all_segs = [s for segs in drives.values() for s in segs]
  if not all_segs:
    return {}

  # 1. Verify decoder vs carState.steeringTorqueEps
  motor = _concat_field(all_segs, "motor")
  cs_eps = _concat_field(all_segs, "cs_eps")
  decoder_check = linear_fit_stats(motor, cs_eps)

  # 2. Latencies per excited engaged segment
  lag_uti_to_motor, lag_eff_to_motor, lag_sens_to_motor, lag_uti_to_eff, lag_uti_to_sens = [], [], [], [], []
  lag_sr_to_motor, lag_uti_to_s1 = [], []
  for s in all_segs:
    if float(np.std(s["sr"])) >= 2.0:
      r_sr = estimate_lag_ms(s["sr"], s["motor"], max_lag_samples=35, use_diff=False)
      if r_sr["lag_ms"] is not None and abs(r_sr["r_at_best_lag"]) > 0.85:
        lag_sr_to_motor.append(r_sr["lag_ms"])
    eng = s["lat_active"] & (~s["sp"])
    if np.count_nonzero(eng) < 1000 or float(np.std(s["u_ti"])) < 40.0:
      continue
    for arr, x, y in (
      (lag_uti_to_motor, s["u_ti"], s["motor"]),
      (lag_eff_to_motor, s["lkas_eff"], s["motor"]),
      (lag_sens_to_motor, s["eps_sens"], s["motor"]),
      (lag_uti_to_eff, s["u_stock"], s["lkas_eff"]),
      (lag_uti_to_sens, s["u_ti"], s["eps_sens"]),
      (lag_uti_to_s1, s["u_ti"], s["eps_s1"]),
    ):
      res = estimate_lag_ms(x, y, max_lag_samples=35, use_diff=False)
      if res["lag_ms"] is not None and abs(res["r_at_best_lag"]) > 0.65:
        arr.append(res["lag_ms"])

  def _med_iqr(vals: list[float]) -> dict[str, Any]:
    if not vals:
      return {"n_segs": 0, "median_ms": None, "p25_ms": None, "p75_ms": None}
    a = np.asarray(vals, dtype=np.float64)
    return {
      "n_segs": int(a.size),
      "median_ms": round(float(np.median(a)), 2),
      "p25_ms": round(float(np.percentile(a, 25)), 2),
      "p75_ms": round(float(np.percentile(a, 75)), 2),
    }

  best_uti_lag_samples = int(round((float(np.median(lag_uti_to_motor)) if lag_uti_to_motor else 50.0) / 10.0))
  best_uti_lag_samples = max(0, min(20, best_uti_lag_samples))

  # Shift u_ti and u_stock per segment by lag so OLS isn't smeared by transport delay
  def _shift_seg(arr: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
      return arr
    out = np.empty_like(arr)
    out[:d] = arr[0]
    out[d:] = arr[:-d]
    return out

  u_ti_raw = _concat_field(all_segs, "u_ti")
  u_ti_del = np.concatenate([_shift_seg(s["u_ti"], best_uti_lag_samples) for s in all_segs])
  u_st_del = np.concatenate([_shift_seg(s["u_stock"], best_uti_lag_samples) for s in all_segs])
  lkas_eff = _concat_field(all_segs, "lkas_eff")
  ti_sens = _concat_field(all_segs, "ti_sens")
  eps_sens = _concat_field(all_segs, "eps_sens")
  eps_s1 = _concat_field(all_segs, "eps_s1")
  v = _concat_field(all_segs, "v")
  sa = _concat_field(all_segs, "sa")
  sr = _concat_field(all_segs, "sr")
  lat_active = _concat_field(all_segs, "lat_active")
  sp = _concat_field(all_segs, "sp")

  # Sign correlations on engaged hands-off moving frames
  m_eng_ho = lat_active & (~sp) & (np.abs(ti_sens) <= 12.0) & (v >= 5.0)
  m_eng_all = lat_active & (v >= 5.0)
  m_diseng = (~lat_active) & (v >= 5.0)

  signs = {
    "motor_vs_u_ti_del": linear_fit_stats(u_ti_del[m_eng_ho], motor[m_eng_ho]),
    "motor_vs_lkas_eff": linear_fit_stats(lkas_eff[m_eng_ho], motor[m_eng_ho]),
    "motor_vs_eps_sens": linear_fit_stats(eps_sens[m_eng_ho], motor[m_eng_ho]),
    "motor_vs_ti_sens_diseng": linear_fit_stats(ti_sens[m_diseng], motor[m_diseng]),
    "motor_vs_sa_eng": linear_fit_stats(sa[m_eng_ho], motor[m_eng_ho]),
    "motor_vs_sr_eng_ho": linear_fit_stats(sr[m_eng_ho], motor[m_eng_ho]),
    "motor_vs_sr_diseng": linear_fit_stats(sr[m_diseng], motor[m_diseng]),
    "eps_sens_vs_u_ti_lag20ms": linear_fit_stats(
      np.concatenate([_shift_seg(s["u_ti"], 2) for s in all_segs])[m_eng_ho],
      eps_sens[m_eng_ho],
    ),
    "eps_s1_vs_u_ti_lag20ms": linear_fit_stats(
      np.concatenate([_shift_seg(s["u_ti"], 2) for s in all_segs])[m_eng_ho],
      eps_s1[m_eng_ho],
    ),
  }

  def _run_models(mask: np.ndarray, u_ti_arr: np.ndarray) -> dict[str, Any]:
    X1 = np.column_stack([u_ti_arr[mask], lkas_eff[mask], ti_sens[mask], v[mask]])
    X2 = np.column_stack([
      u_ti_arr[mask], lkas_eff[mask], ti_sens[mask], v[mask],
      u_ti_arr[mask] * v[mask], u_ti_arr[mask] * np.abs(u_ti_arr[mask]),
    ])
    X3 = np.column_stack([eps_sens[mask], lkas_eff[mask], v[mask]])
    X4 = np.column_stack([u_ti_arr[mask], lkas_eff[mask], ti_sens[mask], v[mask], sr[mask]])
    return {
      "M1_prompt_linear_lagged": ols_regression(X1, motor[mask], ["u_ti", "lkas_effective", "ti_torque_sensor", "v_ego"]),
      "M2_nonlinear_speed_quad": ols_regression(X2, motor[mask], ["u_ti", "lkas_effective", "ti_torque_sensor", "v_ego", "u_ti_x_v", "u_ti_x_abs_u_ti"]),
      "M3_eps_sensor_direct": ols_regression(X3, motor[mask], ["eps_torque_sensor", "lkas_effective", "v_ego"]),
      "M4_with_steer_rate": ols_regression(X4, motor[mask], ["u_ti", "lkas_effective", "ti_torque_sensor", "v_ego", "steering_rate_deg"]),
    }

  # Also run M1 at lag=0 for direct comparison
  X1_lag0 = np.column_stack([u_ti_raw[m_eng_ho], lkas_eff[m_eng_ho], ti_sens[m_eng_ho], v[m_eng_ho]])
  m1_lag0 = ols_regression(X1_lag0, motor[m_eng_ho], ["u_ti", "lkas_effective", "ti_torque_sensor", "v_ego"])

  # 3. Stiction separation test: Stuck (|sr| < 0.5 deg/s) vs Moving (|sr| >= 2.0 deg/s)
  #    on engaged hands-off frames with |u_ti| >= 60 counts
  m_stuck = m_eng_ho & (np.abs(u_ti_del) >= 60.0) & (np.abs(sr) < 0.5)
  m_moving = m_eng_ho & (np.abs(u_ti_del) >= 60.0) & (np.abs(sr) >= 2.0)

  stiction_bins: dict[str, Any] = {}
  for bname, lo, hi in (("0_50", 0, 50), ("50_100", 50, 100), ("100_150", 100, 150), ("150_250", 150, 250), ("250_400", 250, 400), ("400_600", 400, 600)):
    bm_st = m_eng_ho & (np.abs(u_ti_del) >= lo) & (np.abs(u_ti_del) < hi) & (np.abs(sr) < 0.5)
    bm_mv = m_eng_ho & (np.abs(u_ti_del) >= lo) & (np.abs(u_ti_del) < hi) & (np.abs(sr) >= 2.0)
    st_sgn = np.sign(u_ti_del[bm_st])
    mv_sgn = np.sign(u_ti_del[bm_mv])
    stiction_bins[bname] = {
      "n_stuck": int(np.count_nonzero(bm_st)),
      "n_moving": int(np.count_nonzero(bm_mv)),
      "mean_signed_motor_stuck": round(float(np.mean(motor[bm_st] * st_sgn)), 2) if np.count_nonzero(bm_st) >= 20 else None,
      "mean_signed_motor_moving": round(float(np.mean(motor[bm_mv] * mv_sgn)), 2) if np.count_nonzero(bm_mv) >= 20 else None,
      "mean_signed_eps_sens_stuck": round(float(np.mean(eps_sens[bm_st] * st_sgn)), 2) if np.count_nonzero(bm_st) >= 20 else None,
      "mean_signed_eps_sens_moving": round(float(np.mean(eps_sens[bm_mv] * mv_sgn)), 2) if np.count_nonzero(bm_mv) >= 20 else None,
      "mean_u_ti_stuck": round(float(np.mean(np.abs(u_ti_del[bm_st]))), 1) if np.count_nonzero(bm_st) >= 20 else None,
      "mean_u_ti_moving": round(float(np.mean(np.abs(u_ti_del[bm_mv]))), 1) if np.count_nonzero(bm_mv) >= 20 else None,
    }

  # Breakaway event trace: find clean transitions from >=10 ticks stuck (|sr| < 0.5) to moving (|sr| >= 1.5)
  # with same-sign u_ti and hands-off
  pre_motor_at_brk, post_motor_at_brk, pre_u_at_brk, pre_eps_at_brk = [], [], [], []
  for s in all_segs:
    n_s = s["n"]
    sr_a = np.abs(s["sr"])
    ok = s["lat_active"] & (~s["sp"]) & (np.abs(s["ti_sens"]) <= 10.0) & (s["v"] >= 10.0)
    k = 20
    while k < n_s - 20:
      if ok[k] and sr_a[k] >= 1.5 and np.all(ok[k - 10:k]) and np.all(sr_a[k - 10:k] < 0.5):
        sgn_brk = float(np.sign(s["sr"][k]))
        u_pre = float(s["u_ti"][k - 1] * sgn_brk)
        if u_pre >= 40.0:
          pre_u_at_brk.append(u_pre)
          pre_motor_at_brk.append(float(s["motor"][k - 1] * sgn_brk))
          post_motor_at_brk.append(float(s["motor"][k + 10] * sgn_brk))
          pre_eps_at_brk.append(float(s["eps_sens"][k - 1] * sgn_brk))
          k += 30
          continue
      k += 1

  return {
    "cadence": {
      "0x240": _aggregate_cadence(all_segs, "0x240"),
      "0x241": _aggregate_cadence(all_segs, "0x241"),
      "0x24a": _aggregate_cadence(all_segs, "0x24a"),
      "0x243_send": _aggregate_cadence(all_segs, "0x243_send"),
      "0x249_send": _aggregate_cadence(all_segs, "0x249_send"),
    },
    "decoder_vs_carState_steeringTorqueEps": decoder_check,
    "latency_ms": {
      "u_ti_to_motor": _med_iqr(lag_uti_to_motor),
      "lkas_eff_to_motor": _med_iqr(lag_eff_to_motor),
      "eps_sens_to_motor": _med_iqr(lag_sens_to_motor),
      "sr_to_motor": _med_iqr(lag_sr_to_motor),
      "u_stock_to_lkas_eff": _med_iqr(lag_uti_to_eff),
      "u_ti_to_eps_sens": _med_iqr(lag_uti_to_sens),
      "u_ti_to_eps_s1": _med_iqr(lag_uti_to_s1),
      "ols_lag_applied_ms": best_uti_lag_samples * 10,
    },
    "sign_conventions_and_pairwise": signs,
    "regressions": {
      "engaged_hands_off_lag0": m1_lag0,
      "engaged_hands_off": _run_models(m_eng_ho, u_ti_del),
      "engaged_all": _run_models(m_eng_all, u_ti_del),
      "disengaged_driver": _run_models(m_diseng, u_ti_del),
    },
    "stiction_separation": {
      "stuck_ols": ols_regression(np.column_stack([u_ti_del[m_stuck], lkas_eff[m_stuck], v[m_stuck]]), motor[m_stuck], ["u_ti", "lkas_effective", "v_ego"]),
      "moving_ols": ols_regression(np.column_stack([u_ti_del[m_moving], lkas_eff[m_moving], v[m_moving]]), motor[m_moving], ["u_ti", "lkas_effective", "v_ego"]),
      "by_u_ti_bin_stuck_vs_moving": stiction_bins,
      "breakaway_events": {
        "n_events": len(pre_u_at_brk),
        "median_u_ti_pre_breakaway": round(float(np.median(pre_u_at_brk)), 1) if pre_u_at_brk else None,
        "median_motor_pre_breakaway": round(float(np.median(pre_motor_at_brk)), 2) if pre_motor_at_brk else None,
        "median_motor_100ms_post_breakaway": round(float(np.median(post_motor_at_brk)), 2) if post_motor_at_brk else None,
        "median_eps_sens_pre_breakaway": round(float(np.median(pre_eps_at_brk)), 2) if pre_eps_at_brk else None,
      },
    },
  }


def analyze_q3_speed_binned_fopdt(dry_segs: list[dict[str, Any]]) -> dict[str, Any]:
  """Question 3: Speed-binned FOPDT rack lag tau(v) and transport delay theta(v)."""
  if not dry_segs:
    return {}

  u_plant_cmd_segs = []
  u_plant_eff_segs = []
  y_sas_segs = []
  y_imu_segs = []
  base_masks = []
  v_segs = []

  for s in dry_segs:
    v = s["v"]
    roll = s["roll"]
    la_off = s["la_offset"]
    # Both predictor and measurements in LEFT-positive net tire lateral acceleration (m/s^2)
    u_cmd = plant_forward_vec(
      s["u_ti"], v, u_stock_left=s["u_stock"], lkas_blocked=s["lkas_blk"], use_measured_eff=False
    )
    u_eff = plant_forward_vec(
      s["u_ti"], v, lkas_effective=s["lkas_eff"], use_measured_eff=True
    )
    # Net tire lateral accel (LEFT+) = -meas_right + g*roll + lat_accel_offset
    y_sas = (-s["curv"] * (v * v)) + GRAVITY * roll + la_off
    # Use 100 Hz calibrated angularVelocity from carControl if finite, else deviceMotion
    wz_right = np.where(np.isfinite(s["cc_wz"]), s["cc_wz"], s["dm_wz"])
    y_imu = (-v * wz_right) + GRAVITY * roll + la_off

    # Clean engaged dry hands-off non-saturated mask
    clean = (
      s["lat_active"]
      & (~s["sp"])
      & (np.abs(s["ti_sens"]) <= 12.0)
      & (~s["sat"])
      & (np.abs(s["u_ti"]) < 585.0)
      & (~s["esp"])
      & (~s["brk"])
      & (~s["blnk"])
      & (s["stiffness"] >= 0.85)
    )
    u_plant_cmd_segs.append(u_cmd)
    u_plant_eff_segs.append(u_eff)
    y_sas_segs.append(y_sas)
    y_imu_segs.append(y_imu)
    base_masks.append(clean)
    v_segs.append(v)

  out: dict[str, Any] = {"speed_bins": {}, "overall_25_75_mph": {}}

  for bname, mph_lo, mph_hi in SPEED_BINS_MPH:
    v_lo, v_hi = mph_lo * MPH_TO_MS, mph_hi * MPH_TO_MS
    bin_masks = [bm & (vs >= v_lo) & (vs < v_hi) for bm, vs in zip(base_masks, v_segs)]
    excited_masks = [m & (np.abs(u) >= 0.30) for m, u in zip(bin_masks, u_plant_cmd_segs)]
    out["speed_bins"][bname] = {
      "speed_range_mph": [mph_lo, mph_hi],
      "clean_minutes": round(sum(int(np.count_nonzero(m)) for m in bin_masks) / 6000.0, 2),
      "cmd_to_sas": fit_fopdt_dynamics(u_plant_cmd_segs, y_sas_segs, bin_masks),
      "cmd_to_imu": fit_fopdt_dynamics(u_plant_cmd_segs, y_imu_segs, bin_masks),
      "meas_eff_to_sas": fit_fopdt_dynamics(u_plant_eff_segs, y_sas_segs, bin_masks),
      "cmd_to_sas_excited": fit_fopdt_dynamics(u_plant_cmd_segs, y_sas_segs, excited_masks),
    }

  all_masks = [bm & (vs >= 25.0 * MPH_TO_MS) & (vs < 75.0 * MPH_TO_MS) for bm, vs in zip(base_masks, v_segs)]
  out["overall_25_75_mph"] = {
    "clean_minutes": round(sum(int(np.count_nonzero(m)) for m in all_masks) / 6000.0, 2),
    "cmd_to_sas": fit_fopdt_dynamics(u_plant_cmd_segs, y_sas_segs, all_masks),
    "cmd_to_imu": fit_fopdt_dynamics(u_plant_cmd_segs, y_imu_segs, all_masks),
    "meas_eff_to_sas": fit_fopdt_dynamics(u_plant_eff_segs, y_sas_segs, all_masks),
  }
  return out


def analyze_q4_coulomb_shape(
  dry_segs: list[dict[str, Any]],
  *,
  theta_s: float = 0.20,
  tau_s: float = 0.70,
) -> dict[str, Any]:
  """Question 4: Low-torque 0.43 -> 0.85 shape error vs physical Coulomb offset f(u - F_c)."""
  if not dry_segs:
    return {}

  delay_samples = max(0, int(round(theta_s / 0.01)))

  u_filt_list, u_raw_list, v_list, blk_list, y_sas_list, y_imu_list, seg_idx_list, valid_list = [], [], [], [], [], [], [], []
  for s in dry_segs:
    v = s["v"]
    roll = s["roll"]
    la_off = s["la_offset"]
    u_ti = s["u_ti"]
    # Lag-align u_ti with the empirical FOPDT dynamics so transient lag doesn't bias static shape
    u_f = filter_fopdt(u_ti, delay_samples, tau_s, dt=0.01)
    y_sas = (-s["curv"] * (v * v)) + GRAVITY * roll + la_off
    wz_right = np.where(np.isfinite(s["cc_wz"]), s["cc_wz"], s["dm_wz"])
    y_imu = (-v * wz_right) + GRAVITY * roll + la_off

    # Quasi-steady engaged dry straight / mild-curve frames (both actuators active, low road bank)
    road_roll = roll + la_off / GRAVITY
    valid = (
      s["lat_active"]
      & (~s["sp"])
      & (np.abs(s["ti_sens"]) <= 10.0)
      & (~s["sat"])
      & (~s["esp"])
      & (~s["brk"])
      & (~s["blnk"])
      & (~s["lkas_blk"])
      & (v >= 13.0)
      & (np.abs(s["sr"]) <= 6.0)
      & (np.abs(road_roll) <= 0.045)
      & (np.abs(u_f) >= 20.0)
      & (np.abs(u_f) <= 560.0)
      & ((u_f * u_ti) > 0.0)
    )
    u_filt_list.append(u_f)
    u_raw_list.append(u_ti)
    v_list.append(v)
    blk_list.append(s["lkas_blk"])
    y_sas_list.append(y_sas)
    y_imu_list.append(y_imu)
    seg_idx_list.append(np.full(s["n"], s["seg_idx"], dtype=int))
    valid_list.append(valid)

  u_f = np.concatenate(u_filt_list)
  v_all = np.concatenate(v_list)
  blk_all = np.concatenate(blk_list)
  y_sas = np.concatenate(y_sas_list)
  y_imu = np.concatenate(y_imu_list)
  seg_idx = np.concatenate(seg_idx_list)
  valid = np.concatenate(valid_list)

  m_low = valid & (np.abs(u_f) <= 300.0)
  m_full = valid & (np.abs(u_f) <= 560.0)
  m_cold = seg_idx < 5       # First 5 minutes of drive
  m_warm = seg_idx >= 15     # > 15 minutes warmed up
  m_left = u_f > 0.0
  m_right = u_f < 0.0

  def _slice_fit(mask: np.ndarray, y_arr: np.ndarray) -> dict[str, Any]:
    return fit_coulomb_deadzone(u_f[mask], y_arr[mask], v=v_all[mask], lkas_blocked=blk_all[mask])

  return {
    "lag_alignment_used": {"theta_s": round(theta_s, 3), "tau_s": round(tau_s, 3)},
    "low_torque_le300_sas": {
      "all": _slice_fit(m_low, y_sas),
      "cold_0_5min": _slice_fit(m_low & m_cold, y_sas),
      "warm_gt15min": _slice_fit(m_low & m_warm, y_sas),
      "left": _slice_fit(m_low & m_left, y_sas),
      "right": _slice_fit(m_low & m_right, y_sas),
      "cold_left": _slice_fit(m_low & m_cold & m_left, y_sas),
      "cold_right": _slice_fit(m_low & m_cold & m_right, y_sas),
      "warm_left": _slice_fit(m_low & m_warm & m_left, y_sas),
      "warm_right": _slice_fit(m_low & m_warm & m_right, y_sas),
    },
    "low_torque_le300_imu": {
      "all": _slice_fit(m_low, y_imu),
      "cold_0_5min": _slice_fit(m_low & m_cold, y_imu),
      "warm_gt15min": _slice_fit(m_low & m_warm, y_imu),
      "left": _slice_fit(m_low & m_left, y_imu),
      "right": _slice_fit(m_low & m_right, y_imu),
    },
    "full_torque_le560_sas": {
      "all": _slice_fit(m_full, y_sas),
      "cold_0_5min": _slice_fit(m_full & m_cold, y_sas),
      "warm_gt15min": _slice_fit(m_full & m_warm, y_sas),
      "left": _slice_fit(m_full & m_left, y_sas),
      "right": _slice_fit(m_full & m_right, y_sas),
    },
    "full_torque_le560_imu": {
      "all": _slice_fit(m_full, y_imu),
      "cold_0_5min": _slice_fit(m_full & m_cold, y_imu),
      "warm_gt15min": _slice_fit(m_full & m_warm, y_imu),
      "left": _slice_fit(m_full & m_left, y_imu),
      "right": _slice_fit(m_full & m_right, y_imu),
    },
  }


def run_investigation(
  drive_specs: list[tuple[str, Path, bool]],
  *,
  max_workers: int = 12,
  max_segments: int | None = None,
) -> dict[str, Any]:
  """Run all 4 empirical analyses across anonymized drives `(label, path, is_wet)`."""
  drives: dict[str, list[dict[str, Any]]] = {}
  wet_labels: set[str] = set()
  drive_summaries: dict[str, Any] = {}

  for raw_label, path, is_wet in drive_specs:
    label = sanitize_drive_label(raw_label)
    segs = load_drive_segments(path, max_workers=max_workers, max_segments=max_segments)
    drives[label] = segs
    if is_wet:
      wet_labels.add(label)
    eng_s = sum(int(np.count_nonzero(s["lat_active"])) for s in segs) * 0.01
    esp_ticks = sum(int(np.count_nonzero(s["esp"])) for s in segs)
    wiper_pct = round(100.0 * float(np.mean([s["wiper_active_frac"] for s in segs])), 1) if segs else 0.0
    drive_summaries[label] = {
      "is_wet": bool(is_wet),
      "n_segments": len(segs),
      "seg_idx_range": [segs[0]["seg_idx"], segs[-1]["seg_idx"]] if segs else [],
      "total_minutes": round(sum(s["duration_s"] for s in segs) / 60.0, 2),
      "engaged_minutes": round(eng_s / 60.0, 2),
      "esp_active_ticks": int(esp_ticks),
      "wiper_active_pct": wiper_pct,
    }

  dry_segs = [s for label, segs in drives.items() if label not in wet_labels for s in segs]

  q1 = analyze_q1_0x075(drives, wet_labels)
  q2 = analyze_q2_0x240_motor(drives)
  q3 = analyze_q3_speed_binned_fopdt(dry_segs)

  # Anchor Q4 lag alignment to empirical Q3 overall dry SAS fit
  ov = q3.get("overall_25_75_mph", {}).get("cmd_to_sas", {})
  theta_use = float(ov.get("theta_s") or 0.20)
  tau_use = float(ov.get("tau_s") or 0.70)
  q4 = analyze_q4_coulomb_shape(dry_segs, theta_s=theta_use, tau_s=tau_use)

  return {
    "drives": drive_summaries,
    "q1_can_0x075_identity": q1,
    "q2_can_0x240_motor": q2,
    "q3_speed_binned_fopdt": q3,
    "q4_coulomb_low_torque": q4,
  }


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Empirical CX-5 Gen1 TI rlog physics & CAN signal-ID investigator")
  parser.add_argument(
    "--drive",
    action="append",
    required=True,
    help="Drive spec: label=path[:wet] (e.g. drive_002f=/data/rlogs-002f or drive_0026_wet=/data/rlogs-0026-wet:wet)",
  )
  parser.add_argument("--json-out", type=Path, default=None, help="Path to save privacy-clean JSON results")
  parser.add_argument("--workers", type=int, default=12, help="Parallel worker processes")
  parser.add_argument("--max-segments", type=int, default=None, help="Optional cap on segments per drive")
  args = parser.parse_args(argv)

  specs: list[tuple[str, Path, bool]] = []
  for item in args.drive:
    if "=" not in item:
      raise SystemExit(f"Invalid --drive spec (expected label=path[:wet]): {item}")
    label, rest = item.split("=", 1)
    is_wet = rest.endswith(":wet")
    if is_wet:
      rest = rest[:-4]
    specs.append((label, Path(rest), is_wet))

  results = run_investigation(specs, max_workers=args.workers, max_segments=args.max_segments)

  if args.json_out is not None:
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(results, indent=2), encoding="utf-8")

  # Concise privacy-clean console summary
  print("=== DRIVES ===")
  for k, v in results["drives"].items():
    print(f"  {k}: {v}")
  q1 = results["q1_can_0x075_identity"]
  print("\n=== Q1: CAN 0x075 ===")
  print("  cadence:", q1.get("cadence_0x075"))
  print("  b45 best_ref:", q1["bytes_4_5"]["u16_be"]["overall_best_ref"], "r2:", q1["bytes_4_5"]["u16_be"]["overall_best_r2"])
  print("  b45 planner comparison:", q1["bytes_4_5"]["planner_reference_comparison"])
  print("  b45 latency:", q1["bytes_4_5"]["latency_ms"])
  print("  b23 best_ref:", q1["bytes_2_3"]["low12_off2000"]["overall_best_ref"], "r2:", q1["bytes_2_3"]["low12_off2000"]["overall_best_r2"])
  print("  b23 carstate comparison:", q1["bytes_2_3"]["carstate_reference_comparison"])
  print("  b23 latency:", q1["bytes_2_3"]["latency_ms"])
  q2 = results["q2_can_0x240_motor"]
  print("\n=== Q2: CAN 0x240 STEER_TORQUE_MOTOR ===")
  print("  latency:", q2.get("latency_ms"))
  print("  engaged_ho M1:", q2["regressions"]["engaged_hands_off"]["M1_prompt_linear_lagged"])
  print("  breakaway events:", q2["stiction_separation"]["breakaway_events"])
  q3 = results["q3_speed_binned_fopdt"]
  print("\n=== Q3: SPEED-BINNED FOPDT ===")
  for bn, bv in q3.get("speed_bins", {}).items():
    print(f"  {bn} ({bv['clean_minutes']} min): SAS={bv['cmd_to_sas']} | IMU={bv['cmd_to_imu']}")
  print("  OVERALL:", q3.get("overall_25_75_mph"))
  q4 = results["q4_coulomb_low_torque"]
  print("\n=== Q4: COULOMB LOW-TORQUE ===")
  for k in ("all", "cold_0_5min", "warm_gt15min", "left", "right"):
    s = q4["low_torque_le300_sas"][k]
    print(f"  low300 SAS [{k}]: lin={s.get('linear')} coul={s.get('coulomb_linear')} plant_coul={s.get('plant_coulomb')}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
