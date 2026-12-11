#!/usr/bin/env python3
"""Multi-worker real-ONNX CUDA benchmark runner with live GPU watchdog.

Runs 1..N StarPilot driving models (e.g. ``vfof223,fof223,tsf``) across
configured controller variants and road stretches in parallel using isolated
``spawn`` worker processes (separate CUDA + MuJoCo EGL contexts per worker),
while an active :class:`GpuWatchdog` continuously polls ``nvidia-smi`` so the
benchmark never overloads a shared GPU (preserving VRAM headroom, throttling on
high utilization/temperature, backing off for external host processes, and
shedding idle workers under emergency VRAM/thermal pressure).

Import safety:
  Top-level imports are strictly Python standard library so unit tests and
  scheduling helpers run cleanly on any host without ``onnxruntime``, ``mujoco``,
  or StarPilot container mounts.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import multiprocessing as mp
from multiprocessing.connection import Connection, wait as mp_wait
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types
from typing import Any, Callable, Iterable, Sequence


DEFAULT_MODELS: tuple[str, ...] = ("vfof223", "fof223", "tsf")

BENCH_PLANT_PROFILE: dict[str, Any] = {
  "steer_kp": 0.45,
  "rack_tau_s": 0.55,
  "steer_delay_s": 0.15,
  "rack_stiction_counts": 65.0,
  "sas_noise_deg": 0.05,
  "sas_quantize": True,
  "left_gain": 0.96,
  "right_gain": 0.88,
  "align_bias_la": 0.0,
  "bank_assist_frac": 0.80,
  "steer_ratio_true": 19.4,
  "angle_offset_deg_true": 0.0,
}

SELECTED_ROAD_IDS: list[str] = [
  "road-0037",
  "road-0100",
  "road-0075",
  "road-0078",
  "road-0004",
  "road-0024",
]

LIVE_CONFIGS: list[dict[str, Any]] = [
  {"id": "PHASE2B_COLD", "init_lr": None, "pruned_control": True},
  {"id": "PHASE2B_WARM", "init_lr": (0.96, 0.88), "pruned_control": True},
]

PHASE3_CONFIGS: list[dict[str, Any]] = [
  {"id": "PHASE2_WARM",   "init_lr": (0.96, 0.88)},
  {"id": "P3_DELAY_KD15", "init_lr": (0.96, 0.88), "delay_horizon": True, "unwind_kd": 0.015},
  {"id": "P3_FULL_CLEAN", "init_lr": (0.96, 0.88), "delay_horizon": True, "unwind_kd": 0.015, "wire_fb": True, "plant_offset": True},
]

# Backward-compatible alias matching onnx_phase3_bench.py
CONFIGS = PHASE3_CONFIGS


class CornerComfortAccumulator:
  """100 Hz tick observer computing corner entry/exit comfort bounds."""

  def __init__(self, dt: float = 0.01) -> None:
    self.dt = float(dt)
    self._prev_road_la: float | None = None
    self._d_road_la_lp = 0.0
    self.entry_outside: list[float] = []
    self._in_curve_dir = 0
    self._exit_dir = 0
    self._exit_timer = 0.0
    self.exit_inside: list[float] = []
    self.exit_bounce: list[float] = []

  def add(self, tick: dict[str, Any]) -> None:
    if not tick.get("lat_active", False) or tick.get("steering_pressed", False):
      self._prev_road_la = None
      self._d_road_la_lp = 0.0
      self._in_curve_dir = 0
      self._exit_dir = 0
      self._exit_timer = 0.0
      return
    v = float(tick["v_ego"])
    road_la = float(tick["road_k"]) * (v * v)
    y_err = float(tick["y_err"])
    raw_d = 0.0 if self._prev_road_la is None else (road_la - self._prev_road_la) / self.dt
    self._prev_road_la = road_la
    self._d_road_la_lp += (self.dt / (0.15 + self.dt)) * (raw_d - self._d_road_la_lp)
    d_la = self._d_road_la_lp
    abs_road = abs(road_la)
    if abs_road >= 0.40 and road_la * d_la > 0.12:
      cdir = 1 if road_la > 0.0 else -1
      self.entry_outside.append(-cdir * y_err)
    if abs_road >= 0.70:
      cdir = 1 if road_la > 0.0 else -1
      if self._in_curve_dir != 0 and cdir != self._in_curve_dir:
        self._exit_dir = self._in_curve_dir
        self._exit_timer = 0.0
      self._in_curve_dir = cdir
    elif self._in_curve_dir != 0 and abs_road < 0.45:
      self._exit_dir = self._in_curve_dir
      self._in_curve_dir = 0
      self._exit_timer = 0.0
    if self._exit_dir != 0:
      self._exit_timer += self.dt
      if self._exit_timer <= 2.5:
        ed = self._exit_dir
        self.exit_inside.append(max(0.0, ed * y_err))
        self.exit_bounce.append(max(0.0, -ed * y_err))
      else:
        self._exit_dir = 0
        self._exit_timer = 0.0

  def finalize(self) -> dict[str, float | None]:
    return {
      "entry_outside_max_m": round(float(max(self.entry_outside)), 4) if self.entry_outside else None,
      "exit_inside_max_m": round(float(max(self.exit_inside)), 4) if self.exit_inside else None,
      "exit_bounce_max_m": round(float(max(self.exit_bounce)), 4) if self.exit_bounce else None,
    }


# ---------------------------------------------------------------------------
# Live GPU Watchdog
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WatchdogConfig:
  min_free_vram_mb: int = 4096
  emergency_free_vram_mb: int = 2048
  vram_per_worker_mb: int = 1800
  max_gpu_util_pct: float = 88.0
  max_gpu_temp_c: float = 82.0
  emergency_gpu_temp_c: float = 86.0
  external_vram_backoff_mb: int = 2048
  util_window: int = 3
  cool_pause_s: float = 3.0
  poll_interval_s: float = 1.0
  gpu_index: int = 0
  fallback_workers: int = 2
  smi_timeout_s: float = 3.0


@dataclass(frozen=True)
class GpuSnapshot:
  timestamp: float
  gpu_name: str
  total_vram_mb: float
  free_vram_mb: float
  used_vram_mb: float
  gpu_util_pct: float
  gpu_temp_c: float
  external_vram_mb: float
  own_vram_mb: float
  compute_apps: tuple[tuple[int, float], ...] = ()
  available: bool = True


@dataclass(frozen=True)
class WatchdogDecision:
  target_workers: int
  allow_dispatch: bool
  shed_idle_workers: bool
  shed_target_workers: int
  wait_s: float
  reason: str
  rolling_util_pct: float | None = None
  snapshot: GpuSnapshot | None = None


def _parse_float(token: str, default: float = 0.0) -> float:
  s = token.strip()
  if not s or s.startswith("[") or s.upper() == "N/A":
    return default
  # Strip any trailing unit string just in case
  parts = s.split()
  try:
    return float(parts[0])
  except (ValueError, IndexError):
    return default


def _parse_gpu_query_csv(stdout: str) -> tuple[str, float, float, float, float, float] | None:
  """Parse ``nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu``."""
  for raw_line in stdout.splitlines():
    line = raw_line.strip()
    if not line:
      continue
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 6:
      continue
    gpu_name = parts[0]
    total_mb = _parse_float(parts[1], -1.0)
    free_mb = _parse_float(parts[2], -1.0)
    used_mb = _parse_float(parts[3], -1.0)
    util_pct = _parse_float(parts[4], 0.0)
    temp_c = _parse_float(parts[5], 0.0)
    if total_mb <= 0.0 or free_mb < 0.0 or used_mb < 0.0:
      continue
    return gpu_name, total_mb, free_mb, used_mb, util_pct, temp_c
  return None


def _parse_compute_apps_csv(stdout: str) -> tuple[tuple[int, float], ...]:
  """Parse ``nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits``."""
  apps: list[tuple[int, float]] = []
  for raw_line in stdout.splitlines():
    line = raw_line.strip()
    if not line:
      continue
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
      continue
    try:
      pid = int(parts[0])
    except ValueError:
      continue
    mem_mb = _parse_float(parts[1], 0.0)
    apps.append((pid, max(0.0, mem_mb)))
  return tuple(apps)


class GpuWatchdog:
  """Live NVIDIA GPU watchdog governing multi-worker benchmark concurrency."""

  def __init__(
    self,
    provider: str = "cuda",
    config: WatchdogConfig | None = None,
    *,
    command_runner: Callable[..., Any] | None = None,
    clock: Callable[[], float] | None = None,
  ) -> None:
    self.provider = str(provider).lower()
    self.config = config or WatchdogConfig()
    self._run_cmd = command_runner or subprocess.run
    self._clock = clock or time.monotonic
    self._util_history: deque[float] = deque(maxlen=max(1, int(self.config.util_window)))
    self._last_snapshot: GpuSnapshot | None = None
    self._last_cool_pause_until: float = 0.0
    self._baseline_used_vram_mb: float | None = None
    self._observed_own_vram_mb: float = 0.0
    self._last_ready_workers: int = 0
    self._smi_warned = False

  @property
  def enabled(self) -> bool:
    return self.provider == "cuda"

  @property
  def last_snapshot(self) -> GpuSnapshot | None:
    return self._last_snapshot

  def _exec_smi(self, args: list[str]) -> str | None:
    cmd = ["nvidia-smi", *args]
    try:
      proc = self._run_cmd(
        cmd,
        capture_output=True,
        text=True,
        timeout=self.config.smi_timeout_s,
        check=False,
      )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
      return None
    if getattr(proc, "returncode", 1) != 0:
      return None
    return str(getattr(proc, "stdout", "") or "")

  def poll(
    self,
    *,
    own_pids: Iterable[int] = (),
    ready_workers: int = 0,
  ) -> GpuSnapshot:
    now = float(self._clock())
    if not self.enabled:
      snap = GpuSnapshot(
        timestamp=now,
        gpu_name="cpu",
        total_vram_mb=0.0,
        free_vram_mb=0.0,
        used_vram_mb=0.0,
        gpu_util_pct=0.0,
        gpu_temp_c=0.0,
        external_vram_mb=0.0,
        own_vram_mb=0.0,
        compute_apps=(),
        available=False,
      )
      self._last_snapshot = snap
      return snap

    idx = str(int(self.config.gpu_index))
    gpu_out = self._exec_smi([
      "--query-gpu=name,memory.total,memory.free,memory.used,utilization.gpu,temperature.gpu",
      "--format=csv,noheader,nounits",
      "-i", idx,
    ])
    parsed = _parse_gpu_query_csv(gpu_out) if gpu_out is not None else None
    if parsed is None:
      snap = GpuSnapshot(
        timestamp=now,
        gpu_name="unavailable",
        total_vram_mb=0.0,
        free_vram_mb=0.0,
        used_vram_mb=0.0,
        gpu_util_pct=0.0,
        gpu_temp_c=0.0,
        external_vram_mb=0.0,
        own_vram_mb=0.0,
        compute_apps=(),
        available=False,
      )
      self._last_snapshot = snap
      return snap

    gpu_name, total_mb, free_mb, used_mb, util_pct, temp_c = parsed
    apps_out = self._exec_smi([
      "--query-compute-apps=pid,used_memory",
      "--format=csv,noheader,nounits",
      "-i", idx,
    ])
    apps = _parse_compute_apps_csv(apps_out) if apps_out is not None else ()

    own_pid_set = {int(p) for p in own_pids if p}
    own_apps_mb = sum(mem for pid, mem in apps if pid in own_pid_set)
    ext_apps_mb = sum(mem for pid, mem in apps if pid not in own_pid_set)

    # Account for both explicit compute apps and host graphics/WDDM apps
    # (on Windows/WSL2 Docker, host browser/desktop/games appear in memory.used
    # even when --query-compute-apps cannot see host WDDM PIDs).
    rw = max(0, int(ready_workers))
    if own_apps_mb > 0.0:
      est_own_mb = own_apps_mb
      self._observed_own_vram_mb = own_apps_mb
      self._last_ready_workers = rw
    else:
      if rw == 0:
        self._baseline_used_vram_mb = used_mb
        self._observed_own_vram_mb = 0.0
        self._last_ready_workers = 0
        est_own_mb = 0.0
      else:
        max_possible_own = rw * float(self.config.vram_per_worker_mb)
        if self._baseline_used_vram_mb is None:
          est_own_mb = max_possible_own
        else:
          if rw > self._last_ready_workers:
            delta = max(0.0, used_mb - self._baseline_used_vram_mb)
            self._observed_own_vram_mb = min(max_possible_own, max(self._observed_own_vram_mb, delta))
          elif rw < self._last_ready_workers and self._last_ready_workers > 0:
            self._observed_own_vram_mb *= (rw / float(self._last_ready_workers))
          self._last_ready_workers = rw
          est_own_mb = min(max_possible_own, self._observed_own_vram_mb)
    inferred_ext_mb = max(0.0, used_mb - est_own_mb)
    external_vram_mb = max(ext_apps_mb, inferred_ext_mb)

    self._util_history.append(util_pct)
    snap = GpuSnapshot(
      timestamp=now,
      gpu_name=gpu_name,
      total_vram_mb=total_mb,
      free_vram_mb=free_mb,
      used_vram_mb=used_mb,
      gpu_util_pct=util_pct,
      gpu_temp_c=temp_c,
      external_vram_mb=external_vram_mb,
      own_vram_mb=est_own_mb,
      compute_apps=apps,
      available=True,
    )
    self._last_snapshot = snap
    return snap

  def rolling_util_pct(self) -> float | None:
    if not self._util_history:
      return None
    return sum(self._util_history) / float(len(self._util_history))

  def initial_worker_budget(self, max_workers: int) -> int:
    """Compute safe initial worker cap before spawning any worker processes."""
    max_w = max(1, int(max_workers))
    decision = self.evaluate(
      max_w,
      active_workers=0,
      ready_workers=0,
      starting_workers=0,
      own_pids=(),
    )
    return max(1, min(max_w, decision.target_workers))

  def target_workers(
    self,
    max_workers: int,
    *,
    active_workers: int = 0,
    ready_workers: int = 0,
    starting_workers: int = 0,
    own_pids: Iterable[int] = (),
  ) -> int:
    """Compute live dynamic target worker count for the next dispatch step."""
    return self.evaluate(
      max_workers,
      active_workers=active_workers,
      ready_workers=ready_workers,
      starting_workers=starting_workers,
      own_pids=own_pids,
    ).target_workers

  def evaluate(
    self,
    max_workers: int,
    *,
    active_workers: int = 0,
    ready_workers: int = 0,
    starting_workers: int = 0,
    own_pids: Iterable[int] = (),
    snapshot: GpuSnapshot | None = None,
  ) -> WatchdogDecision:
    """Poll GPU state and return concurrency + dispatch + shedding decision."""
    max_w = max(1, int(max_workers))
    active_w = max(0, int(active_workers))
    ready_w = max(0, int(ready_workers))
    starting_w = max(0, int(starting_workers))
    cfg = self.config

    if not self.enabled:
      return WatchdogDecision(
        target_workers=max_w,
        allow_dispatch=active_w < max_w,
        shed_idle_workers=False,
        shed_target_workers=max_w,
        wait_s=0.0,
        reason="cpu_mode",
        rolling_util_pct=None,
        snapshot=snapshot,
      )

    if snapshot is None:
      snap = self.poll(own_pids=own_pids, ready_workers=ready_w)
    else:
      snap = snapshot
      if snap.available:
        self._util_history.append(snap.gpu_util_pct)
      self._last_snapshot = snap

    if not snap.available:
      fb = max(1, min(max_w, int(cfg.fallback_workers)))
      return WatchdogDecision(
        target_workers=fb,
        allow_dispatch=active_w < fb,
        shed_idle_workers=False,
        shed_target_workers=fb,
        wait_s=0.0,
        reason="smi_unavailable",
        rolling_util_pct=None,
        snapshot=snap,
      )

    rolling_util = self.rolling_util_pct()
    if rolling_util is None:
      rolling_util = snap.gpu_util_pct

    # Emergency 1: Critical VRAM shortage -> pause dispatch & shed ALL idle workers
    if snap.free_vram_mb < float(cfg.emergency_free_vram_mb):
      return WatchdogDecision(
        target_workers=1,
        allow_dispatch=False,
        shed_idle_workers=True,
        shed_target_workers=0,
        wait_s=float(cfg.cool_pause_s),
        reason="emergency_vram",
        rolling_util_pct=rolling_util,
        snapshot=snap,
      )

    # Emergency 2: Critical GPU temperature -> pause dispatch & shed idle extras
    if snap.gpu_temp_c > float(cfg.emergency_gpu_temp_c):
      self._last_cool_pause_until = max(self._last_cool_pause_until, snap.timestamp + float(cfg.cool_pause_s))
      return WatchdogDecision(
        target_workers=1,
        allow_dispatch=False,
        shed_idle_workers=True,
        shed_target_workers=1,
        wait_s=float(cfg.cool_pause_s),
        reason="emergency_temp",
        rolling_util_pct=rolling_util,
        snapshot=snap,
      )

    # Compute VRAM-based concurrency ceiling.
    # Ready workers' VRAM is already subtracted from snap.free_vram_mb;
    # starting workers have not finished allocating CUDA memory yet so we
    # reserve vram_per_worker_mb for each starting worker.
    per_w = max(256.0, float(cfg.vram_per_worker_mb))
    reserved_starting_mb = starting_w * per_w
    headroom_mb = snap.free_vram_mb - float(cfg.min_free_vram_mb) - reserved_starting_mb
    allowed_by_free_vram = ready_w + starting_w + math.floor(headroom_mb / per_w)

    vram_cap = max(1, allowed_by_free_vram)
    reasons: list[str] = []
    ext_backoff = snap.external_vram_mb > float(cfg.external_vram_backoff_mb)
    if ext_backoff:
      vram_cap = max(1, allowed_by_free_vram - 1)
      reasons.append("ext_vram_backoff")

    target = max(1, min(max_w, vram_cap))
    allow_dispatch = True
    shed_idle = False
    shed_target = target
    wait_s = 0.0

    # Soft low VRAM (< min_free_vram_mb): shed excess idle workers to recover headroom
    if snap.free_vram_mb < float(cfg.min_free_vram_mb):
      reasons.append("low_vram")
      shed_idle = True
      shed_target = max(1, min(target, ready_w - 1 if ready_w > 1 else 1))
      target = min(target, shed_target)
      if active_w >= target:
        allow_dispatch = False
        wait_s = max(wait_s, float(cfg.poll_interval_s))

    # Elevated GPU temp (> max_gpu_temp_c): throttle down to 1 & cool-pause between jobs
    if snap.gpu_temp_c > float(cfg.max_gpu_temp_c):
      reasons.append("high_temp")
      target = 1
      shed_target = min(shed_target, 1)
      if active_w >= 1:
        allow_dispatch = False
        wait_s = max(wait_s, float(cfg.cool_pause_s))
      else:
        if snap.timestamp < self._last_cool_pause_until:
          allow_dispatch = False
          wait_s = max(wait_s, max(0.2, self._last_cool_pause_until - snap.timestamp))
        elif self._last_cool_pause_until == 0.0:
          # First sighting of elevated temp: trigger a cool-pause before next dispatch
          self._last_cool_pause_until = snap.timestamp + float(cfg.cool_pause_s)
          allow_dispatch = False
          wait_s = max(wait_s, float(cfg.cool_pause_s))
        else:
          # Cool-pause completed while active_w == 0: allow 1 job, then re-arm cool-pause
          self._last_cool_pause_until = 0.0
    else:
      self._last_cool_pause_until = 0.0

    # High rolling GPU utilization (> max_gpu_util_pct): pause new launches & downscale target
    if rolling_util > float(cfg.max_gpu_util_pct):
      reasons.append("high_util")
      target = max(1, target - 1)
      allow_dispatch = False
      wait_s = max(wait_s, float(cfg.poll_interval_s))

    if active_w >= target:
      allow_dispatch = False

    reason = "+".join(reasons) if reasons else "ok"
    return WatchdogDecision(
      target_workers=target,
      allow_dispatch=allow_dispatch,
      shed_idle_workers=shed_idle,
      shed_target_workers=shed_target,
      wait_s=wait_s,
      reason=reason,
      rolling_util_pct=rolling_util,
      snapshot=snap,
    )

  def format_telemetry(
    self,
    active_workers: int,
    max_workers: int,
    decision: WatchdogDecision,
    *,
    live_workers: int | None = None,
  ) -> str:
    snap = decision.snapshot
    if snap is None or not snap.available:
      return f"[watchdog] active={active_workers}/{max_workers} mode={decision.reason}"
    msg = (
      f"[watchdog] active={active_workers}/{max_workers} "
      f"free_vram={int(round(snap.free_vram_mb))}MB "
      f"util={int(round(snap.gpu_util_pct))}% "
      f"temp={int(round(snap.gpu_temp_c))}C "
      f"ext_vram={int(round(snap.external_vram_mb))}MB"
    )
    if live_workers is not None and live_workers != active_workers:
      msg += f" pool={live_workers}"
    if decision.reason != "ok":
      msg += f" target={decision.target_workers} status={decision.reason}"
    return msg


# ---------------------------------------------------------------------------
# Job & Output Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchJob:
  job_id: int
  model_id: str
  config: dict[str, Any]
  road_id: str
  road_index: int

  @property
  def config_id(self) -> str:
    return str(self.config["id"])


@dataclass
class BenchResult:
  job_id: int
  model_id: str
  config_id: str
  road_id: str
  road_index: int
  row: dict[str, Any]
  worker_id: int
  worker_pid: int
  elapsed_s: float
  error: str | None = None


def build_jobs(
  models: Sequence[str],
  configs: Sequence[dict[str, Any]],
  road_ids: Sequence[str],
) -> list[BenchJob]:
  """Build the full deterministic list of ``(model, config, road)`` jobs."""
  jobs: list[BenchJob] = []
  jid = 0
  for model_id in models:
    for cfg in configs:
      for road_idx, road_id in enumerate(road_ids):
        jobs.append(BenchJob(
          job_id=jid,
          model_id=str(model_id),
          config=dict(cfg),
          road_id=str(road_id),
          road_index=road_idx,
        ))
        jid += 1
  return jobs


def assemble_model_outputs(
  results: Sequence[BenchResult],
  models: Sequence[str],
  configs: Sequence[dict[str, Any]],
  road_ids: Sequence[str],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
  """Assemble per-model ``{config_id: [row, ...]}`` deterministically sorted by ``road_ids``."""
  road_order = {rid: idx for idx, rid in enumerate(road_ids)}
  grouped: dict[str, dict[str, list[BenchResult]]] = {
    m: {str(c["id"]): [] for c in configs}
    for m in models
  }
  for res in results:
    if res.error is not None:
      continue
    grouped[res.model_id][res.config_id].append(res)

  assembled: dict[str, dict[str, list[dict[str, Any]]]] = {}
  for m in models:
    out_m: dict[str, list[dict[str, Any]]] = {}
    for cfg in configs:
      cid = str(cfg["id"])
      items = sorted(
        grouped[m][cid],
        key=lambda r: (road_order.get(r.road_id, r.road_index), r.job_id),
      )
      out_m[cid] = [r.row for r in items]
    assembled[m] = out_m
  return assembled


def resolve_output_paths(
  models: Sequence[str],
  *,
  out_dir: Path,
  out_name: str | None = None,
  out_prefix: str | None = None,
) -> dict[str, Path]:
  """Resolve exact output file path per model (backward-compatible with ``--out-name``)."""
  paths: dict[str, Path] = {}
  if out_prefix:
    for m in models:
      paths[m] = out_dir / f"{out_prefix}{m}.json"
    return paths

  if out_name:
    if len(models) == 1:
      paths[models[0]] = out_dir / out_name
    else:
      p = Path(out_name)
      stem = p.stem
      suffix = p.suffix or ".json"
      for m in models:
        paths[m] = out_dir / f"{stem}_{m}{suffix}"
    return paths

  for m in models:
    paths[m] = out_dir / f"onnx_bench_{m}.json"
  return paths


# ---------------------------------------------------------------------------
# Lazy Container Runtime & Single-Stretch Runner (executes inside worker)
# ---------------------------------------------------------------------------

def source_provenance(starpilot: Path, companion: Path) -> dict[str, Any]:
  files = [
    "openpilot/selfdrive/controls/lib/mazda_ti_pruned_control.py",
    "openpilot/selfdrive/controls/lib/latcontrol_torque.py",
    "opendbc_repo/opendbc/car/mazda/lateral_plant.py",
    "openpilot/starpilot/lateral/lane_change_smoothing.py",
    "openpilot/starpilot/mazda_ti/ti_curve_demand.py",
    "openpilot/starpilot/mazda_ti/ti_curve_plan.py",
    "openpilot/starpilot/mazda_ti/preflight/real_plant.py",
    "openpilot/starpilot/mazda_ti/preflight/world_physics.py",
    "openpilot/starpilot/mazda_ti/preflight/world_runner.py",
  ]
  hashes = {f: hashlib.sha256((starpilot / f).read_bytes()).hexdigest() for f in files}
  for name in ("onnx_parallel_bench.py", "run_bench_v2.py"):
    path = "tools/mazda_ti/" + name
    hashes[path] = hashlib.sha256((companion / path).read_bytes()).hexdigest()
  dirty = {}
  for name, root in (("starpilot", starpilot), ("companion", companion)):
    try:
      git = ["git", "-c", "safe.directory=*", "-C", str(root)]
      paths = files if name == "starpilot" else [p for p in hashes if p.startswith("tools/")]
      # A modified mounted source already proves this tree dirty. Avoid walking an
      # entire host worktree over the container bind mount in the usual editing case.
      diff = subprocess.run([*git, "diff", "--quiet", "HEAD", "--", *paths], timeout=30, capture_output=True)
      if diff.returncode == 1:
        dirty[name] = True
      else:
        diff.check_returncode()
        status = subprocess.run([*git, "status", "--porcelain"], capture_output=True, timeout=30, check=True)
        dirty[name] = bool(status.stdout)
    except (OSError, subprocess.SubprocessError):
      dirty[name] = None
  return {"source_sha256": hashes, "dirty": dirty}


def _detect_git_sha(repo_path: Path) -> str:
  """Read HEAD commit SHA from ``repo_path`` without raising if git is unavailable."""
  try:
    if not repo_path.exists():
      return "unknown"
    proc = subprocess.run(
      ["git", "-c", "safe.directory=*", "-C", str(repo_path), "rev-parse", "HEAD"],
      capture_output=True,
      text=True,
      timeout=3.0,
      check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
      return proc.stdout.strip()
  except Exception:
    pass
  return "unknown"


def build_provenance_meta(
  *,
  model_id: str,
  models: Sequence[str],
  provider: str,
  pruned_control: bool,
  starpilot_sha: str | None = None,
  git_sha: str | None = None,
  timestamp: str | None = None,
  plant_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Build a fail-closed ``_meta`` provenance block compatible with ``onnx_regression_gate.py``."""
  sp_sha = starpilot_sha if starpilot_sha is not None else _detect_git_sha(Path("/starpilot"))
  repo_sha = git_sha if git_sha is not None else _detect_git_sha(Path(__file__).resolve().parents[2])
  ts = timestamp if timestamp is not None else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
  return {
    "schema_version": 1,
    "model": str(model_id),
    "models": [str(m) for m in models],
    "pruned_control": bool(pruned_control),
    "starpilot_sha": str(sp_sha),
    "git_sha": str(repo_sha),
    "provider": str(provider),
    "timestamp": str(ts),
    "scorer": "tools.mazda_ti.run_bench_v2",
    "plant_profile": dict(plant_profile if plant_profile is not None else BENCH_PLANT_PROFILE),
  }


def _extract_required_card_telemetry(card: Any, car: Any, row_metrics: dict[str, Any]) -> dict[str, Any]:
  """Fail-closed extraction of required scorecard & cruise-tap telemetry (zero silent fallbacks)."""
  if not hasattr(card, "ff_opposing_p_on_unwind_ticks") or card.ff_opposing_p_on_unwind_ticks is None:
    raise RuntimeError("DriveScorecard missing required attribute 'ff_opposing_p_on_unwind_ticks'")
  ff_opp = int(card.ff_opposing_p_on_unwind_ticks)
  if ff_opp < 0:
    raise RuntimeError(f"DriveScorecard.ff_opposing_p_on_unwind_ticks must be >= 0, got {ff_opp}")

  if not hasattr(card, "max_abs_ff_hor_on_unwind") or card.max_abs_ff_hor_on_unwind is None:
    raise RuntimeError("DriveScorecard missing required attribute 'max_abs_ff_hor_on_unwind'")
  max_ff = float(card.max_abs_ff_hor_on_unwind)
  if not math.isfinite(max_ff) or max_ff < 0.0:
    raise RuntimeError(f"DriveScorecard.max_abs_ff_hor_on_unwind must be finite >= 0, got {max_ff!r}")

  out: dict[str, Any] = {
    "ff_opposing_p_on_unwind_ticks": ff_opp,
    "max_abs_ff_hor_on_unwind": round(max_ff, 4),
  }
  if "n_set_plus_taps" not in row_metrics or "n_set_minus_taps" not in row_metrics:
    if not hasattr(car, "can_tap_events") or car.can_tap_events is None:
      raise RuntimeError("Virtual car missing required attribute 'can_tap_events'")
    taps = list(car.can_tap_events)
    if "n_set_plus_taps" not in row_metrics:
      out["n_set_plus_taps"] = sum(
        1 for ev in taps
        if (int(ev[1]) if isinstance(ev, (tuple, list)) else int(getattr(ev, "direction", getattr(ev, "dir", 0)))) > 0
      )
    if "n_set_minus_taps" not in row_metrics:
      out["n_set_minus_taps"] = sum(
        1 for ev in taps
        if (int(ev[1]) if isinstance(ev, (tuple, list)) else int(getattr(ev, "direction", getattr(ev, "dir", 0)))) < 0
      )
  return out


def _init_runtime_env() -> dict[str, Any]:
  """Lazily wire StarPilot + MuJoCo EGL + ONNX Runtime inside a worker process."""
  os.environ.setdefault("MUJOCO_GL", "egl")
  os.environ.setdefault("OPENPILOT_PARAMS_LIB", "/tmp/preflight_build/libparams_c.so")

  for _mname in ("zstandard", "cffi"):
    if _mname not in sys.modules:
      _m = types.ModuleType(_mname)
      if _mname == "cffi":
        _m.FFI = lambda: None  # type: ignore[attr-defined]
      sys.modules[_mname] = _m
  if "setproctitle" not in sys.modules:
    _sp = types.ModuleType("setproctitle")
    _sp.getproctitle = lambda: "onnx_p3"  # type: ignore[attr-defined]
    _sp.setproctitle = lambda _x: None  # type: ignore[attr-defined]
    sys.modules["setproctitle"] = _sp

  _this_dir = str(Path(__file__).resolve().parent)
  for _p in reversed([
    _this_dir,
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

  # Ensure `tools.mazda_sim` (from wt or /sim) coexists cleanly if `tools` was
  # already imported from /work via `python3 -m tools.mazda_ti.onnx_parallel_bench`.
  _tools_mod = sys.modules.get("tools")
  if _tools_mod is not None and hasattr(_tools_mod, "__path__"):
    for _tp in ("/data/sim-fidelity-20261129/wt/tools", "/sim/tools"):
      if os.path.isdir(_tp) and _tp not in _tools_mod.__path__:
        _tools_mod.__path__.append(_tp)

  import sitecustomize  # noqa: F401
  import numpy as np
  import onnxruntime as ort
  import starpilot_onnx_net as son
  from openpilot.common.params import Params
  from openpilot.selfdrive.controls.lib import latcontrol_torque as lac_mod
  from openpilot.starpilot.mazda_ti.preflight.facsimile_vision import (
    _load_library_road,
    facsimile_road_to_track,
  )
  from openpilot.starpilot.mazda_ti.preflight.world_runner import VirtualCX5World
  # Always resolve the committed in-repo vendored scorer (`tools/mazda_ti/run_bench_v2.py`)
  try:
    from tools.mazda_ti.run_bench_v2 import (
      BENCH_DIR,
      DAY_STRETCHES,
      MANIFEST_PATH,
      SQLITE_PATH,
      StarPilotFacsimileVisionProvider,
      _compute_drive_metrics,
    )
  except ImportError:
    from run_bench_v2 import (  # type: ignore[no-redef]
      BENCH_DIR,
      DAY_STRETCHES,
      MANIFEST_PATH,
      SQLITE_PATH,
      StarPilotFacsimileVisionProvider,
      _compute_drive_metrics,
    )

  return {
    "np": np,
    "ort": ort,
    "son": son,
    "Params": Params,
    "lac_mod": lac_mod,
    "_load_library_road": _load_library_road,
    "facsimile_road_to_track": facsimile_road_to_track,
    "VirtualCX5World": VirtualCX5World,
    "BENCH_DIR": BENCH_DIR,
    "DAY_STRETCHES": DAY_STRETCHES,
    "MANIFEST_PATH": MANIFEST_PATH,
    "SQLITE_PATH": SQLITE_PATH,
    "StarPilotFacsimileVisionProvider": StarPilotFacsimileVisionProvider,
    "_compute_drive_metrics": _compute_drive_metrics,
  }


def _configure_ort(default_provider: str, threads: int, rt: dict[str, Any] | None = None) -> None:
  if rt is None:
    rt = _init_runtime_env()
  ort = rt["ort"]
  son = rt["son"]

  def _make_sess(onnx_path: Path, provider: str = default_provider):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    avail = ort.get_available_providers()
    if provider == "cuda" and "CUDAExecutionProvider" in avail:
      provs: list[Any] = [
        ("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
        "CPUExecutionProvider",
      ]
    else:
      if provider == "cuda":
        raise RuntimeError("CUDAExecutionProvider unavailable; select --provider cpu for CPU execution")
      provs = ["CPUExecutionProvider"]
    if rt.get("basic_graph_opt"):
      opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=provs)
    expected = "CUDAExecutionProvider" if provider == "cuda" else "CPUExecutionProvider"
    if sess.get_providers()[0] != expected:
      raise RuntimeError(f"ORT loaded {sess.get_providers()} with {expected} requested")
    sess.disable_fallback()
    return sess, sess.get_providers()[0]

  son._make_ort_session = _make_sess


def _load_model(model_id: str, provider: str, threads: int, rt: dict[str, Any] | None = None) -> Any:
  if rt is None:
    rt = _init_runtime_env()
  _configure_ort(provider, threads, rt=rt)
  son = rt["son"]
  manifest = json.loads(rt["MANIFEST_PATH"].read_text())["models"]
  entry = manifest[model_id]
  mdir = rt["BENCH_DIR"] / "onnx_cache" / model_id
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
    mdir,
    sha256=sha,
    policy_sha256=pol_sha,
    provider=provider,
  )
  return son.StarPilotOnnxNet(bundle)


def run_stretch(
  net: Any,
  road: Any,
  track: Any,
  s0: float,
  stretch_spec: dict[str, Any],
  cfg: dict[str, Any],
  provider: str,
  threads: int,
  *,
  rt: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Run one closed-loop ONNX + MuJoCo stretch with exact Phase2/Phase3 physics."""
  if rt is None:
    rt = _init_runtime_env()
  np = rt["np"]
  Params = rt["Params"]
  lac_mod = rt["lac_mod"]
  VirtualCX5World = rt["VirtualCX5World"]
  StarPilotFacsimileVisionProvider = rt["StarPilotFacsimileVisionProvider"]
  _compute_drive_metrics = rt["_compute_drive_metrics"]

  t0 = time.perf_counter()
  net.reset()
  init_mph = float(np.median(track.speed_limit_mph[:min(25, len(track.speed_limit_mph))]))
  init_mph = float(max(22.0, min(80.0, round(init_mph))))
  if cfg.get("scenario") == "lead_restart":
    init_mph = 25.0  # signed-stop preflight approach
  init_v_ms = init_mph * 0.44704

  vision = StarPilotFacsimileVisionProvider(
    road,
    net=net,
    lighting=stretch_spec["lighting"],
    provider=provider,
    threads=threads,
    s_offset=s0,
    align_to_lane_center=True,
  )
  try:
    avail_lead_m = max(0.0, s0 - float(road.s[0]) - 2.0)
    n_warm = int(min(100, max(20, avail_lead_m / max(init_v_ms * 0.05, 0.5))))
    vision.warmup(0.0, n_frames=n_warm, v_ego_ms=init_v_ms, lat_delay_s=0.55)

    diag_log: dict[str, list[float]] = {
      "friction_relay": [],
      "breaker_boost": [],
      "a_ego": [],
      "lane_width_m": [],
    }
    cc = CornerComfortAccumulator(dt=0.01)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
      params = Params(tmpdir)
      empty_mem = track.to_curve_memory(npass=0)
      pruned_ctrl = bool(cfg.get("pruned_control", True))
      pruned_cfg = None
      if pruned_ctrl and cfg.get("pruned_config"):
        from openpilot.selfdrive.controls.lib.mazda_ti_pruned_control import PrunedControlConfig
        pruned_cfg = PrunedControlConfig(**dict(cfg["pruned_config"]))
      sp_preview = bool(cfg.get("upstream_spatial_preview", False))
      sp_cfg = None
      if sp_preview and cfg.get("spatial_preview_config"):
        from openpilot.selfdrive.controls.lib.spatial_preview import SpatialPreviewConfig
        sp_cfg = SpatialPreviewConfig(**dict(cfg["spatial_preview_config"]))
      init_learned_plant = None
      if cfg.get("init_lr") is not None:
        al, ar = cfg["init_lr"]
        init_learned_plant = {
          "alpha_ti_left": float(al),
          "alpha_ti_right": float(ar),
          "alpha_stock_left": float(al),
          "alpha_stock_right": float(ar),
          "qual_s": 60.0,
          "stock_qual_s": 60.0,
        }

      forbidden_patch_keys = [
        k for k in ("wire_fb", "plant_offset", "unwind_kd", "delay_horizon")
        if bool(cfg.get(k, False))
      ]
      if forbidden_patch_keys:
        raise ValueError(
          f"Controller monkey-patching keys {forbidden_patch_keys} are banned in onnx_parallel_bench.py; "
          "benchmarks must execute the unmodified production controller."
        )

      scenario = cfg.get("scenario", "matrix")
      actions = []
      target_lane = None
      corridor_min = math.inf
      destination_clearance = None
      if scenario != "matrix":
        from openpilot.starpilot.mazda_ti.preflight.world_runner import DriverAction
        if scenario == "lane_change":
          from openpilot.starpilot.mazda_ti.lane_drift import CAR_HALF_WIDTH
          actions = [DriverAction(kind="lane_change", t_start=3.5, t_end=12.6, value="left", param=0.6)]
        elif scenario == "lead_restart":
          actions = [DriverAction(at_t=0., kind="lead_car", duration_s=8., value=f"v0={init_mph},v1=0,d=12"),
                     DriverAction(at_t=8., kind="lead_car", duration_s=12., value="v0=0,v1=0,d=4"),
                     DriverAction(at_t=20., kind="lead_car", duration_s=10., value=f"v0=0,v1={init_mph},d=15"),
                     DriverAction(at_t=21., kind="resume")]
          stopped, moving, resume = actions[1:]
      bias = 0.0
      if scenario == "alignment":
        from openpilot.starpilot.mazda_ti.preflight.real_plant import A_BIAS_TEST_CAR
        bias = A_BIAS_TEST_CAR
      world = VirtualCX5World(
        track,
        params,
        memory=empty_mem,
        init_speed_mph=init_mph,
        slc_enabled=False,
        curve_enabled=True,
        e2e_enabled=scenario == "lead_restart",
        aol=False,
        vision_provider=vision,
        steer_kp=0.45,
        rack_tau_s=None if cfg.get("plant_preset") == "calibrated" else BENCH_PLANT_PROFILE["rack_tau_s"],
        steer_delay_s=0.15,
        rack_stiction_counts=65.0,
        sas_noise_deg=0.05,
        sas_quantize=True,
        left_gain=0.96,
        right_gain=0.88,
        align_bias_la=bias, init_lat_accel_offset=bias if scenario == "alignment" else None, seed=cfg.get("seed", 0),
        bank_assist_frac=0.80,
        steer_ratio_true=19.4,
        angle_offset_deg_true=0.0,
        init_steer_ratio=19.4,
        init_angle_offset_deg=0.0,
        init_learned_plant=init_learned_plant,
        pruned_control=pruned_ctrl,
        pruned_config=pruned_cfg,
        upstream_spatial_preview=sp_preview,
        spatial_preview_config=sp_cfg,
      )

      # Strictly read-only telemetry observer (zero monkey-patching of production controller or CarController!)
      counts = dict(curve_ticks=0, reversal_ticks=0, signaled_lc_ticks=0, lead_stop_ticks=0, restart_ticks=0,
                    matching_offset_ticks=0)
      def _observe_tick(row: dict[str, Any]) -> None:
        nonlocal target_lane, corridor_min, destination_clearance
        cc.add(row)
        if abs(row["road_k"]) >= 0.0015:  # run_bench_v2 mid-corner mask
          counts["curve_ticks"] += 1
          counts["reversal_ticks"] += getattr(world.latcontrol.pruned_controller, "_reversal_s", 0.) > 0.
        if scenario == "lane_change":
          counts["signaled_lc_ticks"] += bool(row["in_lane_change"] and (row["left_blinker"] or row["right_blinker"]))
          y, width = row["y_err"], row["lane_width_m"]
          half_space = width / 2 - CAR_HALF_WIDTH
          if target_lane is None and row["in_lane_change"] and row["y_target"] < 0:
            target_lane = row["y_target"]  # committed destination of this leftward maneuver
          if target_lane is None:
            clearance = half_space - abs(y)
          else:
            destination_clearance = half_space - abs(y - target_lane)
            if row["in_lane_change"] or row["t_s"] < actions[0].at_t + actions[0].duration_s:
              clearance = min(half_space + y - target_lane, half_space - y)
            else:
              clearance = destination_clearance
          corridor_min = min(corridor_min, clearance)
        elif scenario == "lead_restart":
          # Count an actual stopped ego behind the held lead, followed by rolling
          # ego during the scripted moving-lead interval, after the resume request.
          now = row["t_s"]
          counts["lead_stop_ticks"] += bool(stopped.at_t <= now < moving.at_t and row["lead_present"]
                                           and row["cruise_standstill"] and row["standstill"])
          counts["restart_ticks"] += bool(counts["lead_stop_ticks"] and resume.at_t <= now < moving.at_t + moving.duration_s
                                         and row["lead_present"] and not row["standstill"] and row["v_ego"] > 0)
        elif scenario == "alignment":
          counts["matching_offset_ticks"] += abs(row["lat_accel_offset"] - bias) <= 1e-6
        diag_log["friction_relay"].append(float(row.get("friction_relay", 0.0)))
        diag_log["breaker_boost"].append(float(row.get("breaker_boost", 0.0)))
        diag_log["a_ego"].append(float(world.car.a_ego_ms2))
        diag_log["lane_width_m"].append(float(row.get("lane_width_m", world._last_road.lane_width_m)))

      world.tick_observer = _observe_tick
      max_dur = min(75.0, float(track.length_m) / max(init_v_ms * 0.55, 6.0) + 12.0)
      if scenario == "lead_restart":
        # Include the scripted deceleration, standstill and restart in addition to free travel.
        max_dur = max(max_dur, track.length_m / init_v_ms + sum(action.duration_s for action in actions[:-1]))
      card = world.run(max_duration_s=max_dur, actions=actions)
      wall_s = time.perf_counter() - t0
      m = _compute_drive_metrics(world, card, diag_log, stretch_spec, float(track.length_m), wall_s, dict(vision.timing))
      required = {"lane_change": ("signaled_lc_ticks",), "lead_restart": ("lead_stop_ticks", "restart_ticks"),
                  "alignment": ("matching_offset_ticks",)}
      for exposure in required.get(scenario, ()):
        if not counts[exposure]:
          raise RuntimeError(f"{scenario} missing required exposure {exposure}")
      if scenario == "lane_change":
        if target_lane is None or destination_clearance is None:
          raise RuntimeError("Signaled maneuver never acquired its destination lane")
        # Keep the ordinary single-lane score for audit. Crossing the internal divider is expected.
        m.update(lc_corridor_min_clearance_m=corridor_min, lc_destination_clearance_m=destination_clearance,
                 lc_target_lane_m=target_lane, lc_finished_in_destination=destination_clearance >= 0.)
      m.update(cc.finalize())
      m.update(counts, seed=cfg.get("seed", 0), scenario=scenario, align_bias_la=bias)
      m.update(_extract_required_card_telemetry(card, world.car, m))
      return m
  finally:
    vision.close()


# ---------------------------------------------------------------------------
# Persistent Worker Process & Watchdog-Gated Pool
# ---------------------------------------------------------------------------

def _worker_process_main(worker_id: int, conn: Connection, provider: str, threads: int) -> None:
  """Persistent spawned worker process with single-slot warm ONNX session cache."""
  pid = os.getpid()
  try:
    rt = _init_runtime_env()
    spec_by_id = {s["road_id"]: s for s in rt["DAY_STRETCHES"]}
    road_cache: dict[str, tuple[Any, Any, float, dict[str, Any]]] = {}
    cached_model_id: str | None = None
    cached_net: Any = None

    conn.send({"event": "started", "worker_id": worker_id, "pid": pid})

    while True:
      try:
        msg = conn.recv()
      except EOFError:
        break
      cmd = msg.get("cmd")
      if cmd == "shutdown":
        break
      if cmd != "run":
        continue

      job: BenchJob = msg["job"]
      t0 = time.perf_counter()
      try:
        if cached_model_id != job.model_id:
          if cached_net is not None:
            cached_net = None
            cached_model_id = None
            gc.collect()
          rt['basic_graph_opt'] = job.config.get('basic_graph_opt', False)
          cached_net = _load_model(job.model_id, provider, threads, rt=rt)
          cached_model_id = job.model_id
          conn.send({
            "event": "model_loaded",
            "worker_id": worker_id,
            "pid": pid,
            "model_id": job.model_id,
          })

        if job.road_id not in road_cache:
          spec = spec_by_id[job.road_id]
          road, rec = rt["_load_library_road"](rt["SQLITE_PATH"], job.road_id)
          bounds = rec.get("bounds", [float(road.s[0]), float(road.s[-1])])
          s0 = float(bounds[0])
          track = rt["facsimile_road_to_track"](
            road,
            name=job.road_id,
            s_range=(s0, float(bounds[1])),
            align_to_lane_center=True,
          )
          road_cache[job.road_id] = (road, track, s0, spec)

        road, track, s0, spec = road_cache[job.road_id]
        row = run_stretch(
          cached_net,
          road,
          track,
          s0,
          spec,
          job.config,
          provider,
          threads,
          rt=rt,
        )
        conn.send({
          "event": "result",
          "result": BenchResult(
            job_id=job.job_id,
            model_id=job.model_id,
            config_id=job.config_id,
            road_id=job.road_id,
            road_index=job.road_index,
            row=row,
            worker_id=worker_id,
            worker_pid=pid,
            elapsed_s=time.perf_counter() - t0,
            error=None,
          ),
        })
      except Exception as exc:
        import traceback
        conn.send({
          "event": "result",
          "result": BenchResult(
            job_id=job.job_id,
            model_id=job.model_id,
            config_id=job.config_id,
            road_id=job.road_id,
            road_index=job.road_index,
            row={},
            worker_id=worker_id,
            worker_pid=pid,
            elapsed_s=time.perf_counter() - t0,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
          ),
        })
  finally:
    try:
      conn.close()
    except Exception:
      pass


@dataclass
class _WorkerSlot:
  worker_id: int
  handle: Any
  pid: int = 0
  busy: bool = False
  has_cuda_context: bool = False
  starting_context: bool = False
  loaded_model_id: str | None = None
  current_job: BenchJob | None = None
  terminated: bool = False
  started_at: float = 0.0


class _SubprocessWorkerHandle:
  """Default worker handle backed by a ``spawn`` multiprocessing Process + Pipe."""

  def __init__(self, worker_id: int, provider: str, threads: int, mp_ctx: Any) -> None:
    self.worker_id = worker_id
    parent_conn, child_conn = mp_ctx.Pipe(duplex=True)
    self.conn: Connection = parent_conn
    self.proc = mp_ctx.Process(
      target=_worker_process_main,
      args=(worker_id, child_conn, provider, threads),
      daemon=True,
    )
    self.proc.start()
    child_conn.close()
    self.pid: int = int(self.proc.pid or 0)

  @property
  def wait_object(self) -> Any:
    return self.conn

  def is_alive(self) -> bool:
    return bool(self.proc.is_alive())

  def send_job(self, job: BenchJob) -> None:
    self.conn.send({"cmd": "run", "job": job})

  def poll_events(self) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while self.conn.poll(0.0):
      try:
        events.append(self.conn.recv())
      except EOFError:
        break
    return events

  def shutdown(self, grace_s: float = 2.0) -> None:
    try:
      if self.proc.is_alive():
        try:
          self.conn.send({"cmd": "shutdown"})
        except Exception:
          pass
        self.proc.join(timeout=grace_s)
      if self.proc.is_alive():
        self.proc.terminate()
        self.proc.join(timeout=1.5)
      if self.proc.is_alive():
        self.proc.kill()
        self.proc.join(timeout=1.0)
    finally:
      try:
        self.conn.close()
      except Exception:
        pass


class WatchdogWorkerPool:
  """Watchdog-gated dynamic worker pool with model-affinity scheduling.

  Spawns persistent worker processes lazily up to ``min(max_workers, target)``,
  routes each next job to an idle worker that already holds that ``model_id``
  warm in VRAM, pauses new launches whenever the :class:`GpuWatchdog` reports
  high utilization/temperature/VRAM pressure, and actively terminates idle
  workers when VRAM drops below emergency/low thresholds or temperature exceeds
  the emergency limit.
  """

  def __init__(
    self,
    *,
    max_workers: int,
    provider: str = "cuda",
    threads: int = 2,
    watchdog: GpuWatchdog | None = None,
    worker_factory: Callable[[int], Any] | None = None,
    sleep_fn: Callable[[float], None] | None = None,
    log_fn: Callable[[str], None] | None = None,
    telemetry_interval_s: float = 5.0,
    job_timeout_s: float = 900.,
  ) -> None:
    if not math.isfinite(job_timeout_s) or job_timeout_s <= 0:
      raise ValueError("job timeout must be positive and finite")
    self.job_timeout_s = job_timeout_s
    self.requested_max_workers = max(1, int(max_workers))
    self.provider = str(provider).lower()
    self.threads = max(1, int(threads))
    self.watchdog = watchdog or GpuWatchdog(provider=self.provider)
    self._mp_ctx = mp.get_context("spawn")
    self._worker_factory = worker_factory or (
      lambda wid: _SubprocessWorkerHandle(wid, self.provider, self.threads, self._mp_ctx)
    )
    self._sleep = sleep_fn or time.sleep
    self._log = log_fn or (lambda msg: print(msg, flush=True))
    self.telemetry_interval_s = max(0.5, float(telemetry_interval_s))
    self._next_worker_id = 1
    self.stats: dict[str, int] = {
      "workers_spawned": 0,
      "workers_shed": 0,
      "model_switches": 0,
      "dispatch_pauses": 0,
    }

  def _pick_job_for_worker(self, pending: list[BenchJob], slot: _WorkerSlot, slots: list[_WorkerSlot]) -> BenchJob:
    """Select the best pending job preferring the worker's already-loaded model."""
    if slot.loaded_model_id is not None:
      for i, job in enumerate(pending):
        if job.model_id == slot.loaded_model_id:
          return pending.pop(i)
      self.stats["model_switches"] += 1

    # Fresh worker (or current model finished): choose model with the highest
    # ratio of pending jobs per currently assigned worker to avoid model thrashing.
    counts: dict[str, int] = {}
    for job in pending:
      counts[job.model_id] = counts.get(job.model_id, 0) + 1
    assigned: dict[str, int] = {}
    for s in slots:
      m = s.loaded_model_id or (s.current_job.model_id if s.current_job is not None else None)
      if m is not None:
        assigned[m] = assigned.get(m, 0) + 1

    best_model = max(
      counts.keys(),
      key=lambda m: (counts[m] / float(assigned.get(m, 0) + 1), counts[m]),
    )
    for i, job in enumerate(pending):
      if job.model_id == best_model:
        return pending.pop(i)
    return pending.pop(0)

  def _spawn_slot(self) -> _WorkerSlot:
    wid = self._next_worker_id
    self._next_worker_id += 1
    handle = self._worker_factory(wid)
    self.stats["workers_spawned"] += 1
    return _WorkerSlot(worker_id=wid, handle=handle, pid=int(getattr(handle, "pid", 0)))

  def _shed_idle_workers(self, slots: list[_WorkerSlot], keep_total: int, reason: str) -> int:
    """Terminate idle workers so live pool size drops to ``keep_total``."""
    shed_count = 0
    # Prefer shedding idle workers whose model has the fewest remaining jobs (or newest first)
    while len(slots) > max(0, keep_total):
      idle_indices = [i for i, s in enumerate(slots) if not s.busy]
      if not idle_indices:
        break
      idx = idle_indices[-1]
      victim = slots.pop(idx)
      victim.terminated = True
      victim.handle.shutdown()
      shed_count += 1
      self.stats["workers_shed"] += 1
      self._log(
        f"[watchdog] Shed idle worker #{victim.worker_id} (pid={victim.pid}, model={victim.loaded_model_id}) "
        f"due to {reason}; pool={len(slots)}"
      )
    return shed_count

  def _drain_events(self, slots: list[_WorkerSlot], results: list[BenchResult]) -> int:
    completed_now = 0
    dead_indices: list[int] = []
    for idx, slot in enumerate(slots):
      failed_job = False
      for ev in slot.handle.poll_events():
        etype = ev.get("event")
        if etype == "started":
          slot.pid = int(ev.get("pid", slot.pid))
        elif etype == "model_loaded":
          slot.pid = int(ev.get("pid", slot.pid))
          slot.loaded_model_id = str(ev.get("model_id"))
          slot.has_cuda_context = True
          slot.starting_context = False
        elif etype == "result":
          res: BenchResult = ev["result"]
          results.append(res)
          slot.busy = False
          slot.current_job = None
          if res.error is None:
            slot.has_cuda_context = True
            slot.starting_context = False
          completed_now += 1
          row = res.row
          if res.error is not None:
            # A CUDA error can poison every subsequent session in this process.
            failed_job = True
            self._log(f"[{res.model_id}:{res.config_id:14s} | {res.road_id}] ERROR: {res.error.splitlines()[0]}")
          else:
            self._log(
              f"[{res.model_id}:{res.config_id:14s} | {res.road_id}] "
              f"ok={row.get('completed')} clr={row.get('min_clearance_m')} "
              f"strSD={row.get('straight_y_sd_m')} strSR={row.get('straight_steer_rate_rms')} "
              f"midSD={row.get('mid_corner_y_sd_m')} exIn={row.get('exit_inside_max_m')} "
              f"exBnc={row.get('exit_bounce_max_m')} (w{res.worker_id}, {res.elapsed_s:.1f}s)"
            )
      elapsed = time.monotonic() - slot.started_at
      timed_out = slot.busy and elapsed >= self.job_timeout_s
      if (failed_job or timed_out or not slot.handle.is_alive()) and not slot.terminated:
        if slot.busy and slot.current_job is not None:
          job = slot.current_job
          results.append(BenchResult(
            job_id=job.job_id,
            model_id=job.model_id,
            config_id=job.config_id,
            road_id=job.road_id,
            road_index=job.road_index,
            row={},
            worker_id=slot.worker_id,
            worker_pid=slot.pid,
            elapsed_s=elapsed,
            error=f"Job timed out after {elapsed:.1f}s" if timed_out else f"Worker #{slot.worker_id} (pid={slot.pid}) exited unexpectedly",
          ))
          completed_now += 1
        dead_indices.append(idx)

    for idx in reversed(dead_indices):
      dead = slots.pop(idx)
      dead.terminated = True
      dead.handle.shutdown()
    return completed_now

  def run(self, jobs: Sequence[BenchJob]) -> list[BenchResult]:
    pending: list[BenchJob] = list(jobs)
    if not pending:
      return []

    initial_budget = self.watchdog.initial_worker_budget(self.requested_max_workers)
    effective_max = min(self.requested_max_workers, len(pending))
    if self.watchdog.last_snapshot is not None and self.watchdog.last_snapshot.available:
      snap = self.watchdog.last_snapshot
      self._log(
        f"[watchdog] Init gpu='{snap.gpu_name}' total={int(round(snap.total_vram_mb))}MB "
        f"free={int(round(snap.free_vram_mb))}MB used={int(round(snap.used_vram_mb))}MB "
        f"util={int(round(snap.gpu_util_pct))}% temp={int(round(snap.gpu_temp_c))}C "
        f"ext_vram={int(round(snap.external_vram_mb))}MB -> initial_budget={initial_budget}/{self.requested_max_workers}"
      )
    elif self.watchdog.enabled:
      self._log(f"[watchdog] nvidia-smi unavailable; using conservative fallback budget={initial_budget}/{self.requested_max_workers}")

    slots: list[_WorkerSlot] = []
    results: list[BenchResult] = []
    last_telemetry_ts = 0.0
    last_reason = ""

    try:
      while pending or any(s.busy for s in slots):
        self._drain_events(slots, results)

        active_w = sum(1 for s in slots if s.busy)
        ready_w = sum(1 for s in slots if s.has_cuda_context)
        starting_w = sum(1 for s in slots if s.starting_context and not s.has_cuda_context)
        own_pids = [s.pid for s in slots if s.pid > 0]

        decision = self.watchdog.evaluate(
          effective_max,
          active_workers=active_w,
          ready_workers=ready_w,
          starting_workers=starting_w,
          own_pids=own_pids,
        )

        now = time.monotonic()
        if (now - last_telemetry_ts) >= self.telemetry_interval_s or decision.reason != last_reason:
          self._log(self.watchdog.format_telemetry(active_w, effective_max, decision, live_workers=len(slots)))
          last_telemetry_ts = now
          last_reason = decision.reason

        if decision.shed_idle_workers:
          self._shed_idle_workers(slots, decision.shed_target_workers, decision.reason)

        # Dispatch jobs while watchdog approves and pending work exists.
        dispatched_any = False
        while pending and decision.allow_dispatch and active_w < decision.target_workers:
          idle_slots = [s for s in slots if not s.busy]
          if idle_slots:
            # Prefer an idle worker whose loaded model matches any pending job
            pending_models = {j.model_id for j in pending}
            matched = [s for s in idle_slots if s.loaded_model_id in pending_models]
            slot = matched[0] if matched else idle_slots[0]
          elif len(slots) < decision.target_workers:
            slot = self._spawn_slot()
            slots.append(slot)
          else:
            break

          job = self._pick_job_for_worker(pending, slot, slots)
          slot.busy = True
          slot.current_job = job
          slot.started_at = time.monotonic()
          if not slot.has_cuda_context:
            slot.starting_context = True
          slot.handle.send_job(job)
          dispatched_any = True

          # Re-evaluate headroom before launching another concurrent job
          active_w = sum(1 for s in slots if s.busy)
          ready_w = sum(1 for s in slots if s.has_cuda_context)
          starting_w = sum(1 for s in slots if s.starting_context and not s.has_cuda_context)
          own_pids = [s.pid for s in slots if s.pid > 0]
          if pending and active_w < decision.target_workers:
            decision = self.watchdog.evaluate(
              effective_max,
              active_workers=active_w,
              ready_workers=ready_w,
              starting_workers=starting_w,
              own_pids=own_pids,
            )

        if not pending and not any(s.busy for s in slots):
          break

        # Wait efficiently for either a worker event or the next watchdog poll tick.
        wait_timeout = (
          max(0.05, decision.wait_s)
          if (pending and not decision.allow_dispatch and not dispatched_any)
          else max(0.05, float(self.watchdog.config.poll_interval_s))
        )
        if pending and not decision.allow_dispatch and not dispatched_any:
          self.stats["dispatch_pauses"] += 1

        wait_objs = [s.handle.wait_object for s in slots if getattr(s.handle, "wait_object", None) is not None]
        if wait_objs:
          try:
            mp_wait(wait_objs, timeout=wait_timeout)
          except Exception:
            self._sleep(wait_timeout)
        else:
          self._sleep(wait_timeout)
    finally:
      for slot in slots:
        slot.terminated = True
        slot.handle.shutdown()

    return results


# ---------------------------------------------------------------------------
# CLI & High-Level Entry Point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(
    description="Multi-worker real-ONNX CUDA benchmark runner with live GPU watchdog.",
  )
  ap.add_argument("--model", default=None, help="Single model ID (backward compatible, e.g. vfof223).")
  ap.add_argument(
    "--models",
    default=None,
    help="Comma-separated list of model IDs to run in one shared watchdog-managed pool (e.g. vfof223,fof223,tsf).",
  )
  ap.add_argument("--provider", default="cuda", choices=("cuda", "cpu"))
  ap.add_argument("--job-timeout-s", type=float, default=900., help="Deadline per dispatched job, including model loading.")
  ap.add_argument("--basic-graph-opt", action="store_true", help="Explicitly select ORT basic graph optimization.")
  ap.add_argument("--plant-preset", choices=("benchmark", "calibrated"), default="benchmark")
  ap.add_argument("--scenario-suite", choices=("matrix", "qualification"), default="matrix")
  ap.add_argument("--seeds", type=int, default=1, help="Run consecutive simulator seeds starting at zero.")
  ap.add_argument("--threads", type=int, default=2, help="ORT intra-op threads per worker.")
  ap.add_argument(
    "--max-workers",
    "--workers",
    dest="max_workers",
    type=int,
    default=None,
    help="Maximum parallel worker processes (default: 6 on cuda, 4 on cpu).",
  )
  ap.add_argument("--only-live", action="store_true", help="Run PHASE2B_COLD + PHASE2B_WARM configs.")
  ap.add_argument(
    "--configs",
    default=None,
    help="Optional comma-separated subset of config IDs (e.g. PHASE2B_COLD or PHASE2B_WARM).",
  )
  ap.add_argument(
    "--roads",
    default=None,
    help="Optional comma-separated subset of road IDs (defaults to SELECTED_ROAD_IDS).",
  )
  ap.add_argument("--out-dir", default="/out", help="Output directory (default: /out).")
  ap.add_argument("--out-name", default=None, help="Output filename for single-model runs (or stem for multi-model).")
  ap.add_argument("--out-prefix", default=None, help="Output filename prefix (<out-prefix><model>.json).")
  ap.add_argument(
    "--pruned-control",
    dest="pruned_control",
    action="store_true",
    default=True,
    help="Enable production Tier B2+B3 MazdaTiPrunedController in VirtualCX5World (default: enabled).",
  )
  ap.add_argument(
    "--legacy-control",
    dest="pruned_control",
    action="store_false",
    help="Opt in to legacy non-pruned LatControlTorque instead of production MazdaTiPrunedController.",
  )
  ap.add_argument("--pruned-config-json", default=None, help="Optional JSON dict of PrunedControlConfig field overrides.")
  ap.add_argument("--upstream-spatial-preview", action="store_true", help="Enable Tier C1 20 Hz upstream spatial preview.")
  ap.add_argument("--spatial-preview-config-json", default=None, help="Optional JSON dict of SpatialPreviewConfig overrides.")

  # GPU watchdog threshold overrides
  wg = ap.add_argument_group("GPU Watchdog Thresholds")
  wg.add_argument("--min-free-vram-mb", type=int, default=4096)
  wg.add_argument("--emergency-free-vram-mb", type=int, default=2048)
  wg.add_argument("--vram-per-worker-mb", type=int, default=1800)
  wg.add_argument("--max-gpu-util", type=float, default=88.0)
  wg.add_argument("--max-gpu-temp", type=float, default=82.0)
  wg.add_argument("--emergency-gpu-temp", type=float, default=86.0)
  wg.add_argument("--external-vram-backoff-mb", type=int, default=2048)
  wg.add_argument("--cool-pause-s", type=float, default=3.0)
  wg.add_argument("--watchdog-poll-s", type=float, default=1.0)
  wg.add_argument("--gpu-index", type=int, default=0)
  return ap


def parse_models_arg(model: str | None, models: str | None) -> list[str]:
  raw: list[str] = []
  if models:
    raw.extend([m.strip() for m in models.split(",") if m.strip()])
  if model:
    m = model.strip()
    if m and m not in raw:
      raw.append(m)
  if not raw:
    raise ValueError("Provide either --model <id> or --models <id1,id2,...>.")
  return raw


def parse_road_ids(roads: str | None) -> list[str]:
  if not roads:
    return list(SELECTED_ROAD_IDS)
  selected = [r.strip() for r in roads.split(",") if r.strip()]
  if not selected:
    return list(SELECTED_ROAD_IDS)
  return selected


def select_configs(only_live: bool, config_filter: str | None = None) -> list[dict[str, Any]]:
  base = list(LIVE_CONFIGS if only_live else PHASE3_CONFIGS)
  if not config_filter:
    return base
  wanted = {c.strip() for c in config_filter.split(",") if c.strip()}
  filtered = [c for c in base if c["id"] in wanted]
  if not filtered:
    # Also search across the union of both config sets
    both = {c["id"]: c for c in [*LIVE_CONFIGS, *PHASE3_CONFIGS]}
    filtered = [both[cid] for cid in [x.strip() for x in config_filter.split(",") if x.strip()] if cid in both]
  if not filtered:
    raise ValueError(f"No matching configs found for --configs={config_filter!r}")
  return filtered


def run_benchmark(args: argparse.Namespace) -> dict[str, Path]:
  t_all = time.perf_counter()
  models = parse_models_arg(args.model, args.models)
  road_ids = parse_road_ids(args.roads)
  cfgs = select_configs(bool(args.only_live), args.configs)
  pruned_control = bool(getattr(args, "pruned_control", True))
  pcfg_ov = json.loads(args.pruned_config_json) if getattr(args, "pruned_config_json", None) else None
  cfgs = [
    {
      **c,
      "pruned_control": pruned_control,
      **({"pruned_config": pcfg_ov} if (pruned_control and pcfg_ov) else {}),
    }
    for c in cfgs
  ]
  if bool(getattr(args, "upstream_spatial_preview", False)):
    sp_ov = json.loads(args.spatial_preview_config_json) if getattr(args, "spatial_preview_config_json", None) else None
    cfgs = [{**c, "upstream_spatial_preview": True, **({"spatial_preview_config": sp_ov} if sp_ov else {})} for c in cfgs]

  if args.seeds < 1:
    raise ValueError("--seeds must be positive")
  scenarios = ("lane_change", "lead_restart", "alignment") if args.scenario_suite == "qualification" else ("matrix",)
  cfgs = [{**cfg, "seed": seed, "scenario": scenario, "plant_preset": args.plant_preset,
           "basic_graph_opt": args.basic_graph_opt,
           "id": cfg["id"] + ("_" + scenario if scenario != "matrix" else "") + (f"_s{seed}" if args.seeds > 1 else "")}
          for cfg in cfgs for scenario in scenarios for seed in range(args.seeds)]
  default_workers = 6 if args.provider == "cuda" else 4
  max_workers = int(args.max_workers) if args.max_workers is not None else default_workers
  max_workers = max(1, max_workers)

  wcfg = WatchdogConfig(
    min_free_vram_mb=int(args.min_free_vram_mb),
    emergency_free_vram_mb=int(args.emergency_free_vram_mb),
    vram_per_worker_mb=int(args.vram_per_worker_mb),
    max_gpu_util_pct=float(args.max_gpu_util),
    max_gpu_temp_c=float(args.max_gpu_temp),
    emergency_gpu_temp_c=float(args.emergency_gpu_temp),
    external_vram_backoff_mb=int(args.external_vram_backoff_mb),
    cool_pause_s=float(args.cool_pause_s),
    poll_interval_s=float(args.watchdog_poll_s),
    gpu_index=int(args.gpu_index),
  )
  watchdog = GpuWatchdog(provider=args.provider, config=wcfg)
  jobs = build_jobs(models, cfgs, road_ids)

  print(
    f"[bench] Starting {len(jobs)} jobs: models={models} configs={[c['id'] for c in cfgs]} "
    f"roads={len(road_ids)} provider={args.provider} max_workers={max_workers} threads={args.threads}",
    flush=True,
  )

  pool = WatchdogWorkerPool(
    max_workers=max_workers,
    provider=args.provider,
    threads=int(args.threads),
    watchdog=watchdog, job_timeout_s=args.job_timeout_s,
  )
  companion = Path(__file__).resolve().parents[2]
  sources = source_provenance(Path("/starpilot"), companion)
  tree_status = {name: ("unknown" if dirty is None else "dirty" if dirty else "clean")
                 for name, dirty in sources["dirty"].items()}
  print(f"[bench] working trees: {tree_status}", flush=True)
  results = pool.run(jobs)
  sources_changed = any(hashlib.sha256(((companion if path.startswith("tools/") else Path("/starpilot")) / path)
                                       .read_bytes()).hexdigest() != digest for path, digest in sources["source_sha256"].items())
  assembled = assemble_model_outputs(results, models, cfgs, road_ids)

  out_dir = Path(args.out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  out_paths = resolve_output_paths(
    models,
    out_dir=out_dir,
    out_name=args.out_name,
    out_prefix=args.out_prefix,
  )

  for m in models:
    out_file = out_paths[m]
    meta = build_provenance_meta(
      model_id=m,
      models=models,
      provider=str(args.provider),
      pruned_control=pruned_control,
    )
    meta.update(sources, sources_changed=sources_changed, schema_version=2, plant_preset=args.plant_preset, basic_graph_opt=args.basic_graph_opt,
                scenario_suite=args.scenario_suite, seeds=args.seeds)
    meta["plant_profile"]["rack_tau_s"] = None if args.plant_preset == "calibrated" else BENCH_PLANT_PROFILE["rack_tau_s"]
    meta["job_errors"] = [{"config": r.config_id, "road": r.road_id, "error": r.error.splitlines()[0]}
                          for r in results if r.model_id == m and r.error]
    payload = {**assembled[m], "_meta": meta}
    out_file.write_text(json.dumps(payload, indent=2))
    print(f"[bench] Wrote {m} -> {out_file}", flush=True)

  wall = time.perf_counter() - t_all
  sum_job_s = sum(r.elapsed_s for r in results)
  speedup = (sum_job_s / wall) if wall > 0 else 1.0
  print(
    f"[bench] All {len(results)} jobs done in {wall:.1f}s "
    f"(sum_job_s={sum_job_s:.1f}s, effective_speedup={speedup:.2f}x, stats={pool.stats})",
    flush=True,
  )
  if sources_changed:
    raise RuntimeError("Benchmark sources changed during execution; captured rows are diagnostic only")
  if any(r.error for r in results):
    raise RuntimeError('One or more jobs failed. Completed rows and job errors are in the output files.')
  return out_paths


def main(argv: Sequence[str] | None = None) -> None:
  ap = build_arg_parser()
  args = ap.parse_args(argv)
  run_benchmark(args)


if __name__ == "__main__":
  main()
