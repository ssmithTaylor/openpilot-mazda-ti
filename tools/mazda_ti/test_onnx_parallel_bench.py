"""Unit tests for tools.mazda_ti.onnx_parallel_bench (GPU watchdog & parallel pool)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess
import unittest
from typing import Any

from tools.mazda_ti.onnx_parallel_bench import (
  CornerComfortAccumulator,
  GpuWatchdog,
  LIVE_CONFIGS,
  PHASE3_CONFIGS,
  SELECTED_ROAD_IDS,
  WatchdogConfig,
  WatchdogWorkerPool,
  _configure_ort,
  _extract_required_card_telemetry,
  assemble_model_outputs,
  build_arg_parser,
  build_jobs,
  build_provenance_meta,
  parse_models_arg,
  parse_road_ids,
  resolve_output_paths,
  select_configs,
)
from tools.mazda_ti import onnx_regression_gate as reg_gate


@dataclass
class _FakeCompletedProcess:
  returncode: int
  stdout: str
  stderr: str = ""


class _FakeSmiScript:
  """Programmable mock for subprocess.run(['nvidia-smi', ...])."""

  def __init__(self, states: list[tuple[str, str]]) -> None:
    self.states = list(states)
    self.idx = 0
    self.calls: list[list[str]] = []

  def current(self) -> tuple[str, str]:
    pos = min(self.idx, len(self.states) - 1)
    return self.states[pos]

  def advance(self) -> None:
    if self.idx < len(self.states) - 1:
      self.idx += 1

  def __call__(self, cmd: list[str], **kwargs: Any) -> _FakeCompletedProcess:
    self.calls.append(list(cmd))
    gpu_csv, apps_csv = self.current()
    joined = " ".join(cmd)
    if "--query-gpu=" in joined:
      return _FakeCompletedProcess(0, gpu_csv)
    if "--query-compute-apps=" in joined:
      return _FakeCompletedProcess(0, apps_csv)
    return _FakeCompletedProcess(1, "")


class _FakeClock:
  def __init__(self, t0: float = 100.0) -> None:
    self.t = float(t0)

  def __call__(self) -> float:
    return self.t

  def advance(self, dt: float) -> None:
    self.t += float(dt)


class _FakeWorkerHandle:
  """In-process deterministic worker handle for testing WatchdogWorkerPool."""

  def __init__(
    self,
    worker_id: int,
    *,
    ticks_by_road: dict[str, int] | None = None,
    on_tick: Any = None,
  ) -> None:
    self.worker_id = worker_id
    self.pid = 40000 + worker_id
    self.alive = True
    self.shutdown_called = False
    self.loaded_model: str | None = None
    self.model_loads: list[str] = []
    self._ticks_by_road = ticks_by_road or {}
    self._on_tick = on_tick
    self._pending_events: list[dict[str, Any]] = [
      {"event": "started", "worker_id": worker_id, "pid": self.pid}
    ]
    self._inflight_job: Any = None
    self._ticks_left = 0

  @property
  def wait_object(self) -> Any:
    return None

  def is_alive(self) -> bool:
    return self.alive

  def send_job(self, job: Any) -> None:
    if self.loaded_model != job.model_id:
      self.loaded_model = job.model_id
      self.model_loads.append(job.model_id)
      self._pending_events.append({
        "event": "model_loaded",
        "worker_id": self.worker_id,
        "pid": self.pid,
        "model_id": job.model_id,
      })
    self._inflight_job = job
    self._ticks_left = max(1, int(self._ticks_by_road.get(job.road_id, 1)))

  def poll_events(self) -> list[dict[str, Any]]:
    if self._inflight_job is not None:
      self._ticks_left -= 1
      if self._on_tick is not None:
        self._on_tick(self)
      if self._ticks_left <= 0:
        job = self._inflight_job
        self._inflight_job = None
        from tools.mazda_ti.onnx_parallel_bench import BenchResult
        self._pending_events.append({
          "event": "result",
          "result": BenchResult(
            job_id=job.job_id,
            model_id=job.model_id,
            config_id=job.config_id,
            road_id=job.road_id,
            road_index=job.road_index,
            row={
              "road_id": job.road_id,
              "model_id": job.model_id,
              "config_id": job.config_id,
              "completed": True,
              "min_clearance_m": round(0.45 + 0.01 * job.road_index, 4),
              "straight_y_sd_m": 0.08,
              "straight_steer_rate_rms": 0.6,
              "mid_corner_y_sd_m": 0.05,
              "exit_inside_max_m": 0.10,
              "exit_bounce_max_m": 0.04,
            },
            worker_id=self.worker_id,
            worker_pid=self.pid,
            elapsed_s=0.1,
          ),
        })
    ev = list(self._pending_events)
    self._pending_events.clear()
    return ev

  def shutdown(self, grace_s: float = 2.0) -> None:
    self.shutdown_called = True
    self.alive = False


class TestGpuWatchdog(unittest.TestCase):
  def test_normal_rtx4090_full_concurrency_and_telemetry(self) -> None:
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 22800, 1764, 15, 40\n", ""),
      ("NVIDIA GeForce RTX 4090, 24564, 14200, 10364, 72, 64\n",
       "40001, 2366\n40002, 2366\n40003, 2366\n40004, 2366\n"),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    self.assertEqual(wd.initial_worker_budget(6), 6)

    smi.advance()
    dec = wd.evaluate(
      6,
      active_workers=4,
      ready_workers=4,
      own_pids=[40001, 40002, 40003, 40004],
    )
    self.assertEqual(dec.target_workers, 6)
    self.assertTrue(dec.allow_dispatch)
    self.assertFalse(dec.shed_idle_workers)
    self.assertEqual(dec.reason, "ok")
    assert dec.snapshot is not None
    self.assertAlmostEqual(dec.snapshot.external_vram_mb, 900.0, places=1)
    line = wd.format_telemetry(4, 6, dec)
    self.assertEqual(
      line,
      "[watchdog] active=4/6 free_vram=14200MB util=72% temp=64C ext_vram=900MB",
    )

  def test_heavy_external_compute_vram_triggers_backoff(self) -> None:
    # Free = 11300 MB -> headroom = 11300 - 4096 = 7204 -> floor(7204/1800) = 4
    # External process holds 12000 MB (> 2048) -> backoff caps to max(1, 4 - 1) = 3
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 11300, 13264, 42, 58\n", "99999, 12000\n"),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec = wd.evaluate(6, active_workers=0, ready_workers=0, own_pids=[40001])
    self.assertEqual(dec.target_workers, 3)
    self.assertTrue(dec.allow_dispatch)
    self.assertIn("ext_vram_backoff", dec.reason)
    assert dec.snapshot is not None
    self.assertGreaterEqual(dec.snapshot.external_vram_mb, 12000.0)

  def test_external_wsl2_host_vram_without_compute_apps_triggers_backoff(self) -> None:
    # Host Windows game/LLM eats ~15 GB -> free=9500, used=15064, compute-apps empty
    # allowed_by_free_vram = floor((9500 - 4096) / 1800) = floor(5404 / 1800) = 3
    # ext_vram inferred = 15064 > 2048 -> capped to max(1, 3 - 1) = 2
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 9500, 15064, 35, 55\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    self.assertEqual(wd.initial_worker_budget(6), 2)

  def test_wsl2_baseline_delta_tracks_midrun_host_vram_accurately(self) -> None:
    # Mimics real WSL2 RTX 4090 where compute-apps is empty:
    # 0: idle baseline used=5700 MB
    # 1: 6 workers loaded (~3000 MB total -> used=8700 MB); ext_vram stays ~5700 MB
    # 2: host game launches mid-run (+6000 MB -> used=14700 MB, free=9400 MB); ext_vram jumps to ~11700 MB
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 18400, 5700, 20, 35\n", ""),
      ("NVIDIA GeForce RTX 4090, 24564, 15400, 8700, 42, 38\n", ""),
      ("NVIDIA GeForce RTX 4090, 24564, 9400, 14700, 68, 52\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    self.assertEqual(wd.initial_worker_budget(6), 6)
    assert wd.last_snapshot is not None
    self.assertAlmostEqual(wd.last_snapshot.external_vram_mb, 5700.0, places=1)

    smi.advance()
    dec_running = wd.evaluate(6, active_workers=6, ready_workers=6)
    assert dec_running.snapshot is not None
    self.assertAlmostEqual(dec_running.snapshot.own_vram_mb, 3000.0, places=1)
    self.assertAlmostEqual(dec_running.snapshot.external_vram_mb, 5700.0, places=1)

    smi.advance()
    dec_game = wd.evaluate(6, active_workers=6, ready_workers=6)
    assert dec_game.snapshot is not None
    self.assertAlmostEqual(dec_game.snapshot.external_vram_mb, 11700.0, places=1)
    self.assertIn("ext_vram_backoff", dec_game.reason)

  def test_own_workers_not_double_counted_in_vram_or_external(self) -> None:
    # 4 ready workers using 1600 MB each (6400 MB total), desktop 800 MB -> used=7200, free=17364
    # Headroom = 17364 - 4096 = 13268 -> ready(4) + floor(13268/1800)=11 -> capped to max_workers=6
    smi = _FakeSmiScript([
      (
        "NVIDIA GeForce RTX 4090, 24564, 17364, 7200, 68, 60\n",
        "101, 1600\n102, 1600\n103, 1600\n104, 1600\n",
      ),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec = wd.evaluate(6, active_workers=4, ready_workers=4, own_pids=[101, 102, 103, 104])
    self.assertEqual(dec.target_workers, 6)
    self.assertEqual(dec.reason, "ok")
    assert dec.snapshot is not None
    self.assertAlmostEqual(dec.snapshot.external_vram_mb, 800.0, places=1)
    self.assertAlmostEqual(dec.snapshot.own_vram_mb, 6400.0, places=1)

  def test_starting_workers_reserve_vram_before_allocation(self) -> None:
    # Free=10000, min_free=4096, ext_vram=1000 (<2048) -> headroom=5904 -> 3 workers fit total.
    # With 3 starting workers already launched (not yet in nvidia-smi free), reserved=5400,
    # headroom = 5904 - 5400 = 504 -> allowed = 0 + 3 + 0 = 3 -> active==target stops spawning #4!
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 10000, 1000, 10, 45\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec = wd.evaluate(6, active_workers=3, ready_workers=0, starting_workers=3)
    self.assertEqual(dec.target_workers, 3)
    self.assertFalse(dec.allow_dispatch)

  def test_high_gpu_utilization_pauses_dispatch_and_downscales(self) -> None:
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 16000, 8000, 92, 66\n", "101, 1800\n102, 1800\n103, 1800\n104, 1800\n"),
      ("NVIDIA GeForce RTX 4090, 24564, 16000, 8000, 94, 67\n", "101, 1800\n102, 1800\n103, 1800\n104, 1800\n"),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec1 = wd.evaluate(6, active_workers=4, ready_workers=4, own_pids=[101, 102, 103, 104])
    self.assertFalse(dec1.allow_dispatch)
    self.assertLess(dec1.target_workers, 6)
    self.assertIn("high_util", dec1.reason)
    # Healthy VRAM: do not kill warm idle workers on util spike alone
    self.assertFalse(dec1.shed_idle_workers)

  def test_rolling_utilization_ignores_single_brief_spike(self) -> None:
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 18000, 1200, 60, 55\n", ""),
      ("NVIDIA GeForce RTX 4090, 24564, 18000, 1200, 65, 56\n", ""),
      ("NVIDIA GeForce RTX 4090, 24564, 18000, 1200, 95, 57\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", config=WatchdogConfig(util_window=3), command_runner=smi)
    wd.evaluate(6, active_workers=2, ready_workers=2)
    smi.advance()
    wd.evaluate(6, active_workers=2, ready_workers=2)
    smi.advance()
    # Rolling mean = (60 + 65 + 95) / 3 = 73.3% <= 88%
    dec = wd.evaluate(6, active_workers=2, ready_workers=2)
    self.assertTrue(dec.allow_dispatch)
    self.assertEqual(dec.reason, "ok")

  def test_high_temp_throttles_to_one_and_cool_pauses(self) -> None:
    clock = _FakeClock(100.0)
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 18000, 1500, 65, 84\n", ""),
    ])
    cfg = WatchdogConfig(max_gpu_temp_c=82.0, emergency_gpu_temp_c=86.0, cool_pause_s=3.0)
    wd = GpuWatchdog(provider="cuda", config=cfg, command_runner=smi, clock=clock)

    # First sighting at t=100s with active=0 -> throttles target to 1 and triggers cool-pause
    dec1 = wd.evaluate(6, active_workers=0, ready_workers=2)
    self.assertEqual(dec1.target_workers, 1)
    self.assertFalse(dec1.allow_dispatch)
    self.assertGreaterEqual(dec1.wait_s, 3.0)
    self.assertIn("high_temp", dec1.reason)

    # Still cooling at t=101.5s
    clock.advance(1.5)
    dec2 = wd.evaluate(6, active_workers=0, ready_workers=2)
    self.assertFalse(dec2.allow_dispatch)

    # After 3.0s cool-pause elapsed at t=103.1s -> permits 1 job
    clock.advance(1.6)
    dec3 = wd.evaluate(6, active_workers=0, ready_workers=2)
    self.assertEqual(dec3.target_workers, 1)
    self.assertTrue(dec3.allow_dispatch)

  def test_emergency_temp_pauses_and_sheds_idle_workers(self) -> None:
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 18000, 1500, 75, 88\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec = wd.evaluate(6, active_workers=1, ready_workers=4)
    self.assertFalse(dec.allow_dispatch)
    self.assertTrue(dec.shed_idle_workers)
    self.assertEqual(dec.shed_target_workers, 1)
    self.assertEqual(dec.reason, "emergency_temp")

  def test_emergency_vram_pauses_and_sheds_all_idle_workers(self) -> None:
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 1500, 23064, 55, 62\n", "99999, 16000\n"),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec = wd.evaluate(6, active_workers=1, ready_workers=4, own_pids=[101, 102, 103, 104])
    self.assertFalse(dec.allow_dispatch)
    self.assertTrue(dec.shed_idle_workers)
    self.assertEqual(dec.shed_target_workers, 0)
    self.assertEqual(dec.reason, "emergency_vram")

  def test_soft_low_vram_sheds_excess_idle_workers(self) -> None:
    # Free=3200 MB (below min_free 4096, above emergency 2048) with 4 ready workers
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 3200, 21364, 55, 62\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", command_runner=smi)
    dec = wd.evaluate(6, active_workers=2, ready_workers=4)
    self.assertTrue(dec.shed_idle_workers)
    self.assertLess(dec.shed_target_workers, 4)
    self.assertIn("low_vram", dec.reason)

  def test_cpu_mode_and_missing_nvidia_smi_graceful_fallback(self) -> None:
    def _boom(*args: Any, **kwargs: Any) -> Any:
      raise FileNotFoundError("nvidia-smi not found")

    wd_cpu = GpuWatchdog(provider="cpu", command_runner=_boom)
    self.assertEqual(wd_cpu.initial_worker_budget(6), 6)
    dec_cpu = wd_cpu.evaluate(6, active_workers=2)
    self.assertEqual(dec_cpu.reason, "cpu_mode")
    self.assertTrue(dec_cpu.allow_dispatch)

    wd_missing = GpuWatchdog(provider="cuda", config=WatchdogConfig(fallback_workers=2), command_runner=_boom)
    self.assertEqual(wd_missing.initial_worker_budget(6), 2)
    dec_missing = wd_missing.evaluate(6, active_workers=1)
    self.assertEqual(dec_missing.reason, "smi_unavailable")
    self.assertEqual(dec_missing.target_workers, 2)
    self.assertTrue(dec_missing.allow_dispatch)

    def _timeout(*args: Any, **kwargs: Any) -> Any:
      raise subprocess.TimeoutExpired(cmd=["nvidia-smi"], timeout=3.0)

    wd_timeout = GpuWatchdog(provider="cuda", config=WatchdogConfig(fallback_workers=2), command_runner=_timeout)
    self.assertEqual(wd_timeout.initial_worker_budget(6), 2)


class TestWatchdogWorkerPool(unittest.TestCase):
  def test_emergency_vram_shedding_and_recovery_end_to_end(self) -> None:
    # Sequence of GPU states:
    # 0: healthy (spawns workers)
    # 1: emergency VRAM drop (<2048 MB) -> sheds idle workers & pauses dispatch
    # 2: emergency persists one poll
    # 3: VRAM recovers -> remaining jobs finish cleanly!
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 21000, 1500, 40, 55\n", ""),
      ("NVIDIA GeForce RTX 4090, 24564, 1400, 23164, 50, 58\n", "99999, 18000\n"),
      ("NVIDIA GeForce RTX 4090, 24564, 1500, 23064, 50, 58\n", "99999, 18000\n"),
      ("NVIDIA GeForce RTX 4090, 24564, 19000, 1500, 45, 56\n", ""),
    ])
    cfg = WatchdogConfig(poll_interval_s=0.01, cool_pause_s=0.01)
    wd = GpuWatchdog(provider="cuda", config=cfg, command_runner=smi)

    handles: list[_FakeWorkerHandle] = []
    tick_counter = {"n": 0}

    def _on_tick(_w: _FakeWorkerHandle) -> None:
      tick_counter["n"] += 1
      # Trigger emergency VRAM drop once first batch is underway
      if tick_counter["n"] == 2:
        smi.advance()

    def _sleep(_dt: float) -> None:
      # Each wait cycle advances mock GPU state toward recovery
      smi.advance()

    def _factory(wid: int) -> _FakeWorkerHandle:
      h = _FakeWorkerHandle(
        wid,
        ticks_by_road={"road-0037": 1, "road-0100": 3, "road-0075": 1, "road-0078": 2},
        on_tick=_on_tick,
      )
      handles.append(h)
      return h

    logs: list[str] = []
    pool = WatchdogWorkerPool(
      max_workers=4,
      provider="cuda",
      watchdog=wd,
      worker_factory=_factory,
      sleep_fn=_sleep,
      log_fn=logs.append,
      telemetry_interval_s=0.5,
    )
    jobs = build_jobs(["vfof223"], [LIVE_CONFIGS[0]], ["road-0037", "road-0100", "road-0075", "road-0078", "road-0004", "road-0024"])
    results = pool.run(jobs)

    self.assertEqual(len(results), 6)
    self.assertGreaterEqual(pool.stats["workers_shed"], 1)
    self.assertGreaterEqual(pool.stats["dispatch_pauses"], 1)
    self.assertTrue(any("emergency_vram" in line for line in logs))
    self.assertTrue(all(h.shutdown_called for h in handles))

  def test_failed_job_retires_poisoned_context_and_preserves_completed_rows(self):
    from dataclasses import replace

    class PoisonedWorker(_FakeWorkerHandle):
      def poll_events(self):
        events = super().poll_events()
        for event in events:
          if event["event"] == "result" and event["result"].road_id == "bad":
            event["result"] = replace(event["result"], row={}, error="device failure")
        return events

    pool = WatchdogWorkerPool(max_workers=1, provider="cpu", worker_factory=PoisonedWorker,
                              sleep_fn=lambda _: None, log_fn=lambda _: None)
    jobs = build_jobs(["vfof223"], [{"id": "warm"}], ["first", "bad", "after"])
    outcomes = {r.road_id: r for r in pool.run(jobs)}
    self.assertEqual(outcomes["bad"].error, "device failure")
    self.assertNotEqual(outcomes["bad"].worker_id, outcomes["after"].worker_id)
    self.assertTrue(outcomes["first"].row and outcomes["after"].row)

  def test_timeout_retires_worker_and_keeps_other_results(self):
    from unittest.mock import patch
    clock = _FakeClock()
    pool = WatchdogWorkerPool(max_workers=1, provider="cpu", job_timeout_s=2.,
                              worker_factory=lambda wid: _FakeWorkerHandle(wid, ticks_by_road={"hung": 100}),
                              sleep_fn=clock.advance, log_fn=lambda msg: None)
    roads = ["good", "hung", "later"]
    with patch("tools.mazda_ti.onnx_parallel_bench.time.monotonic", clock):
      results = pool.run(build_jobs(["model"], LIVE_CONFIGS[:1], roads))
    self.assertEqual(len(results), 3)
    self.assertIn("timed out", next(r.error for r in results if r.road_id == "hung"))
    rows = assemble_model_outputs(results, ["model"], LIVE_CONFIGS[:1], roads)["model"]["PHASE2B_COLD"]
    self.assertEqual([r["road_id"] for r in rows], ["good", "later"])

  def test_deterministic_ordering_and_model_affinity_across_3_models(self) -> None:
    # Make later roads finish much faster than earlier roads so completions arrive scrambled!
    ticks_by_road = {
      "road-0037": 6,
      "road-0100": 5,
      "road-0075": 4,
      "road-0078": 3,
      "road-0004": 2,
      "road-0024": 1,
    }
    smi = _FakeSmiScript([
      ("NVIDIA GeForce RTX 4090, 24564, 22000, 1200, 50, 55\n", ""),
    ])
    wd = GpuWatchdog(provider="cuda", config=WatchdogConfig(poll_interval_s=0.01), command_runner=smi)
    handles: list[_FakeWorkerHandle] = []

    def _factory(wid: int) -> _FakeWorkerHandle:
      h = _FakeWorkerHandle(wid, ticks_by_road=ticks_by_road)
      handles.append(h)
      return h

    pool = WatchdogWorkerPool(
      max_workers=6,
      provider="cuda",
      watchdog=wd,
      worker_factory=_factory,
      sleep_fn=lambda _dt: None,
      log_fn=lambda _msg: None,
    )
    models = ["vfof223", "fof223", "tsf"]
    jobs = build_jobs(models, LIVE_CONFIGS, SELECTED_ROAD_IDS)
    self.assertEqual(len(jobs), 36)

    results = pool.run(jobs)
    self.assertEqual(len(results), 36)

    # Verify completions were genuinely out-of-order, yet assembled outputs are strictly deterministic
    completion_road_ids = [r.road_id for r in results[:6]]
    self.assertNotEqual(completion_road_ids, SELECTED_ROAD_IDS)

    assembled = assemble_model_outputs(results, models, LIVE_CONFIGS, SELECTED_ROAD_IDS)
    self.assertEqual(list(assembled.keys()), models)
    for m in models:
      self.assertEqual(list(assembled[m].keys()), ["PHASE2B_COLD", "PHASE2B_WARM"])
      for cid in ("PHASE2B_COLD", "PHASE2B_WARM"):
        rows = assembled[m][cid]
        self.assertEqual([r["road_id"] for r in rows], SELECTED_ROAD_IDS)
        self.assertTrue(all(r["model_id"] == m and r["config_id"] == cid for r in rows))

    # Model-affinity scheduling: 6 workers for 3 models -> almost zero model switches!
    self.assertLessEqual(pool.stats["model_switches"], 3)
    self.assertEqual(len(handles), 6)


class TestCliAndHelpers(unittest.TestCase):
  def test_cli_flags_and_output_paths(self) -> None:
    ap = build_arg_parser()
    # Backward-compatible single-model invocation
    args1 = ap.parse_args([
      "--model", "vfof223",
      "--provider", "cuda",
      "--only-live",
      "--out-name", "tiera_h60_onnx_vfof223.json",
    ])
    models1 = parse_models_arg(args1.model, args1.models)
    self.assertEqual(models1, ["vfof223"])
    paths1 = resolve_output_paths(models1, out_dir=Path("/out"), out_name=args1.out_name, out_prefix=args1.out_prefix)
    self.assertEqual(paths1["vfof223"], Path("/out/tiera_h60_onnx_vfof223.json"))
    self.assertEqual([c["id"] for c in select_configs(args1.only_live)], ["PHASE2B_COLD", "PHASE2B_WARM"])

    # Multi-model parallel invocation with --workers alias and --out-prefix
    args2 = ap.parse_args([
      "--models", "vfof223,fof223,tsf",
      "--workers", "4",
      "--only-live",
      "--out-prefix", "tiera_h60_onnx_",
      "--roads", "road-0037,road-0100",
      "--min-free-vram-mb", "4096",
      "--max-gpu-util", "88",
      "--max-gpu-temp", "82",
    ])
    models2 = parse_models_arg(args2.model, args2.models)
    self.assertEqual(models2, ["vfof223", "fof223", "tsf"])
    self.assertEqual(args2.max_workers, 4)
    self.assertEqual(parse_road_ids(args2.roads), ["road-0037", "road-0100"])
    paths2 = resolve_output_paths(models2, out_dir=Path("/out"), out_name=args2.out_name, out_prefix=args2.out_prefix)
    self.assertEqual(paths2["vfof223"], Path("/out/tiera_h60_onnx_vfof223.json"))
    self.assertEqual(paths2["fof223"], Path("/out/tiera_h60_onnx_fof223.json"))
    self.assertEqual(paths2["tsf"], Path("/out/tiera_h60_onnx_tsf.json"))
    self.assertEqual([c["id"] for c in select_configs(False)], [c["id"] for c in PHASE3_CONFIGS])

  def test_corner_comfort_accumulator(self) -> None:
    cc = CornerComfortAccumulator(dt=0.01)
    # Inactive ticks reset state cleanly
    cc.add({"lat_active": False, "steering_pressed": False, "v_ego": 20.0, "road_k": 0.002, "y_err": 0.1})
    # Ramp into a right curve (road_la > 0.7) then exit to straight (road_la < 0.45)
    for i in range(40):
      road_k = 0.0005 + 0.0001 * i  # v=20 -> road_la ramps 0.2 -> 1.8 m/s^2
      cc.add({"lat_active": True, "steering_pressed": False, "v_ego": 20.0, "road_k": road_k, "y_err": -0.12})
    for _ in range(30):
      cc.add({"lat_active": True, "steering_pressed": False, "v_ego": 20.0, "road_k": 0.0002, "y_err": 0.18})
    out = cc.finalize()
    self.assertAlmostEqual(out["entry_outside_max_m"], 0.12, places=4)
    self.assertAlmostEqual(out["exit_inside_max_m"], 0.18, places=4)
    self.assertAlmostEqual(out["exit_bounce_max_m"], 0.0, places=4)

  def test_pruned_control_default_true_and_legacy_opt_in(self) -> None:
    ap = build_arg_parser()
    args_default = ap.parse_args(["--model", "vfof223"])
    self.assertTrue(args_default.pruned_control)

    args_explicit = ap.parse_args(["--model", "vfof223", "--pruned-control"])
    self.assertTrue(args_explicit.pruned_control)

    args_legacy = ap.parse_args(["--model", "vfof223", "--legacy-control"])
    self.assertFalse(args_legacy.pruned_control)

    for cfg in LIVE_CONFIGS:
      self.assertTrue(cfg["pruned_control"])

  def test_extract_required_card_telemetry_fails_closed(self) -> None:
    class _CardOk:
      ff_opposing_p_on_unwind_ticks = 2
      max_abs_ff_hor_on_unwind = 0.031415

    class _CarOk:
      can_tap_events = [(1.0, 1), (2.0, -1), (3.0, -1)]

    got = _extract_required_card_telemetry(_CardOk(), _CarOk(), {})
    self.assertEqual(got["ff_opposing_p_on_unwind_ticks"], 2)
    self.assertAlmostEqual(got["max_abs_ff_hor_on_unwind"], 0.0314, places=4)
    self.assertEqual(got["n_set_plus_taps"], 1)
    self.assertEqual(got["n_set_minus_taps"], 2)

    class _CardMissingFf:
      max_abs_ff_hor_on_unwind = 0.0

    with self.assertRaises(RuntimeError):
      _extract_required_card_telemetry(_CardMissingFf(), _CarOk(), {})

    class _CardMissingMax:
      ff_opposing_p_on_unwind_ticks = 0

    with self.assertRaises(RuntimeError):
      _extract_required_card_telemetry(_CardMissingMax(), _CarOk(), {})

    class _CarMissingTaps:
      pass

    with self.assertRaises(RuntimeError):
      _extract_required_card_telemetry(_CardOk(), _CarMissingTaps(), {})

  def test_requested_provider_and_graph_errors_fail_loudly(self):
    from types import SimpleNamespace
    from unittest.mock import Mock

    ort = SimpleNamespace(SessionOptions=SimpleNamespace, get_available_providers=lambda: ["CPUExecutionProvider"],
                          InferenceSession=Mock(side_effect=RuntimeError("graph initialization failed")))
    rt = {"ort": ort, "son": SimpleNamespace()}
    _configure_ort("cuda", 1, rt=rt)
    with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider unavailable"):
      rt["son"]._make_ort_session(Path("fixture.onnx"))
    ort.InferenceSession.assert_not_called()
    ort.get_available_providers = lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    with self.assertRaisesRegex(RuntimeError, "graph initialization failed"):
      rt["son"]._make_ort_session(Path("fixture.onnx"))
    ort.InferenceSession.assert_called_once()

  def test_gate_rejects_partial_and_mixed_source_evidence(self):
    import hashlib
    meta = build_provenance_meta(model_id="tsf", models=["tsf"], provider="cuda", pruned_control=True,
                                 starpilot_sha="test", git_sha="test")
    meta.update(schema_version=2, source_sha256={"controller.py": hashlib.sha256(b"input").hexdigest()})
    valid = reg_gate.validate_provenance
    self.assertEqual(valid("tsf", meta, meta, require_provenance=True), [])
    for change in ({"sources_changed": True}, {"job_errors": [{"error": "timeout"}]}, {"source_sha256": {}}):
      self.assertTrue(valid("tsf", meta, {**meta, **change}, require_provenance=True), change)

  def test_provenance_meta_and_vendored_run_bench_v2(self) -> None:
    meta_ok = build_provenance_meta(
      model_id="vfof223",
      models=["vfof223", "fof223", "tsf"],
      provider="cuda",
      pruned_control=True,
      starpilot_sha="abc1234",
      git_sha="def5678",
    )
    self.assertTrue(meta_ok["pruned_control"])
    self.assertEqual(meta_ok["scorer"], "tools.mazda_ti.run_bench_v2")
    errs_ok = reg_gate.validate_provenance("vfof223", meta_ok, meta_ok, require_provenance=True)
    self.assertEqual(errs_ok, [])

    meta_legacy = build_provenance_meta(
      model_id="vfof223",
      models=["vfof223"],
      provider="cuda",
      pruned_control=False,
      starpilot_sha="abc1234",
      git_sha="def5678",
    )
    errs_legacy = reg_gate.validate_provenance("vfof223", meta_ok, meta_legacy, require_provenance=True)
    self.assertTrue(any("pruned_control" in e for e in errs_legacy), errs_legacy)

    import ast
    scorer_path = Path(__file__).resolve().parent / "run_bench_v2.py"
    self.assertTrue(scorer_path.is_file(), f"Vendored scorer missing: {scorer_path}")
    tree = ast.parse(scorer_path.read_text(encoding="utf-8"))
    defined_names: set[str] = set()
    for node in tree.body:
      if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        defined_names.add(node.name)
      elif isinstance(node, ast.Assign):
        for tgt in node.targets:
          if isinstance(tgt, ast.Name):
            defined_names.add(tgt.id)
      elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        defined_names.add(node.target.id)
    for req in ("BENCH_DIR", "DAY_STRETCHES", "MANIFEST_PATH", "SQLITE_PATH", "StarPilotFacsimileVisionProvider", "_compute_drive_metrics"):
      self.assertIn(req, defined_names)


if __name__ == "__main__":
  unittest.main()
