"""Privacy-safe post-drive diagnostic summary for StarPilot `mazda-ti-port` rlogs/qlogs.

Usage (inside starpilot-preflight:latest or any env with openpilot.cereal on PYTHONPATH):
  python3 -m tools.mazda_ti.starpilot_drive_check /rlogs/00000024--*--*/rlog.zst [--json out.json]

Never reads or emits raw GPS coordinates, LAN IPs, dongle IDs, VINs, or tokens.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np
import zstandard as zstd

# Auto-bootstrap StarPilot cereal path when running inside starpilot-preflight container
for _p in (
  "/starpilot/openpilot/starpilot/mazda_ti/preflight/shim_py",
  "/starpilot",
  "/starpilot/opendbc_repo",
  "/starpilot/msgq_repo",
):
  if Path(_p).exists() and _p not in sys.path:
    sys.path.insert(0, _p)

from openpilot.cereal import log  # noqa: E402
from tools.mazda_ti.comfort_scorecard import ComfortAccumulator  # noqa: E402

MPH = 0.44704


def _segment_sort_key(path: Path) -> tuple[str, int, str]:
  """Sort route segments chronologically (numeric segment index) instead of lexicographically."""
  s = str(path)
  # Matches standard comma route folders: <route>--<seg>/rlog.zst or <route>--<seg>--rlog.zst
  m = re.search(r"^(.*?)--(\d+)(?:[/\\]|--|$)", s)
  if m:
    return (m.group(1), int(m.group(2)), s)
  m2 = re.search(r"^(.*?)seg[_-]?(\d+)", s, re.IGNORECASE)
  if m2:
    return (m2.group(1), int(m2.group(2)), s)
  return (s, 0, s)


def _expand_inputs(patterns: list[str]) -> list[Path]:
  out: list[Path] = []
  for raw in patterns:
    p = Path(raw)
    if p.is_dir():
      rlogs = sorted(p.rglob("rlog.zst"), key=_segment_sort_key)
      qlogs = sorted(p.rglob("qlog.zst"), key=_segment_sort_key)
      out.extend(rlogs if rlogs else qlogs)
    else:
      matches = sorted((Path(m) for m in glob.glob(raw)), key=_segment_sort_key)
      out.extend(matches)
  # Deduplicate while preserving chronological order
  seen: set[Path] = set()
  uniq: list[Path] = []
  for item in out:
    if item not in seen and item.is_file():
      seen.add(item)
      uniq.append(item)
  return uniq


def _pct(arr: list[float], q: float) -> float | None:
  if not arr:
    return None
  return round(float(np.percentile(np.asarray(arr, dtype=np.float64), q)), 4)


def _rms(arr: list[float]) -> float | None:
  if not arr:
    return None
  a = np.asarray(arr, dtype=np.float64)
  return round(float(np.sqrt(np.mean(a * a))), 4)


def analyze_logs(paths: list[Path]) -> dict[str, Any]:
  dctx = zstd.ZstdDecompressor()

  git_commit = ""
  git_branch = ""
  active_model = ""
  fc_learned_n: int | None = None

  straight_y: list[float] = []
  straight_sr: list[float] = []
  straight_stuck = 0
  straight_total = 0

  break_tq: list[float] = []
  break_eff: list[float] = []
  sat_ticks = 0
  active_ticks = 0

  # Online autotuner telemetry (populated on commits >= c04f217 if present)
  online_fric: list[float] = []
  online_floor: list[float] = []
  online_chatter: list[float] = []
  online_stuck: list[float] = []
  online_alpha: list[float] = []

  # Curve planner & E2E open-road recovery telemetry
  planner_ticks_20 = 0
  planner_locked_20 = 0
  planner_ticks_50 = 0
  planner_locked_50 = 0
  s1_decisions = 0
  s2_decisions = 0
  e2e_open_coast_ticks = 0
  comfort = ComfortAccumulator(dt=0.01)

  for path in paths:
    with path.open("rb") as fh:
      raw = dctx.stream_reader(fh).read()

    v = 0.0
    sd = 0.0
    sr = 0.0
    a_ego = 0.0
    crz_on = False
    sp = False
    lat = False
    tq = 0.0
    co_tq = 0.0
    eff = 0.0
    yaw_imu = float("nan")
    seen_llk_yaw = False
    meas_la = 0.0
    dc_req = 0.0
    cluster_ms = 0.0
    set_ms = 0.0
    stuck_ticks = 0
    last_lane_y: float | None = None
    last_lane_ok = False
    last_lead = False
    last_ti_ceil: float | None = None

    for ev in log.Event.read_multiple_bytes(raw):
      w = ev.which()
      if w == "initData":
        if not git_commit:
          git_commit = str(ev.initData.gitCommit)[:10]
          git_branch = str(ev.initData.gitBranch)
      elif w == "carState":
        cs = ev.carState
        v = float(cs.vEgo)
        sd = float(cs.steeringAngleDeg)
        sr = float(cs.steeringRateDeg)
        a_ego = float(cs.aEgo)
        crz_on = bool(cs.cruiseState.enabled)
        sp = bool(cs.steeringPressed)
        if crz_on:
          cluster_ms = float(cs.cruiseState.speedCluster or cs.cruiseState.speed)
          set_ms = float(cs.vCruise) / 3.6 if float(cs.vCruise) > 0.5 else cluster_ms
        if lat:
          active_ticks += 1
          if not sp:
            ay_body = (yaw_imu * v) if (math.isfinite(yaw_imu) and abs(yaw_imu) < 1.5) else meas_la
            comfort.add_frame(
              t_s=ev.logMonoTime * 1e-9,
              v_ego=v,
              ay_body_r=ay_body,
              ay_req_r=dc_req * v * v,
              lane_y_r=(last_lane_y if last_lane_ok else None),
              steer_deg=sd,
              steer_rate_deg=sr,
              torque=(co_tq if co_tq != 0.0 else tq),
              a_ego=a_ego,
              cruise_on=crz_on,
            )
          if not sp and v >= 15.0 and abs(sd) < 6.0:
            if abs(sr) < 0.5:
              stuck_ticks += 1
            else:
              if stuck_ticks >= 12 and abs(sr) >= 1.5:
                break_tq.append(abs(tq))
                break_eff.append(abs(eff))
              stuck_ticks = 0
          else:
            stuck_ticks = 0

          # Straight-road comfort/on-rails window (>=40 mph, |angle| < 3.5 deg)
          if not sp and v >= 18.0 and abs(sd) < 3.5:
            straight_total += 1
            straight_sr.append(sr)
            if abs(sr) < 0.5:
              straight_stuck += 1
            if last_lane_ok and last_lane_y is not None:
              straight_y.append(last_lane_y)
        else:
          stuck_ticks = 0

      elif w == "carControl":
        lat = bool(ev.carControl.latActive)
        tq = float(ev.carControl.actuators.torque)

      elif w == "carOutput":
        co_tq = float(ev.carOutput.actuatorsOutput.torque)

      elif w == "deviceMotion" and not seen_llk_yaw:
        try:
          dm = ev.deviceMotion
          if dm.angularVelocityDevice.valid:
            gz = float(dm.angularVelocityDevice.z)
            if math.isfinite(gz):
              yaw_imu = gz
        except Exception:
          pass

      elif w in ("liveLocationKalman", "liveLocationKalmanDEPRECATED"):
        try:
          llk = getattr(ev, w)
          ang = llk.angularVelocityCalibrated
          if ang.valid and len(ang.value) >= 3:
            gz = float(ang.value[2])
            if math.isfinite(gz):
              yaw_imu = gz
              seen_llk_yaw = True
        except Exception:
          pass

      elif w == "controlsState":
        ls = ev.controlsState.lateralControlState
        if ls.which() == "torqueState":
          meas_la = float(ls.torqueState.actualLateralAccel)
          if bool(ls.torqueState.saturated):
            sat_ticks += 1

      elif w == "modelV2":
        m = ev.modelV2
        try:
          dc_v = float(m.action.desiredCurvature)
          if math.isfinite(dc_v):
            dc_req = dc_v
        except Exception:
          pass
        try:
          probs = m.laneLineProbs
          if len(probs) >= 3 and float(probs[1]) > 0.5 and float(probs[2]) > 0.5:
            ly = float(m.laneLines[1].y[0])
            ry = float(m.laneLines[2].y[0])
            if math.isfinite(ly) and math.isfinite(ry):
              last_lane_y = 0.5 * (ly + ry)
              last_lane_ok = True
            else:
              last_lane_ok = False
          else:
            last_lane_ok = False
        except Exception:
          last_lane_ok = False

      elif w == "radarState":
        try:
          last_lead = bool(ev.radarState.leadOne.status)
        except Exception:
          last_lead = False

      elif w == "longitudinalPlan":
        lp = ev.longitudinalPlan
        try:
          src = str(lp.longitudinalPlanSource)
          a_des = float(lp.aTarget)
          if (
            lat
            and not last_lead
            and last_ti_ceil is None
            and src == "e2e"
            and set_ms > cluster_ms + 2.0 * MPH
            and -0.25 < a_des < 0.0
          ):
            e2e_open_coast_ticks += 1
        except Exception:
          pass

      elif w == "starpilotCarState":
        mt = getattr(ev.starpilotCarState, "mazdaTi", None)
        if mt is not None:
          eff = float(getattr(mt, "lkasEffective", 0.0) or 0.0)

      elif w == "starpilotLateralState":
        mp = getattr(ev.starpilotLateralState, "mazdaPlant", None)
        if mp is not None and int(getattr(mp, "version", 0) or 0) > 0:
          oa = float(getattr(mp, "onlineAlpha", 0.0) or 0.0)
          if math.isfinite(oa) and oa > 0.1:
            online_alpha.append(oa)

      elif w == "logMessage":
        raw_msg = ev.logMessage
        if "ti_curve_plan" not in raw_msg and "mazda_ti_online" not in raw_msg and "onlineFriction" not in raw_msg:
          continue
        try:
          obj = json.loads(raw_msg)
          ctx = obj.get("msg") if isinstance(obj.get("msg"), dict) else obj
          if not isinstance(ctx, dict):
            continue
          ev_name = ctx.get("event")
          if ev_name == "ti_curve_plan":
            kind = ctx.get("kind")
            if not active_model and ctx.get("mdl"):
              active_model = str(ctx.get("mdl") or "")
            if kind == "model":
              if "fc_learned_n" in ctx:
                fc_learned_n = int(ctx["fc_learned_n"])
            elif kind == "decision":
              last_ti_ceil = ctx.get("ceil")
              if ctx.get("ceil") is not None:
                if ctx.get("stage") == 1:
                  s1_decisions += 1
                elif ctx.get("stage") == 2:
                  s2_decisions += 1
            elif kind == "tick":
              v_mph = v / MPH
              st = str(ctx.get("st") or "")
              locked = st in ("locked", "trusted", "T", "L") or bool(ctx.get("trusted")) or (ctx.get("mem") is not None)
              if v_mph >= 20.0:
                planner_ticks_20 += 1
                if locked:
                  planner_locked_20 += 1
              if v_mph >= 50.0:
                planner_ticks_50 += 1
                if locked:
                  planner_locked_50 += 1
          if "onlineFriction" in ctx:
            online_fric.append(float(ctx["onlineFriction"]))
          if "onlineAngleFloor" in ctx:
            online_floor.append(float(ctx["onlineAngleFloor"]))
          if "chatterRate" in ctx:
            online_chatter.append(float(ctx["chatterRate"]))
          if "straightStuck" in ctx:
            online_stuck.append(float(ctx["straightStuck"]))
          if "onlineAlpha" in ctx:
            online_alpha.append(float(ctx["onlineAlpha"]))
        except Exception:
          pass

  y_arr = np.asarray(straight_y, dtype=np.float64) if straight_y else np.array([], dtype=np.float64)
  summary: dict[str, Any] = {
    "segments": len(paths),
    "git_commit": git_commit,
    "git_branch": git_branch,
    "driving_model": active_model or "(not logged)",
    "fc_learned_n_at_start": fc_learned_n,
    "active_ticks": active_ticks,
    "saturated_pct": round(100.0 * sat_ticks / max(1, active_ticks), 2),
    "straight_40mph_plus": {
      "samples": straight_total,
      "y_sd_m": round(float(np.std(y_arr)), 4) if y_arr.size else None,
      "y_p95_p05_m": round(float(np.percentile(y_arr, 95) - np.percentile(y_arr, 5)), 4) if y_arr.size else None,
      "steer_rate_rms_deg_s": _rms(straight_sr),
      "stuck_pct": round(100.0 * straight_stuck / max(1, straight_total), 2),
    },
    "eps_breakaway_stiction": {
      "events": len(break_tq),
      "abs_tq_p25": _pct(break_tq, 25),
      "abs_tq_med": _pct(break_tq, 50),
      "abs_tq_p75": _pct(break_tq, 75),
      "abs_eff_med": _pct(break_eff, 50),
      "abs_eff_p75": _pct(break_eff, 75),
    },
    "online_autotuner": {
      "samples": len(online_fric),
      "friction_start": round(online_fric[0], 4) if online_fric else None,
      "friction_end": round(online_fric[-1], 4) if online_fric else None,
      "floor_start_deg": round(online_floor[0], 3) if online_floor else None,
      "floor_end_deg": round(online_floor[-1], 3) if online_floor else None,
      "chatter_p95": _pct(online_chatter, 95),
      "alpha_end": round(online_alpha[-1], 4) if online_alpha else None,
    },
    "curve_planner": {
      "lock_pct_20mph_plus": round(100.0 * planner_locked_20 / max(1, planner_ticks_20), 1) if planner_ticks_20 else None,
      "lock_pct_50mph_plus": round(100.0 * planner_locked_50 / max(1, planner_ticks_50), 1) if planner_ticks_50 else None,
      "s1_decisions": s1_decisions,
      "s2_decisions": s2_decisions,
      "open_road_e2e_coast_ticks_below_set": e2e_open_coast_ticks,
    },
    "comfort": comfort.finalize(),
  }
  return summary


def main(argv: list[str] | None = None) -> int:
  ap = argparse.ArgumentParser(description="Privacy-safe StarPilot Mazda TI post-drive check")
  ap.add_argument("inputs", nargs="+", help="Route dir(s) or rlog.zst/qlog.zst globs")
  ap.add_argument("--json", dest="json_out", default="", help="Optional path to write JSON report")
  args = ap.parse_args(argv)

  paths = _expand_inputs(args.inputs)
  if not paths:
    print("No rlog.zst or qlog.zst files matched.", file=sys.stderr)
    return 2

  summary = analyze_logs(paths)
  if args.json_out:
    Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
  print(json.dumps(summary, indent=2))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
