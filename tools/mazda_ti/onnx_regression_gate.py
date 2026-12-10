#!/usr/bin/env python3
"""Automated 3-Model ONNX Baseline-Diff Regression Gate for Mazda CX-5 Gen1 TI.

Compares candidate ONNX benchmark JSON outputs (from ``onnx_parallel_bench.py``)
against a known-good baseline across models (default ``vfof223,fof223,tsf``) and
controller configs (default ``PHASE2B_COLD,PHASE2B_WARM``).

Enforces both hard safety invariants (zero lane crossings, 100% road completion,
zero off-road events, zero missing roads, ``max_exBnc <= --max-exbnc-abs``, and
``ff_opposing_p_on_unwind_ticks <= --ff-opposing-unwind-max``) and strict relative
tolerances vs baseline on clearance, exit bounce, straight SD, and lateral jerk.

Exits 0 ONLY if every model and config passes all checks; exits 1 otherwise with
a full per-metric and per-road failure breakdown.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

DEFAULT_MODELS: tuple[str, ...] = ("vfof223", "fof223", "tsf")
DEFAULT_CONFIGS: tuple[str, ...] = ("PHASE2B_COLD", "PHASE2B_WARM")


@dataclass(frozen=True)
class GateTolerances:
  min_clr_tol: float = 0.015          # m: max allowed drop in min_clr vs baseline
  mean_clr_tol: float = 0.005         # m: max allowed drop in mean_clr vs baseline
  max_exbnc_tol: float = 0.025        # m: max allowed increase in max_exBnc vs baseline
  max_exbnc_abs: float = 0.55         # m: hard absolute ceiling on max_exBnc
  mean_str_sd_tol: float = 0.005      # m: max allowed increase in mean straight_y_sd_m vs baseline
  mean_jrk_tol: float = 0.010         # m/s^3: max allowed increase in mean lat_jerk_rms vs baseline
  ff_opposing_unwind_max: int = 0     # hard max allowed ff_opposing_p_on_unwind_ticks
  max_crossings: int = 0              # hard max allowed total lane_crossings


@dataclass(frozen=True)
class AggregateMetrics:
  n_roads: int
  min_clr: float
  mean_clr: float
  max_ex_bnc: float | None
  mean_str_sd: float | None
  mean_jrk: float | None
  crossings: int
  sat_s: float
  ff_unwind_opp: int
  incomplete_roads: tuple[str, ...] = ()
  off_road_roads: tuple[str, ...] = ()


@dataclass
class ConfigComparison:
  model: str
  config_id: str
  baseline: AggregateMetrics | None
  candidate: AggregateMetrics | None
  failures: list[str] = field(default_factory=list)

  @property
  def passed(self) -> bool:
    return len(self.failures) == 0


def resolve_model_json(directory: Path, prefix: str, model: str) -> Path:
  """Locate ``<prefix><model>.json`` or ``<prefix>_<model>.json`` inside ``directory``."""
  candidates = [directory / f"{prefix}{model}.json"]
  if prefix and not prefix.endswith("_"):
    candidates.append(directory / f"{prefix}_{model}.json")
  for cand in candidates:
    if cand.is_file():
      return cand
  tried = ", ".join(str(c) for c in candidates)
  raise FileNotFoundError(f"ONNX benchmark JSON not found for model {model!r} (tried: {tried})")


def _finite_float(val: Any) -> float | None:
  if val is None:
    return None
  try:
    f = float(val)
  except (TypeError, ValueError):
    return None
  return f if math.isfinite(f) else None


def _mean_or_none(vals: Sequence[float]) -> float | None:
  if not vals:
    return None
  return sum(vals) / float(len(vals))


def aggregate_rows(rows: Sequence[dict[str, Any]]) -> AggregateMetrics:
  clrs: list[float] = []
  ex_bncs: list[float] = []
  str_sds: list[float] = []
  jrks: list[float] = []
  crossings = 0
  sat_s = 0.0
  ff_opp = 0
  incomplete: list[str] = []
  off_road: list[str] = []

  for r in rows:
    rid = str(r.get("road_id", "<unknown>"))
    if r.get("completed") is False:
      incomplete.append(rid)
    if r.get("off_road") is True:
      off_road.append(rid)
    c_val = _finite_float(r.get("min_clearance_m"))
    if c_val is not None:
      clrs.append(c_val)
    eb_val = _finite_float(r.get("exit_bounce_max_m"))
    if eb_val is not None:
      ex_bncs.append(eb_val)
    sd_val = _finite_float(r.get("straight_y_sd_m"))
    if sd_val is not None:
      str_sds.append(sd_val)
    jk_val = _finite_float(r.get("lat_jerk_rms"))
    if jk_val is not None:
      jrks.append(jk_val)
    crossings += int(r.get("lane_crossings", 0) or 0)
    sat_v = _finite_float(r.get("torque_sat_s"))
    if sat_v is not None:
      sat_s += sat_v
    ff_opp += int(r.get("ff_opposing_p_on_unwind_ticks", 0) or 0)

  return AggregateMetrics(
    n_roads=len(rows),
    min_clr=min(clrs) if clrs else float("nan"),
    mean_clr=(sum(clrs) / float(len(clrs))) if clrs else float("nan"),
    max_ex_bnc=max(ex_bncs) if ex_bncs else None,
    mean_str_sd=_mean_or_none(str_sds),
    mean_jrk=_mean_or_none(jrks),
    crossings=crossings,
    sat_s=sat_s,
    ff_unwind_opp=ff_opp,
    incomplete_roads=tuple(incomplete),
    off_road_roads=tuple(off_road),
  )


def _worst_road_deltas(
  base_by_road: dict[str, dict[str, Any]],
  cand_by_road: dict[str, dict[str, Any]],
  key: str,
  *,
  higher_is_better: bool,
  limit: int = 3,
) -> str:
  diffs: list[tuple[float, str]] = []
  for rid, b_row in base_by_road.items():
    c_row = cand_by_road.get(rid)
    if c_row is None:
      continue
    bv = _finite_float(b_row.get(key))
    cv = _finite_float(c_row.get(key))
    if bv is None or cv is None:
      continue
    d = cv - bv
    worsening = -d if higher_is_better else d
    if worsening > 1e-6:
      diffs.append((d, rid))
  diffs.sort(key=lambda item: item[0] if higher_is_better else -item[0])
  if not diffs:
    return ""
  parts = [f"{rid} ({d:+.4f})" for d, rid in diffs[:limit]]
  return "; worst roads: " + ", ".join(parts)


def compare_config(
  model: str,
  config_id: str,
  base_rows: Sequence[dict[str, Any]] | None,
  cand_rows: Sequence[dict[str, Any]] | None,
  tol: GateTolerances,
) -> ConfigComparison:
  failures: list[str] = []
  if base_rows is None or len(base_rows) == 0:
    failures.append(f"{model}/{config_id}: missing or empty baseline config")
    return ConfigComparison(model, config_id, None, None, failures)
  if cand_rows is None or len(cand_rows) == 0:
    failures.append(f"{model}/{config_id}: missing or empty candidate config")
    return ConfigComparison(model, config_id, aggregate_rows(base_rows), None, failures)

  base_by_road = {str(r.get("road_id", "")): r for r in base_rows}
  cand_by_road = {str(r.get("road_id", "")): r for r in cand_rows}

  missing_roads = [rid for rid in base_by_road if rid not in cand_by_road]
  if missing_roads:
    failures.append(f"{model}/{config_id}: missing candidate roads {missing_roads}")

  base_agg = aggregate_rows(base_rows)
  cand_agg = aggregate_rows(cand_rows)

  # Hard safety invariants
  if cand_agg.incomplete_roads:
    failures.append(f"{model}/{config_id}: incomplete roads {list(cand_agg.incomplete_roads)}")
  if cand_agg.off_road_roads:
    failures.append(f"{model}/{config_id}: off_road on roads {list(cand_agg.off_road_roads)}")
  if cand_agg.crossings > tol.max_crossings:
    bad_roads = [
      f"{r.get('road_id')}={int(r.get('lane_crossings', 0))}"
      for r in cand_rows
      if int(r.get("lane_crossings", 0) or 0) > 0
    ]
    failures.append(
      f"{model}/{config_id}: crossings={cand_agg.crossings} > {tol.max_crossings} (roads: {', '.join(bad_roads)})"
    )
  if cand_agg.ff_unwind_opp > tol.ff_opposing_unwind_max:
    bad_roads = [
      f"{r.get('road_id')}={int(r.get('ff_opposing_p_on_unwind_ticks', 0))}"
      for r in cand_rows
      if int(r.get("ff_opposing_p_on_unwind_ticks", 0) or 0) > 0
    ]
    failures.append(
      f"{model}/{config_id}: ff_opposing_p_on_unwind_ticks={cand_agg.ff_unwind_opp} > "
      f"{tol.ff_opposing_unwind_max} (roads: {', '.join(bad_roads)})"
    )
  if cand_agg.max_ex_bnc is not None and cand_agg.max_ex_bnc > tol.max_exbnc_abs + 1e-9:
    bad_roads = [
      f"{r.get('road_id')}={float(r['exit_bounce_max_m']):.4f}"
      for r in cand_rows
      if _finite_float(r.get("exit_bounce_max_m")) is not None
      and float(r["exit_bounce_max_m"]) > tol.max_exbnc_abs + 1e-9
    ]
    failures.append(
      f"{model}/{config_id}: max_exBnc={cand_agg.max_ex_bnc:.4f} m > abs cap {tol.max_exbnc_abs:.4f} m "
      f"(roads: {', '.join(bad_roads)})"
    )

  # Relative baseline-diff regression checks (evaluated on matched roads when complete)
  if math.isfinite(base_agg.min_clr) and math.isfinite(cand_agg.min_clr):
    d_min = cand_agg.min_clr - base_agg.min_clr
    if d_min < -(tol.min_clr_tol + 1e-9):
      worst_rd = min(
        (r for r in cand_rows if _finite_float(r.get("min_clearance_m")) is not None),
        key=lambda r: float(r["min_clearance_m"]),
      )
      detail = _worst_road_deltas(base_by_road, cand_by_road, "min_clearance_m", higher_is_better=True)
      failures.append(
        f"{model}/{config_id}: min_clr={cand_agg.min_clr:.4f} vs base {base_agg.min_clr:.4f} "
        f"(delta={d_min:+.4f} m < -{tol.min_clr_tol:.4f} m; min road={worst_rd.get('road_id')}{detail})"
      )

  if math.isfinite(base_agg.mean_clr) and math.isfinite(cand_agg.mean_clr):
    d_mean = cand_agg.mean_clr - base_agg.mean_clr
    if d_mean < -(tol.mean_clr_tol + 1e-9):
      detail = _worst_road_deltas(base_by_road, cand_by_road, "min_clearance_m", higher_is_better=True)
      failures.append(
        f"{model}/{config_id}: mean_clr={cand_agg.mean_clr:.4f} vs base {base_agg.mean_clr:.4f} "
        f"(delta={d_mean:+.4f} m < -{tol.mean_clr_tol:.4f} m{detail})"
      )

  if base_agg.max_ex_bnc is not None and cand_agg.max_ex_bnc is not None:
    d_eb = cand_agg.max_ex_bnc - base_agg.max_ex_bnc
    if d_eb > tol.max_exbnc_tol + 1e-9:
      worst_rd = max(
        (r for r in cand_rows if _finite_float(r.get("exit_bounce_max_m")) is not None),
        key=lambda r: float(r["exit_bounce_max_m"]),
      )
      detail = _worst_road_deltas(base_by_road, cand_by_road, "exit_bounce_max_m", higher_is_better=False)
      failures.append(
        f"{model}/{config_id}: max_exBnc={cand_agg.max_ex_bnc:.4f} vs base {base_agg.max_ex_bnc:.4f} "
        f"(delta={d_eb:+.4f} m > +{tol.max_exbnc_tol:.4f} m; max road={worst_rd.get('road_id')}{detail})"
      )

  if base_agg.mean_str_sd is not None and cand_agg.mean_str_sd is not None:
    d_sd = cand_agg.mean_str_sd - base_agg.mean_str_sd
    if d_sd > tol.mean_str_sd_tol + 1e-9:
      detail = _worst_road_deltas(base_by_road, cand_by_road, "straight_y_sd_m", higher_is_better=False)
      failures.append(
        f"{model}/{config_id}: mean_strSD={cand_agg.mean_str_sd:.4f} vs base {base_agg.mean_str_sd:.4f} "
        f"(delta={d_sd:+.4f} m > +{tol.mean_str_sd_tol:.4f} m{detail})"
      )

  if base_agg.mean_jrk is not None and cand_agg.mean_jrk is not None:
    d_jk = cand_agg.mean_jrk - base_agg.mean_jrk
    if d_jk > tol.mean_jrk_tol + 1e-9:
      detail = _worst_road_deltas(base_by_road, cand_by_road, "lat_jerk_rms", higher_is_better=False)
      failures.append(
        f"{model}/{config_id}: mean_jrk={cand_agg.mean_jrk:.4f} vs base {base_agg.mean_jrk:.4f} "
        f"(delta={d_jk:+.4f} m/s^3 > +{tol.mean_jrk_tol:.4f} m/s^3{detail})"
      )

  return ConfigComparison(model, config_id, base_agg, cand_agg, failures)


def evaluate_gate(
  *,
  baseline_dir: Path,
  baseline_prefix: str,
  candidate_dir: Path,
  candidate_prefix: str,
  models: Sequence[str] = DEFAULT_MODELS,
  configs: Sequence[str] = DEFAULT_CONFIGS,
  tolerances: GateTolerances | None = None,
) -> list[ConfigComparison]:
  tol = tolerances if tolerances is not None else GateTolerances()
  comparisons: list[ConfigComparison] = []

  for model in models:
    try:
      base_path = resolve_model_json(baseline_dir, baseline_prefix, model)
      base_doc = json.loads(base_path.read_text(encoding="utf-8"))
    except Exception as exc:
      for cid in configs:
        comparisons.append(ConfigComparison(model, cid, None, None, [f"{model}/{cid}: baseline load error: {exc}"]))
      continue

    try:
      cand_path = resolve_model_json(candidate_dir, candidate_prefix, model)
      cand_doc = json.loads(cand_path.read_text(encoding="utf-8"))
    except Exception as exc:
      for cid in configs:
        b_rows = base_doc.get(cid) if isinstance(base_doc, dict) else None
        comparisons.append(
          ConfigComparison(
            model,
            cid,
            aggregate_rows(b_rows) if b_rows else None,
            None,
            [f"{model}/{cid}: candidate load error: {exc}"],
          )
        )
      continue

    for cid in configs:
      b_rows = base_doc.get(cid) if isinstance(base_doc, dict) else None
      c_rows = cand_doc.get(cid) if isinstance(cand_doc, dict) else None
      comparisons.append(compare_config(model, cid, b_rows, c_rows, tol))

  return comparisons


def _fmt_pair(cand: float | None, base: float | None, width: int = 15, prec: int = 4) -> str:
  if cand is None or not math.isfinite(cand):
    return f"{'N/A':>{width}s}"
  if base is None or not math.isfinite(base):
    return f"{cand:{width}.{prec}f}"
  delta = cand - base
  return f"{cand:.{prec}f} ({delta:+.{prec}f})".rjust(width)


def format_report(comparisons: Sequence[ConfigComparison], tol: GateTolerances) -> str:
  lines: list[str] = []
  hdr = (
    f"{'Model':<9s} {'Config':<13s} "
    f"{'min_clr (d)':>17s} {'mean_clr (d)':>17s} {'max_exBnc (d)':>17s} "
    f"{'mean_strSD (d)':>17s} {'mean_jrk (d)':>17s} "
    f"{'xing':>5s} {'sat_s (d)':>13s} {'ffOpp':>6s}  {'Verdict':<10s}"
  )
  sep = "-" * len(hdr)
  lines.append("ONNX 3-Model Baseline-Diff Regression Gate")
  lines.append(
    f"Tolerances: min_clr>=-{tol.min_clr_tol:.3f}m, mean_clr>=-{tol.mean_clr_tol:.3f}m, "
    f"max_exBnc<=+{tol.max_exbnc_tol:.3f}m (abs<={tol.max_exbnc_abs:.2f}m), "
    f"mean_strSD<=+{tol.mean_str_sd_tol:.3f}m, mean_jrk<=+{tol.mean_jrk_tol:.3f}m/s^3, "
    f"crossings<={tol.max_crossings}, ff_unwind_opp<={tol.ff_opposing_unwind_max}"
  )
  lines.append(sep)
  lines.append(hdr)
  lines.append(sep)

  all_failures: list[str] = []
  for cmp in comparisons:
    verdict = "PASS" if cmp.passed else "REGRESSION"
    b = cmp.baseline
    c = cmp.candidate
    if c is None:
      lines.append(
        f"{cmp.model:<9s} {cmp.config_id:<13s} "
        f"{'MISSING':>17s} {'MISSING':>17s} {'MISSING':>17s} "
        f"{'MISSING':>17s} {'MISSING':>17s} "
        f"{'-':>5s} {'-':>13s} {'-':>6s}  {verdict:<10s}"
      )
    else:
      sat_str = _fmt_pair(c.sat_s, b.sat_s if b is not None else None, width=13, prec=2)
      lines.append(
        f"{cmp.model:<9s} {cmp.config_id:<13s} "
        f"{_fmt_pair(c.min_clr, b.min_clr if b else None, width=17)} "
        f"{_fmt_pair(c.mean_clr, b.mean_clr if b else None, width=17)} "
        f"{_fmt_pair(c.max_ex_bnc, b.max_ex_bnc if b else None, width=17)} "
        f"{_fmt_pair(c.mean_str_sd, b.mean_str_sd if b else None, width=17)} "
        f"{_fmt_pair(c.mean_jrk, b.mean_jrk if b else None, width=17)} "
        f"{c.crossings:>5d} {sat_str} {c.ff_unwind_opp:>6d}  {verdict:<10s}"
      )
    all_failures.extend(cmp.failures)

  lines.append(sep)
  if all_failures:
    lines.append(f"GATE RESULT: REGRESSION ({len(all_failures)} failure(s))")
    for f in all_failures:
      lines.append(f"  - {f}")
  else:
    lines.append(f"GATE RESULT: PASS ({len(comparisons)}/{len(comparisons)} model/config checks passed)")
  return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
  ap = argparse.ArgumentParser(
    description="Automated 3-model ONNX baseline-diff regression gate for Mazda CX-5 Gen1 TI.",
  )
  ap.add_argument("--baseline-dir", required=True, type=Path, help="Directory containing baseline JSONs.")
  ap.add_argument("--baseline-prefix", required=True, help="Baseline filename prefix (<prefix><model>.json or <prefix>_<model>.json).")
  ap.add_argument("--candidate-dir", required=True, type=Path, help="Directory containing candidate JSONs.")
  ap.add_argument("--candidate-prefix", required=True, help="Candidate filename prefix (<prefix><model>.json or <prefix>_<model>.json).")
  ap.add_argument("--models", default=",".join(DEFAULT_MODELS), help="Comma-separated model IDs (default: vfof223,fof223,tsf).")
  ap.add_argument("--configs", default=",".join(DEFAULT_CONFIGS), help="Comma-separated config IDs (default: PHASE2B_COLD,PHASE2B_WARM).")
  ap.add_argument("--min-clr-tol", type=float, default=0.015, help="Max allowed drop in min_clr [m] (default: 0.015).")
  ap.add_argument("--mean-clr-tol", type=float, default=0.005, help="Max allowed drop in mean_clr [m] (default: 0.005).")
  ap.add_argument("--max-exbnc-tol", type=float, default=0.025, help="Max allowed increase in max_exBnc [m] (default: 0.025).")
  ap.add_argument("--max-exbnc-abs", type=float, default=0.55, help="Hard absolute cap on max_exBnc [m] (default: 0.55).")
  ap.add_argument("--mean-str-sd-tol", type=float, default=0.005, help="Max allowed increase in mean straight_y_sd_m [m] (default: 0.005).")
  ap.add_argument("--mean-jrk-tol", type=float, default=0.010, help="Max allowed increase in mean lat_jerk_rms [m/s^3] (default: 0.010).")
  ap.add_argument("--ff-opposing-unwind-max", type=int, default=0, help="Hard max ff_opposing_p_on_unwind_ticks (default: 0).")
  ap.add_argument("--max-crossings", type=int, default=0, help="Hard max total lane_crossings (default: 0).")
  return ap


def main(argv: Sequence[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  models = [m.strip() for m in str(args.models).split(",") if m.strip()]
  configs = [c.strip() for c in str(args.configs).split(",") if c.strip()]
  tol = GateTolerances(
    min_clr_tol=float(args.min_clr_tol),
    mean_clr_tol=float(args.mean_clr_tol),
    max_exbnc_tol=float(args.max_exbnc_tol),
    max_exbnc_abs=float(args.max_exbnc_abs),
    mean_str_sd_tol=float(args.mean_str_sd_tol),
    mean_jrk_tol=float(args.mean_jrk_tol),
    ff_opposing_unwind_max=int(args.ff_opposing_unwind_max),
    max_crossings=int(args.max_crossings),
  )
  comparisons = evaluate_gate(
    baseline_dir=args.baseline_dir,
    baseline_prefix=args.baseline_prefix,
    candidate_dir=args.candidate_dir,
    candidate_prefix=args.candidate_prefix,
    models=models,
    configs=configs,
    tolerances=tol,
  )
  print(format_report(comparisons, tol))
  return 0 if all(c.passed for c in comparisons) else 1


if __name__ == "__main__":
  raise SystemExit(main())
