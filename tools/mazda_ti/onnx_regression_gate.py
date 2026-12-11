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
  min_clr_abs_floor: float = 0.0      # m: hard absolute floor on per-road min_clearance_m (must be strictly > floor)
  max_exbnc_tol: float = 0.025        # m: max allowed increase in max_exBnc vs baseline
  max_exbnc_abs: float = 0.55         # m: hard absolute ceiling on max_exBnc
  mean_str_sd_tol: float = 0.005      # m: max allowed increase in mean straight_y_sd_m vs baseline
  mean_jrk_tol: float = 0.010         # m/s^3: max allowed increase in mean lat_jerk_rms vs baseline
  ff_opposing_unwind_max: int = 0     # hard max allowed ff_opposing_p_on_unwind_ticks
  max_crossings: int = 0              # hard max allowed total lane_crossings
  sat_s_tol: float = 1.5              # s: max allowed total torque_sat_s increase vs baseline
  max_sat_s_per_road_abs: float = 15.0  # s: hard per-road saturation cap (above real 3.45 s held bend)
  sat_deficit_s_thresh: float = 0.5   # s: saturation duration threshold for joint saturation+deficit check
  sat_deficit_clr_min: float = 0.15   # m: minimum clearance required whenever a road saturates > sat_deficit_s_thresh
  max_taps_per_road_abs: int = 40     # hard per-road total SET+/SET- tap cap (real legit curve road <= 25)
  max_taps_increase_per_road: int = 10  # max per-road total tap increase vs baseline
  max_reversing_taps_per_road_abs: int = 12  # hard per-road min(SET+, SET-) cap (real legit 19/6 -> 6)
  reversing_taps_tol: int = 4         # max allowed increase in total min(SET+, SET-) vs baseline
  min_dur_exposure_ratio: float = 0.75  # min candidate/baseline dur_s ratio (rejects truncated runs)
  min_dist_exposure_ratio: float = 0.90  # min candidate/baseline dist_m ratio (rejects partial-road runs)
  min_net_steps_ratio: float = 0.75   # min candidate/baseline net_steps ratio when net_steps is present


REQUIRED_BOOL_FIELDS: tuple[str, ...] = ("completed", "off_road")
REQUIRED_INT_FIELDS: tuple[str, ...] = ("lane_crossings", "ff_opposing_p_on_unwind_ticks")
REQUIRED_FLOAT_FIELDS: tuple[str, ...] = ("min_clearance_m", "straight_y_sd_m", "lat_jerk_rms", "torque_sat_s")
REQUIRED_EXPOSURE_FLOAT_FIELDS: tuple[str, ...] = ("dur_s", "dist_m")
OPTIONAL_EXPOSURE_INT_FIELDS: tuple[str, ...] = ("net_steps",)
TAP_PLUS_ALIASES: tuple[str, ...] = ("n_set_plus_taps", "cruise_set_plus_taps", "set_plus_taps")
TAP_MINUS_ALIASES: tuple[str, ...] = ("n_set_minus_taps", "cruise_set_minus_taps", "set_minus_taps")

_TOL_FLOAT_NONNEG_FIELDS: tuple[str, ...] = (
  "min_clr_tol",
  "mean_clr_tol",
  "min_clr_abs_floor",
  "max_exbnc_tol",
  "max_exbnc_abs",
  "mean_str_sd_tol",
  "mean_jrk_tol",
  "sat_s_tol",
  "max_sat_s_per_road_abs",
  "sat_deficit_s_thresh",
  "sat_deficit_clr_min",
)
_TOL_RATIO_FIELDS: tuple[str, ...] = (
  "min_dur_exposure_ratio",
  "min_dist_exposure_ratio",
  "min_net_steps_ratio",
)
_TOL_INT_NONNEG_FIELDS: tuple[str, ...] = (
  "ff_opposing_unwind_max",
  "max_crossings",
  "max_taps_per_road_abs",
  "max_taps_increase_per_road",
  "max_reversing_taps_per_road_abs",
  "reversing_taps_tol",
)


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
  set_plus_taps: int = 0
  set_minus_taps: int = 0
  reversing_taps: int = 0
  schema_errors: tuple[str, ...] = ()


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
  """Strictly accept finite int/float (reject bool, str, None, NaN, Inf)."""
  if type(val) not in (int, float):
    return None
  f = float(val)
  return f if math.isfinite(f) else None


def _strict_nonneg_int(val: Any) -> int | None:
  """Strictly accept non-negative int (reject bool, float, str, None)."""
  if type(val) is not int:
    return None
  return val if val >= 0 else None


def _scan_nonfinite_nested(obj: Any, path: str, out: list[str]) -> None:
  """Recursively reject non-finite floats anywhere inside nested dicts/lists/tuples."""
  if isinstance(obj, float):
    if not math.isfinite(obj):
      out.append(f"{path}: non-finite float {obj!r}")
    return
  if isinstance(obj, dict):
    for k, v in obj.items():
      _scan_nonfinite_nested(v, f"{path}.{k}", out)
  elif isinstance(obj, (list, tuple)):
    for idx, v in enumerate(obj):
      _scan_nonfinite_nested(v, f"{path}[{idx}]", out)


def validate_tolerances(tol: GateTolerances) -> list[str]:
  """Fail closed on NaN/Inf, negative, boolean, or non-numeric tolerance parameters."""
  errs: list[str] = []
  if not isinstance(tol, GateTolerances):
    return [f"invalid tolerances object: {tol!r}"]
  for fname in _TOL_FLOAT_NONNEG_FIELDS:
    v = getattr(tol, fname, None)
    fv = _finite_float(v)
    if fv is None or fv < 0.0:
      errs.append(f"invalid tolerance {fname}={v!r} (must be finite float >= 0)")
  for fname in _TOL_RATIO_FIELDS:
    v = getattr(tol, fname, None)
    fv = _finite_float(v)
    if fv is None or fv <= 0.0 or fv > 1.0:
      errs.append(f"invalid tolerance {fname}={v!r} (must be finite float in (0, 1])")
  for fname in _TOL_INT_NONNEG_FIELDS:
    v = getattr(tol, fname, None)
    iv = _strict_nonneg_int(v)
    if iv is None:
      errs.append(f"invalid tolerance {fname}={v!r} (must be non-negative int)")
  return errs


def _extract_meta(doc: Any) -> Any:
  if not isinstance(doc, dict):
    return None
  if "_meta" in doc:
    return doc["_meta"]
  if "provenance" in doc:
    return doc["provenance"]
  return None


def validate_provenance(
  model: str,
  base_meta: Any,
  cand_meta: Any,
  *,
  require_provenance: bool = False,
) -> list[str]:
  """Validate optional or required provenance metadata (_meta / provenance) fail-closed."""
  errs: list[str] = []
  if require_provenance:
    if base_meta is None:
      errs.append(f"{model}: missing required baseline provenance (_meta)")
    if cand_meta is None:
      errs.append(f"{model}: missing required candidate provenance (_meta)")

  def _check_one(side: str, meta: Any) -> None:
    if meta is None:
      return
    if not isinstance(meta, dict):
      errs.append(f"{model}: {side} provenance must be a dict, got {type(meta).__name__}")
      return
    _scan_nonfinite_nested(meta, f"{model}/{side}._meta", errs)
    if meta.get("sources_changed"):
      errs.append(f"{model}: {side} source files changed during the run")
    if meta.get("job_errors"):
      errs.append(f"{model}: {side} benchmark contains failed jobs")
    if meta.get("schema_version") == 2:
      hashes = meta.get("source_sha256")
      if not isinstance(hashes, dict) or not hashes or not all(isinstance(h, str) and len(h) == 64 and
          all(c in "0123456789abcdef" for c in h) for h in hashes.values()):
        errs.append(f"{model}: {side} missing or invalid source hashes")
    if "pruned_control" not in meta:
      errs.append(f"{model}: {side} provenance missing required 'pruned_control'")
    elif type(meta["pruned_control"]) is not bool or meta["pruned_control"] is not True:
      errs.append(
        f"{model}: {side} provenance pruned_control must be True (production pruned controller), "
        f"got {meta['pruned_control']!r}"
      )
    if "model" in meta:
      mval = meta["model"]
      if not isinstance(mval, str) or not mval.strip():
        errs.append(f"{model}: {side} provenance invalid model={mval!r}")
      elif model and mval.strip() != model:
        errs.append(f"{model}: {side} provenance model mismatch ({mval!r} != {model!r})")
    elif require_provenance:
      errs.append(f"{model}: {side} provenance missing required 'model'")

    if require_provenance:
      sha = meta.get("git_sha") if "git_sha" in meta else meta.get("starpilot_sha")
      if not isinstance(sha, str) or not sha.strip():
        errs.append(f"{model}: {side} provenance missing non-empty 'git_sha'/'starpilot_sha'")
      ts_or_prov = meta.get("timestamp") if "timestamp" in meta else meta.get("provider")
      if not isinstance(ts_or_prov, str) or not ts_or_prov.strip():
        errs.append(f"{model}: {side} provenance missing non-empty 'timestamp'/'provider'")

  _check_one("baseline", base_meta)
  _check_one("candidate", cand_meta)

  if isinstance(base_meta, dict) and isinstance(cand_meta, dict):
    for key in ("plant_profile", "plant_preset", "provider", "basic_graph_opt", "scenario_suite", "seeds"):
      if key in base_meta or key in cand_meta:
        if base_meta.get(key) != cand_meta.get(key):
          errs.append(
            f"{model}: provenance {key} mismatch between baseline ({base_meta.get(key)!r}) "
            f"and candidate ({cand_meta.get(key)!r})"
          )
  return errs


def _extract_tap_counts(row: dict[str, Any]) -> tuple[int | None, int | None, list[str]]:
  errs: list[str] = []
  rid = str(row.get("road_id", "<unknown>"))
  plus_keys = [k for k in TAP_PLUS_ALIASES if k in row]
  minus_keys = [k for k in TAP_MINUS_ALIASES if k in row]
  plus_val: int | None = None
  minus_val: int | None = None
  if not plus_keys:
    errs.append(f"{rid}: missing required cruise tap counter (one of {TAP_PLUS_ALIASES})")
  else:
    parsed_plus = []
    for k in plus_keys:
      pv = _strict_nonneg_int(row.get(k))
      if pv is None:
        errs.append(f"{rid}: invalid {k}={row.get(k)!r}")
      else:
        parsed_plus.append(pv)
    if len(set(parsed_plus)) > 1:
      errs.append(f"{rid}: conflicting SET+ tap alias values across {plus_keys}")
    elif parsed_plus:
      plus_val = parsed_plus[0]

  if not minus_keys:
    errs.append(f"{rid}: missing required cruise tap counter (one of {TAP_MINUS_ALIASES})")
  else:
    parsed_minus = []
    for k in minus_keys:
      mv = _strict_nonneg_int(row.get(k))
      if mv is None:
        errs.append(f"{rid}: invalid {k}={row.get(k)!r}")
      else:
        parsed_minus.append(mv)
    if len(set(parsed_minus)) > 1:
      errs.append(f"{rid}: conflicting SET- tap alias values across {minus_keys}")
    elif parsed_minus:
      minus_val = parsed_minus[0]

  return plus_val, minus_val, errs


def _validate_rows_strict(
  rows: Sequence[Any],
  *,
  side_label: str,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
  """Fail-closed per-row schema, type, finiteness, uniqueness, exposure, and tap validation."""
  errors: list[str] = []
  by_road: dict[str, dict[str, Any]] = {}
  if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, dict)):
    return by_road, [f"{side_label}: rows must be a sequence of dicts"]
  for idx, r in enumerate(rows):
    if not isinstance(r, dict):
      errors.append(f"{side_label}[{idx}]: row is not a dict")
      continue
    rid_raw = r.get("road_id")
    if not isinstance(rid_raw, str) or not rid_raw.strip():
      errors.append(f"{side_label}[{idx}]: missing or invalid road_id={rid_raw!r}")
      continue
    rid = rid_raw.strip()
    if rid in by_road:
      errors.append(f"{side_label}: duplicate road_id={rid!r}")
      continue
    by_road[rid] = r

    for bf in REQUIRED_BOOL_FIELDS:
      if bf not in r:
        errors.append(f"{side_label}/{rid}: missing required bool field {bf!r}")
      elif type(r[bf]) is not bool:
        errors.append(f"{side_label}/{rid}: field {bf!r} must be bool, got {type(r[bf]).__name__} ({r[bf]!r})")

    for inf in REQUIRED_INT_FIELDS:
      if inf not in r:
        errors.append(f"{side_label}/{rid}: missing required int field {inf!r}")
      elif _strict_nonneg_int(r[inf]) is None:
        errors.append(f"{side_label}/{rid}: field {inf!r} must be non-negative int, got {r[inf]!r}")

    for ff in REQUIRED_FLOAT_FIELDS:
      if ff not in r:
        errors.append(f"{side_label}/{rid}: missing required float field {ff!r}")
      else:
        fv = _finite_float(r[ff])
        if fv is None:
          errors.append(f"{side_label}/{rid}: field {ff!r} must be finite float, got {r[ff]!r}")
        elif ff in ("straight_y_sd_m", "lat_jerk_rms", "torque_sat_s") and fv < 0.0:
          errors.append(f"{side_label}/{rid}: field {ff!r} must be >= 0, got {fv!r}")

    if "exit_bounce_max_m" in r and r["exit_bounce_max_m"] is not None:
      ebv = _finite_float(r["exit_bounce_max_m"])
      if ebv is None or ebv < 0.0:
        errors.append(f"{side_label}/{rid}: invalid exit_bounce_max_m={r['exit_bounce_max_m']!r}")

    # Recursively reject non-finite values in ANY field (including nested dicts/lists)
    _scan_nonfinite_nested(r, f"{side_label}/{rid}", errors)

    # Required exposure fields (dur_s and dist_m MUST be present, finite, and strictly positive on every road)
    for ef in REQUIRED_EXPOSURE_FLOAT_FIELDS:
      if ef not in r:
        errors.append(f"{side_label}/{rid}: missing required exposure field {ef!r}")
      else:
        ev = _finite_float(r[ef])
        if ev is None or ev <= 0.0:
          errors.append(f"{side_label}/{rid}: absent/non-positive exposure {ef!r}={r[ef]!r}")
    for eif in OPTIONAL_EXPOSURE_INT_FIELDS:
      if eif in r:
        eiv = _strict_nonneg_int(r[eif])
        if eiv is None or eiv <= 0:
          errors.append(f"{side_label}/{rid}: absent/non-positive exposure {eif!r}={r[eif]!r}")

    _, _, tap_errs = _extract_tap_counts(r)
    for te in tap_errs:
      errors.append(f"{side_label}/{te}")

  return by_road, errors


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
  set_plus = 0
  set_minus = 0
  rev_taps = 0
  incomplete: list[str] = []
  off_road: list[str] = []
  _, schema_errs = _validate_rows_strict(rows, side_label="rows")

  for r in rows:
    if not isinstance(r, dict):
      continue
    rid = str(r.get("road_id", "<unknown>"))
    if r.get("completed") is not True:
      incomplete.append(rid)
    if r.get("off_road") is not False:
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
    xing_v = _strict_nonneg_int(r.get("lane_crossings"))
    if xing_v is not None:
      crossings += xing_v
    sat_v = _finite_float(r.get("torque_sat_s"))
    if sat_v is not None:
      sat_s += sat_v
    ff_v = _strict_nonneg_int(r.get("ff_opposing_p_on_unwind_ticks"))
    if ff_v is not None:
      ff_opp += ff_v
    p_v, m_v, _ = _extract_tap_counts(r)
    if p_v is not None:
      set_plus += p_v
    if m_v is not None:
      set_minus += m_v
    if p_v is not None or m_v is not None:
      rev_taps += min(p_v or 0, m_v or 0)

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
    set_plus_taps=set_plus,
    set_minus_taps=set_minus,
    reversing_taps=rev_taps,
    schema_errors=tuple(schema_errs),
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
  *,
  base_meta: Any = None,
  cand_meta: Any = None,
  require_provenance: bool = False,
) -> ConfigComparison:
  failures: list[str] = []

  tol_errs = validate_tolerances(tol)
  for err in tol_errs:
    failures.append(f"{model}/{config_id}: {err}")

  prov_errs = validate_provenance(model, base_meta, cand_meta, require_provenance=require_provenance)
  for err in prov_errs:
    failures.append(f"{model}/{config_id}: {err}")

  if base_rows is None or not isinstance(base_rows, Sequence) or isinstance(base_rows, (str, bytes, dict)) or len(base_rows) == 0:
    failures.append(f"{model}/{config_id}: missing or empty baseline config")
    return ConfigComparison(model, config_id, None, None, failures)
  if cand_rows is None or not isinstance(cand_rows, Sequence) or isinstance(cand_rows, (str, bytes, dict)) or len(cand_rows) == 0:
    failures.append(f"{model}/{config_id}: missing or empty candidate config")
    return ConfigComparison(model, config_id, aggregate_rows(base_rows), None, failures)

  base_by_road, base_schema_errs = _validate_rows_strict(base_rows, side_label="baseline")
  cand_by_road, cand_schema_errs = _validate_rows_strict(cand_rows, side_label="candidate")
  for err in base_schema_errs:
    failures.append(f"{model}/{config_id}: {err}")
  for err in cand_schema_errs:
    failures.append(f"{model}/{config_id}: {err}")

  # Hole 2: Exact 1-to-1 road set match (reject BOTH missing and unmatched extra candidate roads)
  missing_roads = [rid for rid in base_by_road if rid not in cand_by_road]
  if missing_roads:
    failures.append(f"{model}/{config_id}: missing candidate roads {missing_roads}")
  extra_roads = [rid for rid in cand_by_road if rid not in base_by_road]
  if extra_roads:
    failures.append(f"{model}/{config_id}: unmatched extra candidate roads {extra_roads}")

  # Fail closed if candidate dropped bounce or truncated required exposure / inference steps vs baseline
  dur_ratio = tol.min_dur_exposure_ratio if _finite_float(tol.min_dur_exposure_ratio) is not None else 0.75
  dist_ratio = tol.min_dist_exposure_ratio if _finite_float(tol.min_dist_exposure_ratio) is not None else 0.90
  steps_ratio = tol.min_net_steps_ratio if _finite_float(tol.min_net_steps_ratio) is not None else 0.75
  for rid, b_row in base_by_road.items():
    c_row = cand_by_road.get(rid)
    if c_row is None:
      continue
    if _finite_float(b_row.get("exit_bounce_max_m")) is not None and _finite_float(c_row.get("exit_bounce_max_m")) is None:
      failures.append(f"{model}/{config_id}: {rid} dropped exit_bounce_max_m present in baseline")
    for ef, ratio in (("dur_s", dur_ratio), ("dist_m", dist_ratio)):
      bv = _finite_float(b_row.get(ef))
      if bv is not None and bv > 0.0:
        cv = _finite_float(c_row.get(ef))
        if cv is None or cv <= 0.0:
          failures.append(f"{model}/{config_id}: {rid} missing/non-positive exposure {ef!r} (baseline={bv})")
        elif cv < ratio * bv - 1e-9:
          failures.append(
            f"{model}/{config_id}: {rid} truncated exposure {ef}={cv:.2f} < {int(round(ratio * 100))}% of baseline {bv:.2f}"
          )
    for eif in OPTIONAL_EXPOSURE_INT_FIELDS:
      biv = _strict_nonneg_int(b_row.get(eif))
      if biv is not None and biv > 0:
        civ = _strict_nonneg_int(c_row.get(eif))
        if civ is None or civ <= 0:
          failures.append(f"{model}/{config_id}: {rid} missing/non-positive exposure {eif!r} (baseline={biv})")
        elif civ < steps_ratio * biv - 1e-9:
          failures.append(
            f"{model}/{config_id}: {rid} truncated exposure {eif}={civ} < {int(round(steps_ratio * 100))}% of baseline {biv}"
          )

  base_agg = aggregate_rows(base_rows)
  cand_agg = aggregate_rows(cand_rows)

  if tol_errs:
    return ConfigComparison(model, config_id, base_agg, cand_agg, failures)

  # Hole 3: Valid baseline required (never silently accept an incomplete/off-road/corrupt baseline)
  if base_agg.incomplete_roads:
    failures.append(f"{model}/{config_id}: invalid baseline: incomplete roads {list(base_agg.incomplete_roads)}")
  if base_agg.off_road_roads:
    failures.append(f"{model}/{config_id}: invalid baseline: off_road on roads {list(base_agg.off_road_roads)}")
  if base_agg.crossings > tol.max_crossings:
    failures.append(
      f"{model}/{config_id}: invalid baseline: crossings={base_agg.crossings} > {tol.max_crossings}"
    )
  if base_agg.ff_unwind_opp > tol.ff_opposing_unwind_max:
    failures.append(
      f"{model}/{config_id}: invalid baseline: ff_opposing_p_on_unwind_ticks={base_agg.ff_unwind_opp} > {tol.ff_opposing_unwind_max}"
    )
  if base_agg.max_ex_bnc is not None and base_agg.max_ex_bnc > tol.max_exbnc_abs + 1e-9:
    failures.append(
      f"{model}/{config_id}: invalid baseline: max_exBnc={base_agg.max_ex_bnc:.4f} m > abs cap {tol.max_exbnc_abs:.4f} m"
    )
  for rid, b_row in base_by_road.items():
    b_clr = _finite_float(b_row.get("min_clearance_m"))
    if b_clr is not None and b_clr <= tol.min_clr_abs_floor + 1e-12:
      failures.append(
        f"{model}/{config_id}: invalid baseline: {rid} min_clearance_m={b_clr:.4f} m <= abs floor {tol.min_clr_abs_floor:.4f} m"
      )

  # Hard candidate safety invariants (fail closed on non-True completed, non-False off_road, or clearance <= abs floor)
  if cand_agg.incomplete_roads:
    failures.append(f"{model}/{config_id}: incomplete roads {list(cand_agg.incomplete_roads)}")
  if cand_agg.off_road_roads:
    failures.append(f"{model}/{config_id}: off_road on roads {list(cand_agg.off_road_roads)}")
  if cand_agg.crossings > tol.max_crossings:
    bad_roads = [
      f"{r.get('road_id')}={_strict_nonneg_int(r.get('lane_crossings'))}"
      for r in cand_rows
      if isinstance(r, dict) and (_strict_nonneg_int(r.get("lane_crossings")) or 0) > 0
    ]
    failures.append(
      f"{model}/{config_id}: crossings={cand_agg.crossings} > {tol.max_crossings} (roads: {', '.join(bad_roads)})"
    )
  if cand_agg.ff_unwind_opp > tol.ff_opposing_unwind_max:
    bad_roads = [
      f"{r.get('road_id')}={_strict_nonneg_int(r.get('ff_opposing_p_on_unwind_ticks'))}"
      for r in cand_rows
      if isinstance(r, dict) and (_strict_nonneg_int(r.get("ff_opposing_p_on_unwind_ticks")) or 0) > 0
    ]
    failures.append(
      f"{model}/{config_id}: ff_opposing_p_on_unwind_ticks={cand_agg.ff_unwind_opp} > "
      f"{tol.ff_opposing_unwind_max} (roads: {', '.join(bad_roads)})"
    )
  if cand_agg.max_ex_bnc is not None and cand_agg.max_ex_bnc > tol.max_exbnc_abs + 1e-9:
    bad_roads = [
      f"{r.get('road_id')}={float(r['exit_bounce_max_m']):.4f}"
      for r in cand_rows
      if isinstance(r, dict)
      and _finite_float(r.get("exit_bounce_max_m")) is not None
      and float(r["exit_bounce_max_m"]) > tol.max_exbnc_abs + 1e-9
    ]
    failures.append(
      f"{model}/{config_id}: max_exBnc={cand_agg.max_ex_bnc:.4f} m > abs cap {tol.max_exbnc_abs:.4f} m "
      f"(roads: {', '.join(bad_roads)})"
    )

  # Hole 1: Absolute per-road clearance floor (reject min_clearance_m <= 0.0 m regardless of off_road/baseline)
  for rid, c_row in cand_by_road.items():
    clr_v = _finite_float(c_row.get("min_clearance_m"))
    if clr_v is not None and clr_v <= tol.min_clr_abs_floor + 1e-12:
      failures.append(
        f"{model}/{config_id}: {rid} min_clearance_m={clr_v:.4f} m <= abs floor {tol.min_clr_abs_floor:.4f} m"
      )

  # Calibrated saturation & saturation+deficit gates
  if math.isfinite(base_agg.sat_s) and math.isfinite(cand_agg.sat_s):
    d_sat = cand_agg.sat_s - base_agg.sat_s
    sat_budget = max(tol.sat_s_tol, 0.25 * base_agg.sat_s)
    if d_sat > sat_budget + 1e-9:
      detail = _worst_road_deltas(base_by_road, cand_by_road, "torque_sat_s", higher_is_better=False)
      failures.append(
        f"{model}/{config_id}: torque_sat_s={cand_agg.sat_s:.2f} s vs base {base_agg.sat_s:.2f} s "
        f"(delta={d_sat:+.2f} s > +{sat_budget:.2f} s{detail})"
      )
  for rid, c_row in cand_by_road.items():
    sat_v = _finite_float(c_row.get("torque_sat_s"))
    clr_v = _finite_float(c_row.get("min_clearance_m"))
    if sat_v is not None:
      if sat_v > tol.max_sat_s_per_road_abs + 1e-9:
        failures.append(
          f"{model}/{config_id}: {rid} torque_sat_s={sat_v:.2f} s > abs cap {tol.max_sat_s_per_road_abs:.2f} s"
        )
      if sat_v > tol.sat_deficit_s_thresh + 1e-9 and clr_v is not None:
        b_row = base_by_road.get(rid)
        b_clr = _finite_float(b_row.get("min_clearance_m")) if b_row is not None else None
        b_sat = _finite_float(b_row.get("torque_sat_s")) if b_row is not None else None
        clr_deficit = clr_v < tol.sat_deficit_clr_min - 1e-9
        sat_worsened_with_clr_drop = (
          b_clr is not None and b_sat is not None
          and (sat_v - b_sat) > 0.5 + 1e-9
          and (clr_v - b_clr) < -0.005 - 1e-9
        )
        if clr_deficit or sat_worsened_with_clr_drop:
          failures.append(
            f"{model}/{config_id}: {rid} saturation+deficit (sat={sat_v:.2f} s, min_clr={clr_v:.4f} m)"
          )

  # Calibrated excess & reversing cruise-tap gates
  any_base_taps = False
  any_cand_taps = False
  for rid, c_row in cand_by_road.items():
    cp, cm, _ = _extract_tap_counts(c_row)
    if cp is None or cm is None:
      continue
    any_cand_taps = True
    c_tot = cp + cm
    c_rev = min(cp, cm)
    if c_tot > tol.max_taps_per_road_abs:
      failures.append(
        f"{model}/{config_id}: {rid} excess cruise taps total={c_tot} (+{cp}/-{cm}) > abs cap {tol.max_taps_per_road_abs}"
      )
    if c_rev > tol.max_reversing_taps_per_road_abs:
      failures.append(
        f"{model}/{config_id}: {rid} reversing cruise taps min(+{cp},-{cm})={c_rev} > abs cap {tol.max_reversing_taps_per_road_abs}"
      )
    b_row = base_by_road.get(rid)
    if b_row is not None:
      bp, bm, _ = _extract_tap_counts(b_row)
      if bp is not None and bm is not None:
        any_base_taps = True
        b_tot = bp + bm
        if c_tot - b_tot > tol.max_taps_increase_per_road:
          failures.append(
            f"{model}/{config_id}: {rid} cruise taps={c_tot} vs base {b_tot} "
            f"(delta={c_tot - b_tot:+d} > +{tol.max_taps_increase_per_road})"
          )
  if any_base_taps and any_cand_taps:
    d_rev = cand_agg.reversing_taps - base_agg.reversing_taps
    if d_rev > tol.reversing_taps_tol:
      failures.append(
        f"{model}/{config_id}: total reversing cruise taps={cand_agg.reversing_taps} vs base {base_agg.reversing_taps} "
        f"(delta={d_rev:+d} > +{tol.reversing_taps_tol})"
      )

  # Relative baseline-diff regression checks (fail closed if required aggregate is missing/NaN)
  if not (math.isfinite(base_agg.min_clr) and math.isfinite(cand_agg.min_clr)):
    failures.append(f"{model}/{config_id}: non-finite min_clr (base={base_agg.min_clr}, cand={cand_agg.min_clr})")
  else:
    d_min = cand_agg.min_clr - base_agg.min_clr
    if d_min < -(tol.min_clr_tol + 1e-9):
      worst_rd = min(
        (r for r in cand_rows if isinstance(r, dict) and _finite_float(r.get("min_clearance_m")) is not None),
        key=lambda r: float(r["min_clearance_m"]),
      )
      detail = _worst_road_deltas(base_by_road, cand_by_road, "min_clearance_m", higher_is_better=True)
      failures.append(
        f"{model}/{config_id}: min_clr={cand_agg.min_clr:.4f} vs base {base_agg.min_clr:.4f} "
        f"(delta={d_min:+.4f} m < -{tol.min_clr_tol:.4f} m; min road={worst_rd.get('road_id')}{detail})"
      )

  if not (math.isfinite(base_agg.mean_clr) and math.isfinite(cand_agg.mean_clr)):
    failures.append(f"{model}/{config_id}: non-finite mean_clr (base={base_agg.mean_clr}, cand={cand_agg.mean_clr})")
  else:
    d_mean = cand_agg.mean_clr - base_agg.mean_clr
    if d_mean < -(tol.mean_clr_tol + 1e-9):
      detail = _worst_road_deltas(base_by_road, cand_by_road, "min_clearance_m", higher_is_better=True)
      failures.append(
        f"{model}/{config_id}: mean_clr={cand_agg.mean_clr:.4f} vs base {base_agg.mean_clr:.4f} "
        f"(delta={d_mean:+.4f} m < -{tol.mean_clr_tol:.4f} m{detail})"
      )

  if base_agg.max_ex_bnc is not None and cand_agg.max_ex_bnc is None:
    failures.append(f"{model}/{config_id}: missing candidate max_exBnc (base={base_agg.max_ex_bnc:.4f} m)")
  elif base_agg.max_ex_bnc is not None and cand_agg.max_ex_bnc is not None:
    d_eb = cand_agg.max_ex_bnc - base_agg.max_ex_bnc
    if d_eb > tol.max_exbnc_tol + 1e-9:
      worst_rd = max(
        (r for r in cand_rows if isinstance(r, dict) and _finite_float(r.get("exit_bounce_max_m")) is not None),
        key=lambda r: float(r["exit_bounce_max_m"]),
      )
      detail = _worst_road_deltas(base_by_road, cand_by_road, "exit_bounce_max_m", higher_is_better=False)
      failures.append(
        f"{model}/{config_id}: max_exBnc={cand_agg.max_ex_bnc:.4f} vs base {base_agg.max_ex_bnc:.4f} "
        f"(delta={d_eb:+.4f} m > +{tol.max_exbnc_tol:.4f} m; max road={worst_rd.get('road_id')}{detail})"
      )

  if base_agg.mean_str_sd is None or cand_agg.mean_str_sd is None:
    failures.append(f"{model}/{config_id}: missing mean_strSD (base={base_agg.mean_str_sd}, cand={cand_agg.mean_str_sd})")
  else:
    d_sd = cand_agg.mean_str_sd - base_agg.mean_str_sd
    if d_sd > tol.mean_str_sd_tol + 1e-9:
      detail = _worst_road_deltas(base_by_road, cand_by_road, "straight_y_sd_m", higher_is_better=False)
      failures.append(
        f"{model}/{config_id}: mean_strSD={cand_agg.mean_str_sd:.4f} vs base {base_agg.mean_str_sd:.4f} "
        f"(delta={d_sd:+.4f} m > +{tol.mean_str_sd_tol:.4f} m{detail})"
      )

  if base_agg.mean_jrk is None or cand_agg.mean_jrk is None:
    failures.append(f"{model}/{config_id}: missing mean_jrk (base={base_agg.mean_jrk}, cand={cand_agg.mean_jrk})")
  else:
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
  require_provenance: bool = False,
) -> list[ConfigComparison]:
  tol = tolerances if tolerances is not None else GateTolerances()
  comparisons: list[ConfigComparison] = []
  if not models:
    return [ConfigComparison("<none>", "<none>", None, None, ["no models specified (fail-closed)"])]
  if not configs:
    return [ConfigComparison(str(models[0]), "<none>", None, None, ["no configs specified (fail-closed)"])]
  tol_errs = validate_tolerances(tol)
  if tol_errs:
    return [ConfigComparison(str(models[0]), str(configs[0]), None, None, tol_errs)]

  for model in models:
    try:
      base_path = resolve_model_json(baseline_dir, baseline_prefix, model)
      base_doc = json.loads(base_path.read_text(encoding="utf-8"))
      if not isinstance(base_doc, dict):
        raise ValueError(f"baseline JSON root must be an object, got {type(base_doc).__name__}")
    except Exception as exc:
      for cid in configs:
        comparisons.append(ConfigComparison(model, cid, None, None, [f"{model}/{cid}: baseline load error: {exc}"]))
      continue

    try:
      cand_path = resolve_model_json(candidate_dir, candidate_prefix, model)
      cand_doc = json.loads(cand_path.read_text(encoding="utf-8"))
      if not isinstance(cand_doc, dict):
        raise ValueError(f"candidate JSON root must be an object, got {type(cand_doc).__name__}")
    except Exception as exc:
      for cid in configs:
        b_rows = base_doc.get(cid)
        comparisons.append(
          ConfigComparison(
            model,
            cid,
            aggregate_rows(b_rows) if isinstance(b_rows, list) and b_rows else None,
            None,
            [f"{model}/{cid}: candidate load error: {exc}"],
          )
        )
      continue

    base_meta = _extract_meta(base_doc)
    cand_meta = _extract_meta(cand_doc)
    for cid in configs:
      b_rows = base_doc.get(cid)
      c_rows = cand_doc.get(cid)
      comparisons.append(
        compare_config(
          model,
          cid,
          b_rows,
          c_rows,
          tol,
          base_meta=base_meta,
          cand_meta=cand_meta,
          require_provenance=require_provenance,
        )
      )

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
    f"Tolerances: min_clr>=-{tol.min_clr_tol:.3f}m (floor>{tol.min_clr_abs_floor:.3f}m), "
    f"mean_clr>=-{tol.mean_clr_tol:.3f}m, "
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
  ap.add_argument("--min-clr-abs-floor", type=float, default=0.0, help="Hard absolute floor on per-road min_clearance_m [m] (default: 0.0).")
  ap.add_argument("--max-exbnc-tol", type=float, default=0.025, help="Max allowed increase in max_exBnc [m] (default: 0.025).")
  ap.add_argument("--max-exbnc-abs", type=float, default=0.55, help="Hard absolute cap on max_exBnc [m] (default: 0.55).")
  ap.add_argument("--mean-str-sd-tol", type=float, default=0.005, help="Max allowed increase in mean straight_y_sd_m [m] (default: 0.005).")
  ap.add_argument("--mean-jrk-tol", type=float, default=0.010, help="Max allowed increase in mean lat_jerk_rms [m/s^3] (default: 0.010).")
  ap.add_argument("--ff-opposing-unwind-max", type=int, default=0, help="Hard max ff_opposing_p_on_unwind_ticks (default: 0).")
  ap.add_argument("--max-crossings", type=int, default=0, help="Hard max total lane_crossings (default: 0).")
  ap.add_argument(
    "--require-provenance",
    action="store_true",
    help="Require valid _meta provenance block on both baseline and candidate JSONs (with pruned_control=True).",
  )
  return ap


def main(argv: Sequence[str] | None = None) -> int:
  args = build_arg_parser().parse_args(argv)
  models = [m.strip() for m in str(args.models).split(",") if m.strip()]
  configs = [c.strip() for c in str(args.configs).split(",") if c.strip()]
  tol = GateTolerances(
    min_clr_tol=float(args.min_clr_tol),
    mean_clr_tol=float(args.mean_clr_tol),
    min_clr_abs_floor=float(args.min_clr_abs_floor),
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
    require_provenance=bool(args.require_provenance),
  )
  print(format_report(comparisons, tol))
  return 0 if (comparisons and all(c.passed for c in comparisons)) else 1


if __name__ == "__main__":
  raise SystemExit(main())
