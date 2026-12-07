"""CLI entry point for the Mazda CX-5 TI Parameter Relationship Graph & Sim-to-Real Validator.

Examples (inside starpilot-preflight:latest):
  python3 -m tools.mazda_ti.param_graph.cli --starpilot /starpilot audit
  python3 -m tools.mazda_ti.param_graph.cli sweep --mode quick --out /tmp/pg_bundle.json --html /tmp/pg.html
  python3 -m tools.mazda_ti.param_graph.cli validate-twin --rlogs /data/<route> --label routeA --out /tmp/twin.json
  python3 -m tools.mazda_ti.param_graph.cli validate-diff --base /data/<A> --mod /data/<B> --pair-id curve_ab --out /tmp/diff.json
  python3 -m tools.mazda_ti.param_graph.cli attach --bundle /tmp/pg_bundle.json --ab /tmp/ab.json --html /tmp/pg.html
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping

_PROVENANCE_STARPILOT_FILES: tuple[tuple[str, str], ...] = (
  ("latcontrol_torque.py", "openpilot/selfdrive/controls/lib/latcontrol_torque.py"),
  ("carcontroller.py", "opendbc_repo/opendbc/car/mazda/carcontroller.py"),
  ("values.py", "opendbc_repo/opendbc/car/mazda/values.py"),
  ("traction_guard.py", "openpilot/starpilot/mazda_ti/traction_guard.py"),
  ("world_physics.py", "openpilot/starpilot/mazda_ti/preflight/world_physics.py"),
  ("world_runner.py", "openpilot/starpilot/mazda_ti/preflight/world_runner.py"),
)

_QUERY_CMDS = frozenset({"summary", "explain", "paths", "rank", "what-if", "interactions", "sim-real"})


def _write_json(path: str | Path, data: Any) -> Path:
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
  return p


def _classify_privacy_rule(issue: Mapping[str, Any]) -> str:
  rule = issue.get("rule")
  if rule:
    return str(rule)
  msg = str(issue.get("message", "")).lower()
  if "key" in msg:
    return "forbidden_key"
  if "ipv4" in msg:
    return "ipv4_address"
  if "gps" in msg or "coordinate" in msg:
    return "gps_coordinate"
  return "privacy_violation"


def _assert_privacy_before_publish(payload: Any, context_label: str) -> bool:
  """P0 hard publication gate: emit sanitized stderr JSON and block writes/stdout on privacy failure."""
  from .graph_audit import audit_privacy

  priv = audit_privacy(payload)
  if priv.get("passed"):
    return True
  issues = priv.get("issues") or []
  rules = sorted({_classify_privacy_rule(i) for i in issues if isinstance(i, Mapping)})
  sanitized_err = {
    "error": "privacy_audit_failed",
    "context": str(context_label),
    "issue_count": len(issues),
    "rules": rules,
  }
  print(json.dumps(sanitized_err, indent=2), file=sys.stderr)
  return False


def _git_short_head(repo_dir: str | Path | None) -> str | None:
  if repo_dir is None:
    return None
  p = Path(repo_dir)
  if not p.exists():
    return None
  try:
    cp = subprocess.run(
      ["git", "-C", str(p), "rev-parse", "--short", "HEAD"],
      capture_output=True,
      text=True,
      timeout=3,
      check=False,
    )
    sha = (cp.stdout or "").strip()
    return sha if (cp.returncode == 0 and sha) else None
  except Exception:
    return None


def _sha256_prefix(path: Path, length: int = 12) -> str | None:
  if not path.is_file():
    return None
  try:
    h = hashlib.sha256()
    with path.open("rb") as fh:
      for chunk in iter(lambda: fh.read(65536), b""):
        h.update(chunk)
    return h.hexdigest()[:length]
  except Exception:
    return None


def _collect_provenance(starpilot_root: str | Path | None) -> dict[str, Any]:
  """Collect git commits, UTC timestamp, and SHA-256[:12] digests of key StarPilot source files."""
  sp_path = Path(starpilot_root) if starpilot_root is not None else None
  file_digests: dict[str, str] = {}
  if sp_path is not None:
    for short_name, rel_path in _PROVENANCE_STARPILOT_FILES:
      digest = _sha256_prefix(sp_path / rel_path, length=12)
      if digest is not None:
        file_digests[short_name] = digest

  return {
    "starpilot_commit": _git_short_head(sp_path),
    "param_graph_commit": _git_short_head(Path(__file__).resolve().parent),
    "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "file_digests": file_digests,
  }


def _merge_dedup_records(
  existing: list[dict[str, Any]],
  incoming: list[dict[str, Any]],
  key_field: str,
) -> list[dict[str, Any]]:
  """Merge record lists deduplicating by `key_field` (incoming replaces matching key in-place)."""
  merged: list[dict[str, Any]] = [dict(r) for r in existing if isinstance(r, Mapping)]
  index_by_key: dict[str, int] = {}
  for idx, rec in enumerate(merged):
    k = rec.get(key_field)
    if k is not None:
      index_by_key[str(k)] = idx
  for rec in incoming:
    if not isinstance(rec, Mapping):
      continue
    rec_d = dict(rec)
    k = rec_d.get(key_field)
    if k is not None and str(k) in index_by_key:
      merged[index_by_key[str(k)]] = rec_d
    else:
      if k is not None:
        index_by_key[str(k)] = len(merged)
      merged.append(rec_d)
  return merged


def _flatten_paths(nested: list[list[str]] | list[str] | None) -> list[Path]:
  out: list[Path] = []
  for item in nested or []:
    if isinstance(item, list):
      for sub in item:
        out.append(Path(sub))
    else:
      out.append(Path(item))
  return out


def _load_record_file(path: Path) -> list[dict[str, Any]]:
  data = json.loads(path.read_text(encoding="utf-8"))
  if isinstance(data, list):
    return [dict(x) for x in data if isinstance(x, Mapping)]
  if isinstance(data, Mapping):
    return [dict(data)]
  raise ValueError(f"Expected JSON object or list of objects in {path}")


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description="Mazda CX-5 TI Parameter Relationship Graph & Sim-to-Real Validator")
  parser.add_argument("--starpilot", default=None, help="Path to StarPilot checkout (auto-detected if omitted)")
  sub = parser.add_subparsers(dest="cmd", required=True)

  p_aud = sub.add_parser("audit", help="Run AST code-sync, topology, sign-hygiene, and privacy self-audits")
  p_aud.add_argument("--out", default=None)

  p_sw = sub.add_parser("sweep", help="Run VirtualCX5World Morris + 2D interaction sensitivity sweep")
  p_sw.add_argument("--mode", choices=("quick", "full"), default="quick")
  p_sw.add_argument("--trajectories", type=int, default=None)
  p_sw.add_argument("--seed", type=int, default=42)
  p_sw.add_argument("--workers", type=int, default=0, help="Parallel worker count (0 = auto)")
  p_sw.add_argument("--twin-rlogs", action="append", default=[], help="Optional rlog path/dir for baseline twin validation")
  p_sw.add_argument("--out", required=True, help="Output JSON bundle path")
  p_sw.add_argument("--html", default=None, help="Optional interactive HTML workbench output path")

  p_tw = sub.add_parser("validate-twin", help="Run baseline digital-twin parity check against real rlogs")
  p_tw.add_argument("--rlogs", nargs="+", required=True)
  p_tw.add_argument("--label", default="real_route")
  p_tw.add_argument("--max-segments", type=int, default=3)
  p_tw.add_argument("--max-duration", type=float, default=180.0)
  p_tw.add_argument("--out", default=None)

  p_df = sub.add_parser("validate-diff", help="Run differential Delta_sim vs Delta_real check on two rlog sets")
  p_df.add_argument("--base", nargs="+", required=True)
  p_df.add_argument("--mod", nargs="+", required=True)
  p_df.add_argument("--pair-id", default="diff_pair")
  p_df.add_argument("--max-segments", type=int, default=3)
  p_df.add_argument("--max-duration", type=float, default=180.0)
  p_df.add_argument("--out", default=None)

  p_ab = sub.add_parser("validate-ab", help="Run single-drive on-car ti_ab Arm A vs Arm B differential validation")
  p_ab.add_argument("--rlogs", nargs="+", required=True)
  p_ab.add_argument("--pair-id", default="oncar_steerkp_ab")
  p_ab.add_argument("--max-duration", type=float, default=300.0)
  p_ab.add_argument("--max-sim-segments", type=int, default=8, help="Max contiguous A/B segments extracted for VirtualCX5World replay")
  p_ab.add_argument("--out", default=None)

  p_att = sub.add_parser("attach", help="Merge differential A/B or baseline twin JSONs into an existing bundle and re-audit")
  p_att.add_argument("--bundle", required=True, help="Input bundle.json path")
  p_att.add_argument("--ab", action="append", nargs="+", default=[], help="Differential/AB validation JSON file(s) to attach")
  p_att.add_argument("--twin", action="append", nargs="+", default=[], help="Baseline twin JSON file(s) to attach")
  p_att.add_argument("--html", default=None, help="Optional interactive HTML workbench output path")
  p_att.add_argument("--out", default=None, help="Output bundle.json path (overwrites --bundle in-place if omitted)")

  p_rd = sub.add_parser("render", help="Render an existing JSON bundle into interactive HTML")
  p_rd.add_argument("--bundle", required=True)
  p_rd.add_argument("--html", required=True)

  # --- Fast native-Python agent query tools (no Docker or StarPilot bootstrap required) ---
  def _add_query_common(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--bundle", default=None, help="Path to bundle.json (defaults to C:/Temp/param_graph/bundle.json if present)")
    sp.add_argument("--format", choices=("md", "json"), default="md", help="Output format (md for concise agent/human view, json for structured parsing)")

  p_sum = sub.add_parser("summary", help="Show compact graph, sweep, audit, and sim-to-real overview")
  _add_query_common(p_sum)

  p_exp = sub.add_parser("explain", help="Explain any parameter, plant state, hub, autotuner, or metric")
  p_exp.add_argument("node", help="Node ID, symbol, or metric ID (e.g. SteerKP, hub_tire_traction_slip, slip_whip_active_pct)")
  p_exp.add_argument("--regime", default=None, help="Optional regime ID filter (e.g. wet_hydroplane_48, commute_twisty_55)")
  p_exp.add_argument("--top-k", type=int, default=8)
  _add_query_common(p_exp)

  p_pth = sub.add_parser("paths", help="Trace directed causal paths between two graph nodes")
  p_pth.add_argument("src", help="Source node ID (e.g. SLIP_WHIP_DAMP_MAX)")
  p_pth.add_argument("dst", help="Target node ID or metric ID (e.g. slip_whip_active_pct)")
  p_pth.add_argument("--max-depth", type=int, default=5)
  p_pth.add_argument("--include-feedback", action="store_true")
  _add_query_common(p_pth)

  p_rnk = sub.add_parser("rank", help="Rank top knob and plant-state drivers of a target metric")
  p_rnk.add_argument("metric", help="Metric ID (e.g. slip_whip_active_pct, curve_min_clearance_m)")
  p_rnk.add_argument("--regime", default=None)
  p_rnk.add_argument("--mode", choices=("active", "frozen"), default="active")
  p_rnk.add_argument("--top-k", type=int, default=8)
  _add_query_common(p_rnk)

  p_wif = sub.add_parser("what-if", help="Estimate directional metric impacts and coupling warnings for a proposed knob change")
  p_wif.add_argument("knob", help="Sweepable knob or plant-state ID (e.g. SteerKP, TiSteerDeltaDown)")
  p_wif.add_argument("--from", dest="from_val", type=float, default=None, help="Starting value (defaults to regime baseline or code default)")
  p_wif.add_argument("--to", dest="to_val", type=float, required=True, help="Proposed target value")
  p_wif.add_argument("--regime", default=None)
  p_wif.add_argument("--mode", choices=("active", "frozen"), default="active")
  p_wif.add_argument("--top-k", type=int, default=10)
  _add_query_common(p_wif)

  p_int = sub.add_parser("interactions", help="Inspect and filter 2D ANOVA/Sobol interaction surfaces and corner cliffs")
  p_int.add_argument("--knob", default=None)
  p_int.add_argument("--metric", default=None)
  p_int.add_argument("--regime", default=None)
  p_int.add_argument("--min-s-int", type=float, default=0.05)
  p_int.add_argument("--top-k", type=int, default=12)
  _add_query_common(p_int)

  p_sr = sub.add_parser("sim-real", help="Inspect baseline twin parity grades and differential A/B confidence")
  _add_query_common(p_sr)

  args = parser.parse_args(argv)

  # Fast path: pure query commands never bootstrap StarPilot or import heavy sim/rlog modules
  if args.cmd in _QUERY_CMDS:
    from .query import (
      explain_node,
      find_causal_paths,
      format_query_markdown,
      load_bundle,
      predict_change,
      query_interactions,
      rank_drivers,
      summarize_graph_and_bundle,
      summarize_sim_real_trust,
    )

    bundle, bpath = load_bundle(args.bundle)
    if args.cmd == "summary":
      res = summarize_graph_and_bundle(bundle, bundle_path=bpath)
    elif args.cmd == "explain":
      res = explain_node(args.node, bundle=bundle, regime=args.regime, top_k=args.top_k)
    elif args.cmd == "paths":
      res = find_causal_paths(args.src, args.dst, bundle=bundle, max_depth=args.max_depth, include_feedback=args.include_feedback)
    elif args.cmd == "rank":
      res = rank_drivers(args.metric, bundle=bundle, regime=args.regime, mode=args.mode, top_k=args.top_k)
    elif args.cmd == "what-if":
      res = predict_change(args.knob, from_value=args.from_val, to_value=args.to_val, bundle=bundle, regime=args.regime, mode=args.mode, top_k=args.top_k)
    elif args.cmd == "interactions":
      res = query_interactions(bundle=bundle, knob=args.knob, metric=args.metric, regime=args.regime, min_s_int=args.min_s_int, top_k=args.top_k)
    else:
      res = summarize_sim_real_trust(bundle)

    if not _assert_privacy_before_publish(res, f"query:{args.cmd}"):
      return 1
    if args.format == "json":
      out_json = json.dumps(res, indent=2)
      if not _assert_privacy_before_publish(out_json, f"query:{args.cmd}:json"):
        return 1
      print(out_json)
    else:
      out_md = format_query_markdown(args.cmd, res)
      if not _assert_privacy_before_publish(out_md, f"query:{args.cmd}:md"):
        return 1
      print(out_md)
    return 1 if "error" in res else 0

  if args.cmd == "render":
    from .render_graph import write_workbench_html

    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    if not _assert_privacy_before_publish(bundle, "render:bundle"):
      return 1
    out = write_workbench_html(bundle, args.html)
    print(f"Wrote interactive workbench: {out}")
    return 0

  # Commands below may need StarPilot paths
  from . import bootstrap_starpilot_paths
  from .graph_audit import run_all_graph_audits

  sp_root = bootstrap_starpilot_paths(args.starpilot)

  if args.cmd == "audit":
    rep = run_all_graph_audits(starpilot_root=sp_root)
    if not _assert_privacy_before_publish(rep, "audit"):
      return 1
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1

  if args.cmd == "sweep":
    from .graph_spec import build_graph_dict
    from .render_graph import write_workbench_html
    from .sensitivity_sweep import run_sensitivity_sweep
    from .sim_real_validator import validate_baseline_twin

    sweep_kwargs: dict[str, Any] = {
      "mode": args.mode,
      "trajectories": args.trajectories,
      "seed": args.seed,
      "starpilot_root": sp_root,
    }
    if "workers" in inspect.signature(run_sensitivity_sweep).parameters:
      sweep_kwargs["workers"] = args.workers

    sweep = run_sensitivity_sweep(**sweep_kwargs)
    twins = []
    for idx, rpath in enumerate(args.twin_rlogs):
      twins.append(validate_baseline_twin([rpath], label=f"route_{idx + 1}", starpilot_root=sp_root))
    audit = run_all_graph_audits(
      starpilot_root=sp_root,
      sweep_report=sweep,
      extra_payloads=twins,
    )
    provenance = _collect_provenance(sp_root)
    bundle = {
      "schema_version": 1,
      "provenance": provenance,
      "graph": build_graph_dict(),
      "sweep": sweep,
      "baseline_twins": twins,
      "differential_validations": [],
      "audit": audit,
    }
    if not _assert_privacy_before_publish(bundle, "sweep:bundle"):
      return 1
    _write_json(args.out, bundle)
    if args.html:
      write_workbench_html(bundle, args.html)
    print(json.dumps({
      "audit_passed": audit["passed"],
      "audit_issues": audit["issue_count"],
      "anomalies_count": len(sweep["anomalies"]),
      "twins_count": len(twins),
      "provenance": {
        "starpilot_commit": provenance.get("starpilot_commit"),
        "generated_at_utc": provenance.get("generated_at_utc"),
      },
      "out": str(args.out),
      "html": str(args.html) if args.html else None,
    }, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "attach":
    from .render_graph import write_workbench_html

    bundle_in = Path(args.bundle)
    bundle = json.loads(bundle_in.read_text(encoding="utf-8"))
    ab_records: list[dict[str, Any]] = []
    for p in _flatten_paths(args.ab):
      ab_records.extend(_load_record_file(p))
    twin_records: list[dict[str, Any]] = []
    for p in _flatten_paths(args.twin):
      twin_records.extend(_load_record_file(p))

    existing_diffs = list(bundle.get("differential_validations") or [])
    existing_twins = list(bundle.get("baseline_twins") or [])
    merged_diffs = _merge_dedup_records(existing_diffs, ab_records, "pair_id")
    merged_twins = _merge_dedup_records(existing_twins, twin_records, "label")
    bundle["differential_validations"] = merged_diffs
    bundle["baseline_twins"] = merged_twins

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    existing_prov = bundle.get("provenance")
    if isinstance(existing_prov, Mapping):
      prov = dict(existing_prov)
      prov["last_attached_at_utc"] = now_utc
    else:
      prov = _collect_provenance(sp_root)
      prov["last_attached_at_utc"] = now_utc
    bundle["provenance"] = prov

    audit = run_all_graph_audits(
      starpilot_root=sp_root,
      sweep_report=bundle.get("sweep"),
      diff_records=merged_diffs,
      extra_payloads=merged_twins,
    )
    bundle["audit"] = audit

    if not _assert_privacy_before_publish(bundle, "attach:bundle"):
      return 1

    out_path = Path(args.out) if args.out else bundle_in
    _write_json(out_path, bundle)
    if args.html:
      write_workbench_html(bundle, args.html)
    print(json.dumps({
      "audit_passed": audit["passed"],
      "audit_issues": audit["issue_count"],
      "twins_count": len(merged_twins),
      "diffs_count": len(merged_diffs),
      "out": str(out_path),
      "html": str(args.html) if args.html else None,
    }, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "validate-twin":
    from .sim_real_validator import validate_baseline_twin

    rep = validate_baseline_twin(
      args.rlogs,
      label=args.label,
      max_segments=args.max_segments,
      max_duration_s=args.max_duration,
      starpilot_root=sp_root,
    )
    audit = run_all_graph_audits(extra_payloads=[rep])
    rep["privacy_passed"] = audit["passed"]
    if not _assert_privacy_before_publish(rep, "validate-twin"):
      return 1
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "validate-diff":
    from .sim_real_validator import validate_differential_rlogs

    rep = validate_differential_rlogs(
      args.base,
      args.mod,
      pair_id=args.pair_id,
      max_segments=args.max_segments,
      max_duration_s=args.max_duration,
      starpilot_root=sp_root,
    )
    audit = run_all_graph_audits(diff_records=[rep])
    rep["audit_passed"] = audit["passed"]
    if not _assert_privacy_before_publish(rep, "validate-diff"):
      return 1
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "validate-ab":
    from .sim_real_validator import validate_single_drive_ab

    rep = validate_single_drive_ab(
      args.rlogs,
      pair_id=args.pair_id,
      max_duration_s=args.max_duration,
      max_sim_segments=args.max_sim_segments,
      starpilot_root=sp_root,
    )
    audit = run_all_graph_audits(diff_records=[rep])
    rep["audit_passed"] = audit["passed"]
    if not _assert_privacy_before_publish(rep, "validate-ab"):
      return 1
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if audit["passed"] else 1

  return 2


if __name__ == "__main__":
  raise SystemExit(main())
