"""CLI entry point for the Mazda CX-5 TI Parameter Relationship Graph & Sim-to-Real Validator.

Examples (inside starpilot-preflight:latest):
  python3 -m tools.mazda_ti.param_graph.cli audit --starpilot /starpilot
  python3 -m tools.mazda_ti.param_graph.cli sweep --mode quick --out /tmp/pg_bundle.json --html /tmp/pg.html
  python3 -m tools.mazda_ti.param_graph.cli validate-twin --rlogs /data/<route> --label routeA --out /tmp/twin.json
  python3 -m tools.mazda_ti.param_graph.cli validate-diff --base /data/<A> --mod /data/<B> --pair-id curve_ab --out /tmp/diff.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from . import bootstrap_starpilot_paths
from .graph_audit import run_all_graph_audits
from .graph_spec import build_graph_dict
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
from .render_graph import write_workbench_html
from .sensitivity_sweep import run_sensitivity_sweep
from .sim_real_validator import validate_baseline_twin, validate_differential_rlogs, validate_single_drive_ab


def _write_json(path: str | Path, data: Any) -> Path:
  p = Path(path)
  p.parent.mkdir(parents=True, exist_ok=True)
  p.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
  return p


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
  p_ab.add_argument("--out", default=None)

  p_rd = sub.add_parser("render", help="Render an existing JSON bundle into interactive HTML")
  p_rd.add_argument("--bundle", required=True)
  p_rd.add_argument("--html", required=True)

  # --- Fast native-Python agent query tools (no Docker required) ---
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
  p_wif.add_argument("--from", dest="from_val", type=float, default=None, help="Starting value (defaults to code default)")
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
  sp_root = bootstrap_starpilot_paths(args.starpilot)

  if args.cmd in ("summary", "explain", "paths", "rank", "what-if", "interactions", "sim-real"):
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
    if args.format == "json":
      print(json.dumps(res, indent=2))
    else:
      print(format_query_markdown(args.cmd, res))
    return 1 if "error" in res else 0

  if args.cmd == "audit":
    rep = run_all_graph_audits(starpilot_root=sp_root)
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if rep["passed"] else 1

  if args.cmd == "sweep":
    sweep = run_sensitivity_sweep(
      mode=args.mode,
      trajectories=args.trajectories,
      seed=args.seed,
      starpilot_root=sp_root,
    )
    twins = []
    for idx, rpath in enumerate(args.twin_rlogs):
      twins.append(validate_baseline_twin([rpath], label=f"route_{idx + 1}", starpilot_root=sp_root))
    audit = run_all_graph_audits(
      starpilot_root=sp_root,
      sweep_report=sweep,
      extra_payloads=twins,
    )
    bundle = {
      "schema_version": 1,
      "graph": build_graph_dict(),
      "sweep": sweep,
      "baseline_twins": twins,
      "differential_validations": [],
      "audit": audit,
    }
    _write_json(args.out, bundle)
    if args.html:
      write_workbench_html(bundle, args.html)
    print(json.dumps({
      "audit_passed": audit["passed"],
      "audit_issues": audit["issue_count"],
      "anomalies_count": len(sweep["anomalies"]),
      "twins_count": len(twins),
      "out": str(args.out),
      "html": str(args.html) if args.html else None,
    }, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "validate-twin":
    rep = validate_baseline_twin(
      args.rlogs,
      label=args.label,
      max_segments=args.max_segments,
      max_duration_s=args.max_duration,
      starpilot_root=sp_root,
    )
    audit = run_all_graph_audits(extra_payloads=[rep])
    rep["privacy_passed"] = audit["passed"]
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "validate-diff":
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
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "validate-ab":
    rep = validate_single_drive_ab(
      args.rlogs,
      pair_id=args.pair_id,
      max_duration_s=args.max_duration,
      starpilot_root=sp_root,
    )
    audit = run_all_graph_audits(diff_records=[rep])
    rep["audit_passed"] = audit["passed"]
    if args.out:
      _write_json(args.out, rep)
    print(json.dumps(rep, indent=2))
    return 0 if audit["passed"] else 1

  if args.cmd == "render":
    bundle = json.loads(Path(args.bundle).read_text(encoding="utf-8"))
    out = write_workbench_html(bundle, args.html)
    print(f"Wrote interactive workbench: {out}")
    return 0

  return 2


if __name__ == "__main__":
  raise SystemExit(main())
