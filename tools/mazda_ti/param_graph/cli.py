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

  args = parser.parse_args(argv)
  sp_root = bootstrap_starpilot_paths(args.starpilot)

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
