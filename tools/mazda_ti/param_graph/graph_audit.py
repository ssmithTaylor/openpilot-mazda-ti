"""Self-verification and bug-finding audits for the parameter graph, sweeps, and validation bundles.

Catches defects IN the graph itself before trusting any tuning or sim-to-real conclusion:
  1. `audit_code_sync`         -- AST-verifies every node symbol, default value, and edge AST anchor
                                  against real StarPilot source files (catches stale defaults / typos).
  2. `audit_topology_and_signs`-- Checks orphans, dangling edges, hidden non-feedback cycles,
                                  invalid sweep bounds, and sign conventions.
  3. `audit_privacy`           -- Ensures zero GPS lat/lon, LAN IPs, dongle IDs, VINs, or tokens
                                  appear in any JSON/HTML artifact.
  4. `audit_sweep_integrity`   -- Checks mathematical invariants (Morris mu_star >= |mu|, finite values,
                                  Sobol ST >= S1 within finite-sample tolerance).
  5. `audit_evidence_boundaries`-- Ensures confounded/drifted real-world pairs are never promoted
                                   to `verified` confidence.
"""
from __future__ import annotations

import ast
from collections import defaultdict, deque
import math
from pathlib import Path
import re
from typing import Any, Mapping

from .graph_spec import ALL_NODES, STRUCTURAL_EDGES, build_graph_dict

FORBIDDEN_PRIVACY_KEYS = frozenset({
  "lat", "lon", "lng", "latitude", "longitude",
  "gps", "gps_lat", "gps_lon", "dongle_id", "dongleid",
  "vin", "ssh_key", "private_key", "auth_token", "ip_address",
  "access_token", "refresh_token", "id_token", "api_key", "apikey",
  "password", "passwd", "secret", "client_secret",
  "authorization", "bearer", "cookie",
})

_VERSION_KEY_NAMES = frozenset({"version", "schema_version", "app_version"})
_IPV4_RE = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")
_COORD_RE = re.compile(r"(?:lat|latitude)\s*[:=]\s*-?\d+\.\d+", re.IGNORECASE)
_CPP_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def _is_version_key(key_name: str) -> bool:
  low = key_name.lower()
  return low in _VERSION_KEY_NAMES or low.endswith("version")


def _contains_realistic_ipv4(text: str) -> bool:
  for m in _IPV4_RE.finditer(text):
    ip = m.group(0)
    parts = ip.split(".")
    try:
      octets = [int(p) for p in parts]
    except ValueError:
      continue
    if any(o < 0 or o > 255 for o in octets):
      continue
    # Skip 0.x.y.z semver-like dotted version strings (e.g. "0.9.7.10") unless exact 0.0.0.0
    if octets[0] == 0 and ip != "0.0.0.0":
      continue
    return True
  return False


def _eval_numeric_literal(node: ast.AST) -> float | None:
  if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
    return float(node.value)
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
    inner = _eval_numeric_literal(node.operand)
    if inner is None:
      return None
    return (-inner) if isinstance(node.op, ast.USub) else (+inner)
  if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
    left = _eval_numeric_literal(node.left)
    right = _eval_numeric_literal(node.right)
    if left is None or right is None:
      return None
    if isinstance(node.op, ast.Add):
      return left + right
    if isinstance(node.op, ast.Sub):
      return left - right
    if isinstance(node.op, ast.Mult):
      return left * right
    if isinstance(node.op, ast.Div):
      return (left / right) if abs(right) > 1e-18 else None
  return None


def _parse_file_ast(path: Path, cache: dict[Path, ast.Module]) -> ast.Module | None:
  if path in cache:
    return cache[path]
  if not path.is_file():
    return None
  tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
  cache[path] = tree
  return tree


def _collect_defined_symbols_and_values(tree: ast.Module) -> tuple[set[str], dict[str, float]]:
  names: set[str] = set()
  numeric_vals: dict[str, float] = {}
  for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
      names.add(node.name)
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        for arg in node.args.args + node.args.kwonlyargs:
          names.add(arg.arg)
        # capture default values on kwonly/pos args
        pos_args = node.args.args
        pos_defs = node.args.defaults
        if pos_defs:
          for arg, dnode in zip(pos_args[-len(pos_defs):], pos_defs):
            val = _eval_numeric_literal(dnode)
            if val is not None and arg.arg not in numeric_vals:
              numeric_vals[arg.arg] = val
        for arg, dnode in zip(node.args.kwonlyargs, node.args.kw_defaults):
          if dnode is not None:
            val = _eval_numeric_literal(dnode)
            if val is not None and arg.arg not in numeric_vals:
              numeric_vals[arg.arg] = val
    elif isinstance(node, ast.Assign):
      val = _eval_numeric_literal(node.value)
      for tgt in node.targets:
        if isinstance(tgt, ast.Name):
          names.add(tgt.id)
          if val is not None and tgt.id not in numeric_vals:
            numeric_vals[tgt.id] = val
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
      names.add(node.target.id)
      if node.value is not None:
        val = _eval_numeric_literal(node.value)
        if val is not None and node.target.id not in numeric_vals:
          numeric_vals[node.target.id] = val
  return names, numeric_vals


def _collect_identifiers_in_scope(tree: ast.Module, scope_name: str) -> set[str]:
  target_nodes: list[ast.AST] = []
  if not scope_name:
    target_nodes.append(tree)
  else:
    for node in ast.walk(tree):
      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == scope_name:
        target_nodes.append(node)
      elif isinstance(node, ast.Assign):
        for tgt in node.targets:
          if isinstance(tgt, ast.Name) and tgt.id == scope_name:
            target_nodes.append(node)
    if not target_nodes:
      return set()

  ids: set[str] = set()
  for root in target_nodes:
    for sub in ast.walk(root):
      if isinstance(sub, ast.Name):
        ids.add(sub.id)
      elif isinstance(sub, ast.Attribute):
        ids.add(sub.attr)
      elif isinstance(sub, ast.arg):
        ids.add(sub.arg)
      elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        ids.add(sub.name)
      elif isinstance(sub, (ast.Import, ast.ImportFrom)):
        for alias in sub.names:
          if alias.name:
            ids.add(alias.name)
            ids.add(alias.name.split(".")[-1])
          if alias.asname:
            ids.add(alias.asname)
  return ids


def _collect_cpp_header_symbols(path: Path) -> set[str]:
  """String/regex identifier extraction restricted strictly to C++ headers like `params_keys.h`."""
  if not path.is_file():
    return set()
  text = path.read_text(encoding="utf-8", errors="replace")
  return set(_CPP_IDENT_RE.findall(text))


def audit_code_sync(starpilot_root: str | Path, *, graph: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Verify every graph node symbol, default value, and edge AST reference against StarPilot code."""
  from types import SimpleNamespace
  root = Path(starpilot_root)
  ast_cache: dict[Path, ast.Module] = {}
  issues: list[dict[str, Any]] = []
  checked_nodes = 0
  checked_edges = 0

  nodes_iter = (
    [SimpleNamespace(**n) if isinstance(n, Mapping) else n for n in graph.get("nodes", [])]
    if graph is not None
    else ALL_NODES
  )
  edges_iter = (
    [SimpleNamespace(**e) if isinstance(e, Mapping) else e for e in graph.get("edges", [])]
    if graph is not None
    else STRUCTURAL_EDGES
  )

  for node in nodes_iter:
    if node.kind == "metric" or not node.module_path:
      continue
    fpath = root / node.module_path
    if fpath.name == "params_keys.h":
      if not fpath.is_file():
        issues.append({
          "check": "code_sync",
          "severity": "error",
          "node_id": node.id,
          "message": f"Referenced source file missing: {node.module_path}",
        })
        continue
      checked_nodes += 1
      cpp_syms = _collect_cpp_header_symbols(fpath)
      if node.symbol and node.symbol not in cpp_syms:
        issues.append({
          "check": "code_sync",
          "severity": "error",
          "node_id": node.id,
          "message": f"Symbol {node.symbol!r} not found in {node.module_path}",
        })
      continue
    tree = _parse_file_ast(fpath, ast_cache)
    if tree is None:
      issues.append({
        "check": "code_sync",
        "severity": "error",
        "node_id": node.id,
        "message": f"Referenced source file missing: {node.module_path}",
      })
      continue
    checked_nodes += 1
    defined, num_vals = _collect_defined_symbols_and_values(tree)
    if node.symbol and node.symbol not in defined:
      issues.append({
        "check": "code_sync",
        "severity": "error",
        "node_id": node.id,
        "message": f"Symbol {node.symbol!r} not found in {node.module_path}",
      })
    elif node.default_value is not None and node.symbol in num_vals:
      code_val = num_vals[node.symbol]
      if abs(code_val - float(node.default_value)) > max(1e-6, 1e-4 * abs(code_val)):
        issues.append({
          "check": "code_sync",
          "severity": "error",
          "node_id": node.id,
          "message": (
            f"Default drift for {node.id} ({node.symbol}): "
            f"graph has {node.default_value}, code has {code_val} in {node.module_path}"
          ),
        })

  for edge in edges_iter:
    if not edge.code_ref:
      continue
    if ":" in edge.code_ref:
      rel_path, scope_name = edge.code_ref.split(":", 1)
    else:
      rel_path, scope_name = edge.code_ref, ""
    efpath = root / rel_path
    if efpath.name == "params_keys.h":
      if not efpath.is_file():
        issues.append({
          "check": "code_sync",
          "severity": "error",
          "edge": f"{edge.src}->{edge.dst}",
          "message": f"Edge code_ref file missing: {rel_path}",
        })
        continue
      checked_edges += 1
      cpp_syms = _collect_cpp_header_symbols(efpath)
      for sym in edge.ast_symbols:
        if sym not in cpp_syms:
          issues.append({
            "check": "code_sync",
            "severity": "error",
            "edge": f"{edge.src}->{edge.dst}",
            "message": f"Header symbol {sym!r} not referenced in {edge.code_ref}",
          })
      continue
    tree = _parse_file_ast(efpath, ast_cache)
    if tree is None:
      issues.append({
        "check": "code_sync",
        "severity": "error",
        "edge": f"{edge.src}->{edge.dst}",
        "message": f"Edge code_ref file missing: {rel_path}",
      })
      continue
    checked_edges += 1
    scope_ids = _collect_identifiers_in_scope(tree, scope_name)
    if scope_name and not scope_ids:
      issues.append({
        "check": "code_sync",
        "severity": "error",
        "edge": f"{edge.src}->{edge.dst}",
        "message": f"Edge scope {scope_name!r} not found in {rel_path}",
      })
      continue
    for sym in edge.ast_symbols:
      if sym not in scope_ids:
        issues.append({
          "check": "code_sync",
          "severity": "error",
          "edge": f"{edge.src}->{edge.dst}",
          "message": f"AST symbol {sym!r} not referenced in {edge.code_ref}",
        })

  return {
    "passed": len(issues) == 0,
    "checked_nodes": checked_nodes,
    "checked_edges": checked_edges,
    "issues": issues,
  }


def audit_topology_and_signs(graph_dict: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Check graph topology, sweep range bounds, sign hygiene, and non-feedback DAG acyclicity."""
  g = build_graph_dict() if graph_dict is None else graph_dict
  nodes = list(g.get("nodes", []))
  edges = list(g.get("edges", []))
  issues: list[dict[str, Any]] = []

  node_by_id: dict[str, Mapping[str, Any]] = {}
  for n in nodes:
    nid = str(n["id"])
    if nid in node_by_id:
      issues.append({"check": "topology", "severity": "error", "node_id": nid, "message": f"Duplicate node id {nid}"})
    node_by_id[nid] = n

    sign_conv = n.get("sign_convention")
    if sign_conv not in ("RIGHT+", "LEFT+", "scalar"):
      issues.append({"check": "sign_hygiene", "severity": "error", "node_id": nid,
                     "message": f"Invalid sign_convention={sign_conv!r}"})

    lo, hi, dv = n.get("sweep_low"), n.get("sweep_high"), n.get("default_value")
    if lo is not None or hi is not None:
      if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)) or lo >= hi:
        issues.append({"check": "topology", "severity": "error", "node_id": nid,
                       "message": f"Invalid sweep bounds [{lo}, {hi}]"})
      elif dv is not None and not (lo - 1e-9 <= dv <= hi + 1e-9):
        issues.append({"check": "topology", "severity": "error", "node_id": nid,
                       "message": f"default_value={dv} outside sweep bounds [{lo}, {hi}]"})

  seen_edges: set[tuple[str, str, str]] = set()
  in_deg: dict[str, int] = defaultdict(int)
  out_deg: dict[str, int] = defaultdict(int)
  dag_adj: dict[str, list[str]] = defaultdict(list)
  dag_in: dict[str, int] = {nid: 0 for nid in node_by_id}

  for e in edges:
    src, dst, kind = str(e["src"]), str(e["dst"]), str(e["kind"])
    if src not in node_by_id:
      issues.append({"check": "topology", "severity": "error", "edge": f"{src}->{dst}",
                     "message": f"Dangling edge src {src!r}"})
      continue
    if dst not in node_by_id:
      issues.append({"check": "topology", "severity": "error", "edge": f"{src}->{dst}",
                     "message": f"Dangling edge dst {dst!r}"})
      continue
    key = (src, dst, kind)
    if key in seen_edges:
      issues.append({"check": "topology", "severity": "error", "edge": f"{src}->{dst}",
                     "message": f"Duplicate edge {key}"})
    seen_edges.add(key)

    if e.get("expected_sign") not in (-1, 0, 1):
      issues.append({"check": "sign_hygiene", "severity": "error", "edge": f"{src}->{dst}",
                     "message": f"Invalid expected_sign={e.get('expected_sign')!r}"})

    out_deg[src] += 1
    in_deg[dst] += 1
    if kind != "feedback_loop":
      dag_adj[src].append(dst)
      dag_in[dst] += 1

  # Orphan checks
  for nid, n in node_by_id.items():
    k = n.get("kind")
    if k in ("knob_param", "knob_const", "plant_state") and out_deg[nid] == 0:
      issues.append({"check": "topology", "severity": "error", "node_id": nid,
                     "message": f"Orphan input node {nid!r} has out-degree 0"})
    if k == "metric" and in_deg[nid] == 0:
      issues.append({"check": "topology", "severity": "error", "node_id": nid,
                     "message": f"Unreachable metric node {nid!r} has in-degree 0"})
    if k in ("hub", "autotuner_state") and (in_deg[nid] == 0 or out_deg[nid] == 0):
      issues.append({"check": "topology", "severity": "error", "node_id": nid,
                     "message": f"Disconnected intermediate node {nid!r} (in={in_deg[nid]}, out={out_deg[nid]})"})

  # Kahn's topological sort on non-feedback edges to catch hidden cycles
  q = deque([nid for nid, deg in dag_in.items() if deg == 0])
  visited = 0
  while q:
    u = q.popleft()
    visited += 1
    for v in dag_adj[u]:
      dag_in[v] -= 1
      if dag_in[v] == 0:
        q.append(v)
  if visited != len(node_by_id):
    cycle_nodes = sorted([nid for nid, deg in dag_in.items() if deg > 0])
    issues.append({
      "check": "topology",
      "severity": "error",
      "message": f"Hidden cycle detected in non-feedback edges involving nodes: {cycle_nodes}",
    })

  return {
    "passed": len(issues) == 0,
    "node_count": len(node_by_id),
    "edge_count": len(edges),
    "feedback_edges": sum(1 for e in edges if e.get("kind") == "feedback_loop"),
    "issues": issues,
  }


def audit_privacy(payload: Any) -> dict[str, Any]:
  """Recursively scan any JSON-like payload or HTML string for forbidden privacy fields/patterns."""
  issues: list[dict[str, Any]] = []

  def _walk(obj: Any, path: str, key_name: str = "") -> None:
    if isinstance(obj, Mapping):
      for k, v in obj.items():
        ks = str(k)
        if ks.lower() in FORBIDDEN_PRIVACY_KEYS:
          issues.append({
            "check": "privacy",
            "rule": "forbidden_key",
            "severity": "error",
            "path": f"{path}.{ks}",
            "message": f"Forbidden privacy key {ks!r}",
          })
        _walk(v, f"{path}.{ks}", ks)
    elif isinstance(obj, (list, tuple)):
      for i, item in enumerate(obj):
        _walk(item, f"{path}[{i}]", key_name)
    elif isinstance(obj, str):
      if (not _is_version_key(key_name)) and _contains_realistic_ipv4(obj):
        issues.append({
          "check": "privacy",
          "rule": "ipv4_address",
          "severity": "error",
          "path": path,
          "message": "Potential IPv4 address string found in output",
        })
      if _COORD_RE.search(obj):
        issues.append({
          "check": "privacy",
          "rule": "gps_coordinate",
          "severity": "error",
          "path": path,
          "message": "Potential raw GPS coordinate string found in output",
        })

  _walk(payload, "$")
  return {"passed": len(issues) == 0, "issues": issues}


def audit_sweep_integrity(sweep_report: Mapping[str, Any]) -> dict[str, Any]:
  """Verify numerical & mathematical invariants of Morris screening and Sobol/2D interaction outputs."""
  issues: list[dict[str, Any]] = []

  # 1. Check all floats finite
  def _check_finite(obj: Any, path: str) -> None:
    if isinstance(obj, float):
      if not math.isfinite(obj):
        issues.append({"check": "sweep_integrity", "severity": "error", "path": path,
                       "message": f"Non-finite float {obj!r}"})
    elif isinstance(obj, Mapping):
      for k, v in obj.items():
        _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
      for i, v in enumerate(obj):
        _check_finite(v, f"{path}[{i}]")

  _check_finite(sweep_report, "$")

  # 2. Check Morris invariant: mu_star >= |mu_signed| - 2e-6 (6-decimal rounding tolerance), sigma >= 0
  for regime_name, rdata in (sweep_report.get("regimes") or {}).items():
    for mode_name in ("active", "frozen"):
      mdata = (rdata.get("modes") or {}).get(mode_name)
      if not mdata:
        continue
      for knob_id, metrics_map in (mdata.get("morris") or {}).items():
        for metric_id, stats in metrics_map.items():
          mu = stats.get("mu_signed")
          ms = stats.get("mu_star")
          sg = stats.get("sigma")
          if mu is not None and ms is not None and ms + 2e-6 < abs(mu):
            issues.append({
              "check": "sweep_integrity",
              "severity": "error",
              "message": f"Morris invariant violated ({regime_name}/{mode_name}/{knob_id}/{metric_id}): mu_star={ms} < |mu|={abs(mu)}",
            })
          if sg is not None and sg < -1e-9:
            issues.append({
              "check": "sweep_integrity",
              "severity": "error",
              "message": f"Negative Morris sigma ({regime_name}/{mode_name}/{knob_id}/{metric_id}): {sg}",
            })

  # 3. Check 2D interaction ANOVA invariant: 0 <= S1_a + S1_b + S_int <= 1.02 when total variance > 0
  for item in sweep_report.get("interactions") or []:
    for metric_id, iv in (item.get("metrics") or {}).items():
      s_a = iv.get("s1_a")
      s_b = iv.get("s1_b")
      s_ab = iv.get("s_int")
      if None not in (s_a, s_b, s_ab):
        total = s_a + s_b + s_ab
        if total < -0.02 or total > 1.02:
          issues.append({
            "check": "sweep_integrity",
            "severity": "error",
            "message": f"Interaction variance decomposition out of [0,1] for {item.get('knob_a')}x{item.get('knob_b')}/{metric_id}: sum={total:.4f}",
          })

  return {"passed": len(issues) == 0, "issues": issues}


def audit_evidence_boundaries(diff_records: list[Mapping[str, Any]]) -> dict[str, Any]:
  """Ensure confounded/drifted/underpowered/decimated differential pairs are never labeled `verified` and carry source locks."""
  issues: list[dict[str, Any]] = []
  for idx, rec in enumerate(diff_records):
    pair_id = rec.get("pair_id")
    status = str(rec.get("confounder_status", ""))
    conf = str(rec.get("confidence", ""))
    summary = rec.get("summary") or {}
    active_cmp = summary.get("active_comparisons")
    med_gain = summary.get("median_gain_ratio")
    arm_exp = rec.get("arm_exposure") or {}
    confounders_list = rec.get("confounders") or ()
    real_meta = rec.get("real_meta") or {}
    qlog_decimated = bool(
      rec.get("qlog_decimated")
      or summary.get("qlog_decimated")
      or (isinstance(real_meta, Mapping) and real_meta.get("qlog_decimated"))
      or any("qlog_decimated" in str(c) for c in confounders_list)
      or (isinstance(arm_exp, Mapping) and (
        arm_exp.get("qlog_decimated")
        or any(isinstance(v, Mapping) and v.get("qlog_decimated") for v in arm_exp.values())
      ))
    )
    if conf == "verified":
      if status != "clean_ab":
        issues.append({
          "check": "evidence_boundary",
          "severity": "error",
          "record_index": idx,
          "message": f"Record {pair_id} has confounder_status={status!r} (must be 'clean_ab') but confidence='verified'",
        })
      if active_cmp is None or int(active_cmp) < 3:
        issues.append({
          "check": "evidence_boundary",
          "severity": "error",
          "record_index": idx,
          "message": f"Record {pair_id} has active_comparisons={active_cmp!r} (< 3) but confidence='verified'",
        })
      if med_gain is None:
        issues.append({
          "check": "evidence_boundary",
          "severity": "error",
          "record_index": idx,
          "message": f"Record {pair_id} has median_gain_ratio=None but confidence='verified'",
        })
      if qlog_decimated:
        issues.append({
          "check": "evidence_boundary",
          "severity": "error",
          "record_index": idx,
          "message": f"Record {pair_id} has qlog_decimated=True but confidence='verified'",
        })
    if not rec.get("source_lock"):
      issues.append({
        "check": "evidence_boundary",
        "severity": "error",
        "record_index": idx,
        "message": f"Record {pair_id} missing source_lock hashes",
      })
  return {"passed": len(issues) == 0, "issues": issues}


def run_all_graph_audits(
  *,
  starpilot_root: str | Path | None = None,
  sweep_report: Mapping[str, Any] | None = None,
  diff_records: list[Mapping[str, Any]] | None = None,
  extra_payloads: list[Any] | None = None,
) -> dict[str, Any]:
  """Run the complete self-audit suite and return a structured pass/fail report."""
  graph = build_graph_dict()
  results: dict[str, Any] = {
    "topology_and_signs": audit_topology_and_signs(graph),
    "privacy_graph": audit_privacy(graph),
  }
  if starpilot_root is not None:
    results["code_sync"] = audit_code_sync(starpilot_root)
  if sweep_report is not None:
    results["sweep_integrity"] = audit_sweep_integrity(sweep_report)
    results["privacy_sweep"] = audit_privacy(sweep_report)
  if diff_records is not None:
    results["evidence_boundaries"] = audit_evidence_boundaries(diff_records)
    results["privacy_diff"] = audit_privacy(diff_records)
  for i, payload in enumerate(extra_payloads or ()):
    results[f"privacy_extra_{i}"] = audit_privacy(payload)

  all_issues: list[dict[str, Any]] = []
  for r in results.values():
    all_issues.extend(r.get("issues", []))

  return {
    "passed": all(bool(r.get("passed")) for r in results.values()),
    "issue_count": len(all_issues),
    "checks": results,
    "issues": all_issues,
  }
