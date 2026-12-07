"""Deterministic, privacy-safe agent query tools for inspecting the Mazda CX-5 TI Parameter Graph & bundles.

Designed so AI agents and engineers can interrogate causal structure, Morris sensitivities (active vs.
frozen autotuner pushback), 2D Sobol interaction cliffs, what-if tuning estimates, and sim-to-real
trust grades consistently in <0.2 s on native Python (no Docker required), without parsing raw 1 MB JSON.
"""
from __future__ import annotations

from collections import defaultdict, deque
import difflib
import inspect
import json
import math
from pathlib import Path
import subprocess
from typing import Any, Mapping, Sequence

from .common_metrics import METRIC_BY_ID
from .graph_audit import audit_privacy
from .graph_spec import ALL_NODES, STRUCTURAL_EDGES, build_graph_dict

DEFAULT_BUNDLE_CANDIDATES: tuple[Path, ...] = (
  Path("C:/Temp/param_graph/bundle.json"),
  Path("/out/bundle.json"),
)
DEFAULT_STARPILOT_CANDIDATES: tuple[Path, ...] = (
  Path("/starpilot"),
  Path("F:/repos/starpilot"),
)


def _detect_live_starpilot_commit(starpilot_root: str | Path | None = None) -> str | None:
  """Best-effort short git SHA of the live StarPilot checkout without mutating sys.path."""
  candidates: list[Path] = []
  if starpilot_root is not None:
    candidates.append(Path(starpilot_root))
  candidates.extend(DEFAULT_STARPILOT_CANDIDATES)
  for root in candidates:
    if not (root / "openpilot").is_dir():
      continue
    try:
      cp = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
      )
      sha = (cp.stdout or "").strip()
      if cp.returncode == 0 and sha:
        return sha
    except Exception:
      continue
  return None


def _check_bundle_staleness(
  bundle: Mapping[str, Any] | None,
  *,
  starpilot_root: str | Path | None = None,
) -> tuple[str | None, str | None]:
  """Compare bundle provenance StarPilot commit against live checkout; return `(warning, live_commit)`."""
  if not bundle:
    return None, None
  prov = bundle.get("provenance")
  if not isinstance(prov, Mapping):
    return None, None
  prov_commit = str(prov.get("starpilot_commit") or "").strip()
  if not prov_commit:
    return None, None
  live_commit = _detect_live_starpilot_commit(starpilot_root)
  if not live_commit:
    return None, None
  p_low = prov_commit.lower()
  l_low = live_commit.lower()
  if not (l_low.startswith(p_low) or p_low.startswith(l_low)):
    return (
      f"Stale bundle: generated against StarPilot commit `{prov_commit}`, "
      f"but live StarPilot HEAD is `{live_commit}`. Regenerate via `cli.py sweep`.",
      live_commit,
    )
  return None, live_commit


def _assess_pushback(
  frozen_mu: float,
  active_mu: float,
  baseline: float | None,
  *,
  metric_id: str = "",
  active_n: int = 4,
  frozen_n: int = 4,
  pushback_ratio_thresh: float = 0.45,
) -> dict[str, Any]:
  """Assess autotuner pushback using `.sensitivity_sweep.compute_pushback_assessment` when available."""
  try:
    from .sensitivity_sweep import compute_pushback_assessment
    res = compute_pushback_assessment(
      active_mu=active_mu,
      frozen_mu=frozen_mu,
      baseline=baseline,
      metric_id=metric_id,
      active_n=active_n,
      frozen_n=frozen_n,
      pushback_ratio_thresh=pushback_ratio_thresh,
    )
    if isinstance(res, Mapping):
      is_pb = bool(res.get("flagged", res.get("is_pushback", False)))
      att = res.get("attenuation")
      rev = bool(res.get("sign_reversed", res.get("reversed_sign", False)))
      return {
        "is_pushback": is_pb,
        "reversed_sign": rev,
        "attenuation": round(float(att), 3) if att is not None else None,
        "reason": res.get("reason"),
      }
  except Exception:
    pass

  scale = max(abs(float(baseline or 0.0)), 0.05)
  if abs(frozen_mu) / scale < 0.08:
    return {"is_pushback": False, "reversed_sign": False, "attenuation": None, "reason": "below_noise_floor"}
  reversed_sign = (frozen_mu * active_mu) < 0.0 and (abs(active_mu) / scale) >= 0.03
  attenuation = 1.0 - (abs(active_mu) / max(abs(frozen_mu), 1e-9))
  is_pb = bool(reversed_sign or attenuation >= pushback_ratio_thresh)
  return {
    "is_pushback": is_pb,
    "reversed_sign": reversed_sign,
    "attenuation": round(attenuation, 3),
    "reason": None,
  }


def resolve_bundle_path(bundle_path: str | Path | None = None) -> Path | None:
  if bundle_path is not None:
    p = Path(bundle_path)
    return p if p.is_file() else None
  for cand in DEFAULT_BUNDLE_CANDIDATES:
    if cand.is_file():
      return cand
  return None


def load_bundle(bundle_path: str | Path | None = None) -> tuple[dict[str, Any] | None, Path | None]:
  """Load a generated parameter-graph JSON bundle if available (returns `(None, None)` if absent)."""
  p = resolve_bundle_path(bundle_path)
  if p is None:
    return None, None
  data = json.loads(p.read_text(encoding="utf-8"))
  return data, p


def _graph_from_bundle_or_spec(bundle: Mapping[str, Any] | None) -> dict[str, Any]:
  if bundle and isinstance(bundle.get("graph"), Mapping) and bundle["graph"].get("nodes"):
    return dict(bundle["graph"])
  return build_graph_dict()


def resolve_node_id(query: str, graph: Mapping[str, Any]) -> tuple[str | None, list[str]]:
  """Resolve exact, metric-prefixed, or case-insensitive node IDs; return fuzzy suggestions on miss."""
  nodes = graph.get("nodes") or []
  all_ids = [str(n["id"]) for n in nodes]
  id_set = set(all_ids)
  q = query.strip()
  if q in id_set:
    return q, []
  if f"metric:{q}" in id_set:
    return f"metric:{q}", []
  low_map = {nid.lower(): nid for nid in all_ids}
  if q.lower() in low_map:
    return low_map[q.lower()], []
  if f"metric:{q.lower()}" in low_map:
    return low_map[f"metric:{q.lower()}"], []
  # Match by symbol name
  for n in nodes:
    if str(n.get("symbol", "")).lower() == q.lower():
      return str(n["id"]), []
  sugg = difflib.get_close_matches(q, all_ids + [nid.replace("metric:", "") for nid in all_ids if nid.startswith("metric:")], n=5, cutoff=0.45)
  return None, sugg


def _resolve_metric_id(metric_query: str) -> tuple[str | None, list[str]]:
  q = metric_query.strip()
  if q.startswith("metric:"):
    q = q.split(":", 1)[1]
  if q in METRIC_BY_ID:
    return q, []
  low_map = {m.lower(): m for m in METRIC_BY_ID}
  if q.lower() in low_map:
    return low_map[q.lower()], []
  return None, difflib.get_close_matches(q, list(METRIC_BY_ID.keys()), n=5, cutoff=0.45)


def _sweep_regimes(bundle: Mapping[str, Any] | None) -> dict[str, Any]:
  if not bundle:
    return {}
  return dict((bundle.get("sweep") or {}).get("regimes") or {})


def _pick_regime(regimes: Mapping[str, Any], regime_id: str | None) -> str | None:
  if not regimes:
    return None
  if regime_id is None:
    return "commute_twisty_55" if "commute_twisty_55" in regimes else next(iter(regimes.keys()))
  if regime_id in regimes:
    return regime_id
  low = {k.lower(): k for k in regimes}
  return low.get(regime_id.lower())


# ---------------------------------------------------------------------------
# 1. Summary
# ---------------------------------------------------------------------------

def summarize_graph_and_bundle(
  bundle: Mapping[str, Any] | None = None,
  *,
  bundle_path: str | Path | None = None,
) -> dict[str, Any]:
  """Compact situational overview of the parameter graph, sweep coverage, audit state, and sim-to-real trust."""
  graph = _graph_from_bundle_or_spec(bundle)
  nodes = graph.get("nodes") or []
  edges = graph.get("edges") or []
  by_kind: dict[str, int] = defaultdict(int)
  for n in nodes:
    by_kind[str(n.get("kind", "unknown"))] += 1

  hubs = [{"id": n["id"], "label": n["label"], "domain": n.get("domain", "")} for n in nodes if n.get("kind") == "hub"]
  autotuners = [{"id": n["id"], "label": n["label"]} for n in nodes if n.get("kind") == "autotuner_state"]

  regimes = _sweep_regimes(bundle)
  audit = (bundle or {}).get("audit") or {}
  anomalies = ((bundle or {}).get("sweep") or {}).get("anomalies") or []
  sev_counts: dict[str, int] = defaultdict(int)
  for a in anomalies:
    sev_counts[str(a.get("severity", "info"))] += 1

  interactions = ((bundle or {}).get("sweep") or {}).get("interactions") or []
  twins = [
    {
      "label": t.get("label"),
      "status": (t.get("parity") or {}).get("status"),
      "good_or_moderate_pct": (t.get("parity") or {}).get("good_or_moderate_pct"),
      "good": (t.get("parity") or {}).get("good_count"),
      "moderate": (t.get("parity") or {}).get("moderate_count"),
      "divergent": (t.get("parity") or {}).get("divergent_count"),
    }
    for t in ((bundle or {}).get("baseline_twins") or [])
  ]
  diffs = [
    {
      "pair_id": d.get("pair_id"),
      "confidence": d.get("confidence"),
      "confounder_status": d.get("confounder_status"),
      "changed_knobs": d.get("changed_knobs"),
    }
    for d in ((bundle or {}).get("differential_validations") or [])
  ]

  stale_warning, live_commit = _check_bundle_staleness(bundle)

  return {
    "evidence_scope": "structural_ast_verified_plus_closed_loop_sim_bundle" if bundle else "structural_graph_only",
    "bundle_loaded": bundle is not None,
    "bundle_path": str(bundle_path) if bundle_path else None,
    "provenance": (bundle or {}).get("provenance"),
    "live_starpilot_commit": live_commit,
    "stale_bundle_warning": stale_warning,
    "node_count": len(nodes),
    "edge_count": len(edges),
    "nodes_by_kind": dict(sorted(by_kind.items())),
    "hubs": hubs,
    "autotuners": autotuners,
    "audit": {
      "passed": audit.get("passed"),
      "issue_count": audit.get("issue_count"),
    } if audit else None,
    "regimes": [
      {"id": rid, "label": rdata.get("label", rid), "init_speed_mph": rdata.get("init_speed_mph")}
      for rid, rdata in regimes.items()
    ],
    "interaction_pairs": [
      {"regime": i.get("regime"), "knob_a": i.get("knob_a"), "knob_b": i.get("knob_b")}
      for i in interactions
    ],
    "anomaly_counts": dict(sev_counts),
    "baseline_twins": twins,
    "differential_validations": diffs,
  }


# ---------------------------------------------------------------------------
# 2. Causal Path Tracer
# ---------------------------------------------------------------------------

def find_causal_paths(
  src_query: str,
  dst_query: str,
  *,
  bundle: Mapping[str, Any] | None = None,
  max_depth: int = 5,
  include_feedback: bool = False,
) -> dict[str, Any]:
  """Find all simple directed causal paths between two nodes (with edge kinds, signs, and AST refs)."""
  graph = _graph_from_bundle_or_spec(bundle)
  src, s_sugg = resolve_node_id(src_query, graph)
  dst, d_sugg = resolve_node_id(dst_query, graph)
  if src is None or dst is None:
    return {
      "error": "unknown_node",
      "src_query": src_query,
      "src_resolved": src,
      "src_suggestions": s_sugg,
      "dst_query": dst_query,
      "dst_resolved": dst,
      "dst_suggestions": d_sugg,
    }

  adj: dict[str, list[dict[str, Any]]] = defaultdict(list)
  for e in graph.get("edges") or []:
    if (not include_feedback) and e.get("kind") == "feedback_loop":
      continue
    adj[str(e["src"])].append(e)

  paths: list[list[dict[str, Any]]] = []
  queue: deque[tuple[str, list[dict[str, Any]], set[str]]] = deque([(src, [], {src})])
  while queue:
    cur, trail, visited = queue.popleft()
    if len(trail) >= max_depth:
      continue
    for e in adj.get(cur, ()):
      nxt = str(e["dst"])
      if nxt in visited:
        continue
      new_trail = trail + [e]
      if nxt == dst:
        paths.append(new_trail)
      else:
        queue.append((nxt, new_trail, visited | {nxt}))

  formatted: list[dict[str, Any]] = []
  for trail in paths:
    sign_prod = 1
    ambiguous = False
    for e in trail:
      es = int(e.get("expected_sign", 0))
      if es == 0:
        ambiguous = True
      else:
        sign_prod *= es
    formatted.append({
      "hops": len(trail),
      "chain": [src] + [str(e["dst"]) for e in trail],
      "composed_structural_sign": 0 if ambiguous else sign_prod,
      "edges": [
        {
          "src": e["src"],
          "dst": e["dst"],
          "kind": e["kind"],
          "sign": e["expected_sign"],
          "mechanism": e["mechanism"],
          "code_ref": e.get("code_ref", ""),
        }
        for e in trail
      ],
    })

  return {
    "src": src,
    "dst": dst,
    "include_feedback": bool(include_feedback),
    "path_count": len(formatted),
    "paths": formatted,
    "note": "Structural sign multiplication across lumped hubs can be regime-dependent; verify against empirical Morris sensitivities via `explain` or `rank`.",
  }


# ---------------------------------------------------------------------------
# 3. Node Explainer (Code Anchor + Topology + Morris Active/Frozen + 2D Cliffs)
# ---------------------------------------------------------------------------

def explain_node(
  node_query: str,
  *,
  bundle: Mapping[str, Any] | None = None,
  regime: str | None = None,
  top_k: int = 8,
) -> dict[str, Any]:
  """Return a complete structural + empirical dossier for any parameter, plant state, hub, autotuner, or metric."""
  graph = _graph_from_bundle_or_spec(bundle)
  nid, sugg = resolve_node_id(node_query, graph)
  if nid is None:
    return {"error": "unknown_node", "query": node_query, "suggestions": sugg}

  node_map = {str(n["id"]): n for n in (graph.get("nodes") or [])}
  node = dict(node_map[nid])
  edges = graph.get("edges") or []
  incoming = [e for e in edges if str(e["dst"]) == nid]
  outgoing = [e for e in edges if str(e["src"]) == nid]

  # Reachable metrics (if knob/plant/hub) or upstream knobs (if metric)
  fwd_adj: dict[str, list[str]] = defaultdict(list)
  rev_adj: dict[str, list[str]] = defaultdict(list)
  for e in edges:
    fwd_adj[str(e["src"])].append(str(e["dst"]))
    rev_adj[str(e["dst"])].append(str(e["src"]))

  def _bfs(start: str, adj: Mapping[str, list[str]], target_kinds: set[str]) -> list[str]:
    seen = {start}
    q = deque([start])
    found: list[str] = []
    while q:
      c = q.popleft()
      for nxt in adj.get(c, ()):
        if nxt in seen:
          continue
        seen.add(nxt)
        if node_map.get(nxt, {}).get("kind") in target_kinds:
          found.append(nxt)
        q.append(nxt)
    return sorted(found)

  regimes = _sweep_regimes(bundle)
  if regime is not None:
    picked_regime = _pick_regime(regimes, regime)
    if picked_regime is None:
      return {
        "error": "unknown_regime",
        "node": nid,
        "query": regime,
        "available_regimes": list(regimes.keys()),
      }
    reg_ids = [picked_regime]
  else:
    reg_ids = list(regimes.keys())

  sensitivities_by_regime: dict[str, Any] = {}
  if node["kind"] in ("knob_param", "knob_const", "plant_state"):
    for rid in reg_ids:
      modes = (regimes.get(rid) or {}).get("modes") or {}
      act_m = ((modes.get("active") or {}).get("morris") or {}).get(nid) or {}
      frz_m = ((modes.get("frozen") or {}).get("morris") or {}).get(nid) or {}
      base_a = (modes.get("active") or {}).get("baseline") or {}
      rows = []
      for mid in sorted(set(act_m.keys()) | set(frz_m.keys())):
        sa = act_m.get(mid) or {}
        sf = frz_m.get(mid) or {}
        scale = max(abs(float(base_a.get(mid) or 0.0)), 0.05)
        mu_a = float(sa.get("mu_signed", 0.0)) if sa else None
        ms_a = float(sa.get("mu_star", 0.0)) if sa else 0.0
        raw_sg_a = sa.get("sigma") if sa else None
        sg_a = float(raw_sg_a) if raw_sg_a is not None else None
        n_a = int(sa.get("n", 0)) if sa else 0
        n_f = int(sf.get("n", 0)) if sf else 0
        mu_f = float(sf.get("mu_signed", 0.0)) if sf else None
        pushback = None
        if mu_a is not None and mu_f is not None:
          pb = _assess_pushback(mu_f, mu_a, base_a.get(mid), metric_id=mid, active_n=n_a, frozen_n=n_f)
          if pb["is_pushback"]:
            pushback = pb["attenuation"]
        rows.append({
          "metric": mid,
          "baseline": base_a.get(mid),
          "active_mu_signed": round(mu_a, 5) if mu_a is not None else None,
          "active_mu_star": round(ms_a, 5),
          "active_sigma": round(sg_a, 5) if sg_a is not None else None,
          "n": n_a,
          "frozen_mu_signed": round(mu_f, 5) if mu_f is not None else None,
          "norm_importance": round(ms_a / scale, 4),
          "autotuner_pushback_attenuation": pushback,
        })
      rows.sort(key=lambda r: -r["norm_importance"])
      if rows:
        sensitivities_by_regime[rid] = rows[:top_k]
  elif node["kind"] == "metric":
    mid = str(node["symbol"])
    for rid in reg_ids:
      r = rank_drivers(mid, bundle=bundle, regime=rid, mode="active", top_k=top_k)
      if r.get("drivers"):
        sensitivities_by_regime[rid] = r["drivers"]

  # Matching 2D interaction surfaces
  rel_interactions = query_interactions(
    bundle=bundle,
    knob=nid if node["kind"] != "metric" else None,
    metric=str(node["symbol"]) if node["kind"] == "metric" else None,
    regime=regime,
    min_s_int=0.05,
    top_k=6,
  ).get("interactions", [])

  # Matching anomalies
  anomalies = [
    a for a in (((bundle or {}).get("sweep") or {}).get("anomalies") or [])
    if a.get("knob_id") == nid or a.get("metric_id") == node.get("symbol")
  ][:8]

  return {
    "evidence_scope": "closed_loop_sim_virtual_cx5_plus_ast_spec",
    "node": node,
    "incoming_edges": [
      {"src": e["src"], "kind": e["kind"], "sign": e["expected_sign"], "mechanism": e["mechanism"], "code_ref": e.get("code_ref", "")}
      for e in incoming
    ],
    "outgoing_edges": [
      {"dst": e["dst"], "kind": e["kind"], "sign": e["expected_sign"], "mechanism": e["mechanism"], "code_ref": e.get("code_ref", "")}
      for e in outgoing
    ],
    "reachable_metrics": _bfs(nid, fwd_adj, {"metric"}) if node["kind"] != "metric" else [],
    "upstream_knobs": _bfs(nid, rev_adj, {"knob_param", "knob_const", "plant_state"}) if node["kind"] == "metric" else [],
    "morris_sensitivities": sensitivities_by_regime,
    "key_2d_interactions": rel_interactions,
    "anomalies": anomalies,
  }


# ---------------------------------------------------------------------------
# 4. Driver Ranking per Metric & Regime
# ---------------------------------------------------------------------------

def rank_drivers(
  metric_query: str,
  *,
  bundle: Mapping[str, Any] | None = None,
  regime: str | None = None,
  mode: str = "active",
  top_k: int = 8,
) -> dict[str, Any]:
  """Rank the parameters and plant states that most strongly drive a target metric in a regime."""
  mid, sugg = _resolve_metric_id(metric_query)
  if mid is None:
    return {"error": "unknown_metric", "query": metric_query, "suggestions": sugg}

  regimes = _sweep_regimes(bundle)
  if not regimes:
    return {"error": "no_sweep_bundle", "metric": mid, "hint": "Generate a bundle via `cli.py sweep` or pass `--bundle`."}
  rid = _pick_regime(regimes, regime)
  if rid is None:
    return {"error": "unknown_regime", "query": regime, "available_regimes": list(regimes.keys())}

  modes = (regimes[rid].get("modes") or {})
  actual_mode = mode
  mode_fallback = False
  warnings: list[str] = []
  if mode in modes and modes[mode]:
    mdata = modes[mode]
  else:
    available_modes = [m for m in ("active", "frozen") if m in modes and modes[m]]
    if not available_modes:
      return {
        "error": "no_mode_data",
        "regime": rid,
        "requested_mode": mode,
        "available_modes": sorted(modes.keys()),
      }
    actual_mode = available_modes[0]
    mdata = modes[actual_mode]
    mode_fallback = True
    warnings.append(
      f"Requested mode {mode!r} is not available in regime {rid!r}; returning {actual_mode!r} mode data instead."
    )
  other_mode = "frozen" if actual_mode == "active" else "active"
  odata = modes.get(other_mode) or {}
  base = (mdata.get("baseline") or {}).get(mid)
  scale = max(abs(float(base or 0.0)), 0.05)

  drivers: list[dict[str, Any]] = []
  for kid, mmap in (mdata.get("morris") or {}).items():
    st = mmap.get(mid)
    if not st:
      continue
    mu = float(st.get("mu_signed", 0.0))
    ms = float(st.get("mu_star", 0.0))
    raw_sg = st.get("sigma")
    sg = float(raw_sg) if raw_sg is not None else None
    n_samples = int(st.get("n", 0))
    if ms <= 1e-7:
      continue
    o_st = ((odata.get("morris") or {}).get(kid) or {}).get(mid)
    o_mu = float(o_st["mu_signed"]) if o_st else None
    nonlin_ratio = (sg / ms) if (sg is not None and ms > 1e-9) else 0.0
    drivers.append({
      "knob_id": kid,
      "mu_signed": round(mu, 5),
      "mu_star": round(ms, 5),
      "sigma": round(sg, 5) if sg is not None else None,
      "n": n_samples,
      "norm_importance": round(ms / scale, 4),
      "nonlinearity_flag": bool(sg is not None and nonlin_ratio > 0.85 and n_samples >= 4),
      f"{other_mode}_mu_signed": round(o_mu, 5) if o_mu is not None else None,
    })

  drivers.sort(key=lambda d: -d["norm_importance"])
  spec = METRIC_BY_ID[mid]
  return {
    "evidence_scope": "closed_loop_sim_virtual_cx5",
    "metric": {
      "id": spec.id,
      "label": spec.label,
      "unit": spec.unit,
      "preference": spec.preference,
      "description": spec.description,
    },
    "regime": rid,
    "regime_label": regimes[rid].get("label", rid),
    "mode": actual_mode,
    "requested_mode": mode,
    "mode_fallback": mode_fallback,
    "warnings": warnings,
    "baseline": base,
    "drivers": drivers[:top_k],
  }


# ---------------------------------------------------------------------------
# 5. 2D Interaction Explorer
# ---------------------------------------------------------------------------

def query_interactions(
  *,
  bundle: Mapping[str, Any] | None = None,
  knob: str | None = None,
  metric: str | None = None,
  regime: str | None = None,
  min_s_int: float = 0.0,
  top_k: int = 12,
) -> dict[str, Any]:
  """Filter and rank 2D ANOVA/Sobol interaction surfaces by interaction variance `s_int`."""
  if not bundle:
    return {"error": "no_sweep_bundle", "interactions": []}
  raw = ((bundle.get("sweep") or {}).get("interactions") or [])
  rows: list[dict[str, Any]] = []

  knob_low = knob.lower() if knob else None
  metric_res = None
  warnings: list[str] = []
  if metric:
    metric_res, m_sugg = _resolve_metric_id(metric)
    if metric_res is None:
      known = sorted(METRIC_BY_ID.keys())
      warn_msg = f"Unknown metric {metric!r}."
      if m_sugg:
        warn_msg += f" Close matches: {', '.join(m_sugg)}."
      warn_msg += f" Known metrics: {', '.join(known)}."
      warnings.append(warn_msg)
      return {
        "evidence_scope": "closed_loop_sim_virtual_cx5",
        "count": 0,
        "interactions": [],
        "warnings": warnings,
        "unknown_metric": metric,
        "suggestions": m_sugg,
        "known_metrics": known,
      }
  reg_low = regime.lower() if regime else None

  for inter in raw:
    rid = str(inter.get("regime", ""))
    ka = str(inter.get("knob_a", ""))
    kb = str(inter.get("knob_b", ""))
    if reg_low and rid.lower() != reg_low:
      continue
    if knob_low and knob_low not in (ka.lower(), kb.lower()):
      continue
    xs = inter.get("xs") or []
    ys = inter.get("ys") or []
    for mid, md in (inter.get("metrics") or {}).items():
      if metric_res and mid != metric_res:
        continue
      s_int = float(md.get("s_int", 0.0))
      span = float(md.get("span", 0.0))
      if s_int < min_s_int or span <= 1e-6:
        continue
      grid = md.get("grid") or []
      # Identify min & max corners so cliffs are immediately obvious to agents
      min_pt = max_pt = None
      for i, row_vals in enumerate(grid):
        for j, val in enumerate(row_vals):
          pt = (float(val), xs[i] if i < len(xs) else i, ys[j] if j < len(ys) else j)
          if min_pt is None or pt[0] < min_pt[0]:
            min_pt = pt
          if max_pt is None or pt[0] > max_pt[0]:
            max_pt = pt
      rows.append({
        "regime": rid,
        "knob_a": ka,
        "knob_b": kb,
        "metric": mid,
        "s1_a": md.get("s1_a"),
        "s1_b": md.get("s1_b"),
        "s_int": round(s_int, 4),
        "span": round(span, 5),
        "xs": xs,
        "ys": ys,
        "min_corner": {ka: min_pt[1], kb: min_pt[2], "value": min_pt[0]} if min_pt else None,
        "max_corner": {ka: max_pt[1], kb: max_pt[2], "value": max_pt[0]} if max_pt else None,
        "grid": grid,
      })

  rows.sort(key=lambda r: (-r["s_int"], -r["span"]))
  return {
    "evidence_scope": "closed_loop_sim_virtual_cx5",
    "count": len(rows[:top_k]),
    "interactions": rows[:top_k],
    "warnings": warnings,
  }


# ---------------------------------------------------------------------------
# 6. What-If Tuning Predictor (Linear Morris + Exact 2D Lookup + Guardrails)
# ---------------------------------------------------------------------------

def predict_change(
  knob_query: str,
  *,
  from_value: float | None = None,
  to_value: float,
  bundle: Mapping[str, Any] | None = None,
  regime: str | None = None,
  mode: str = "active",
  top_k: int = 10,
) -> dict[str, Any]:
  """Estimate directional metric shifts for a proposed knob change with coupling, pushback, and bound warnings."""
  graph = _graph_from_bundle_or_spec(bundle)
  nid, sugg = resolve_node_id(knob_query, graph)
  if nid is None:
    return {"error": "unknown_node", "query": knob_query, "suggestions": sugg}

  node_map = {str(n["id"]): n for n in (graph.get("nodes") or [])}
  node = node_map[nid]
  lo = node.get("sweep_low")
  hi = node.get("sweep_high")
  default_v = node.get("default_value")
  if lo is None or hi is None or float(hi) <= float(lo):
    return {"error": "not_sweepable", "knob_id": nid, "kind": node.get("kind")}

  regimes = _sweep_regimes(bundle)
  rid = _pick_regime(regimes, regime)
  if not regimes or rid is None:
    return {"error": "no_sweep_bundle_or_regime", "knob_id": nid, "available_regimes": list(regimes.keys())}

  reg_data = regimes[rid]
  baseline_inputs = reg_data.get("baseline_inputs") or {}
  if from_value is not None:
    v0 = float(from_value)
  elif nid in baseline_inputs and baseline_inputs[nid] is not None:
    v0 = float(baseline_inputs[nid])
  elif nid in reg_data and isinstance(reg_data[nid], (int, float)) and not isinstance(reg_data[nid], bool):
    v0 = float(reg_data[nid])
  elif default_v is not None:
    v0 = float(default_v)
  else:
    v0 = 0.5 * (float(lo) + float(hi))

  v1 = float(to_value)
  span = float(hi) - float(lo)
  du = (v1 - v0) / span

  warnings: list[str] = []
  if nid == "TiSteerMax" and v1 > 600.0:
    warnings.append(
      f"TiSteerMax={v1} exceeds the 600-count hardware TI ceiling; on-car commands clip at 600 counts so values above 600 have no physical effect."
    )
  if v1 < float(lo) - 1e-9 or v1 > float(hi) + 1e-9:
    warnings.append(f"Target value {v1} is outside swept range [{lo}, {hi}] — extrapolation risk.")

  modes = reg_data.get("modes") or {}
  actual_mode = mode
  mode_fallback = False
  if mode in modes and modes[mode]:
    mdata = modes[mode]
  else:
    available_modes = [m for m in ("active", "frozen") if m in modes and modes[m]]
    if not available_modes:
      return {"error": "no_mode_data", "knob_id": nid, "regime": rid, "requested_mode": mode}
    actual_mode = available_modes[0]
    mdata = modes[actual_mode]
    mode_fallback = True
    warnings.append(
      f"Requested mode {mode!r} is not available in regime {rid!r}; using {actual_mode!r} mode data instead."
    )
  odata = modes.get("frozen" if actual_mode == "active" else "active") or {}
  km = (mdata.get("morris") or {}).get(nid)
  if not km:
    return {
      "error": "knob_not_swept_in_regime",
      "knob_id": nid,
      "regime": rid,
      "hint": "Wet/traction knobs are only swept in wet regimes (e.g. `wet_hydroplane_48`); curve knobs require `curve_enabled=True`.",
    }

  # Collect specific (knob, metric) pairs backed by verified on-road differential A/B evidence
  diffs = ((bundle or {}).get("differential_validations") or [])
  verified_metrics_for_knob: set[str] = set()
  for d in diffs:
    if d.get("confidence") != "verified":
      continue
    if nid not in (d.get("changed_knobs") or {}):
      continue
    for m_id, mv in (d.get("per_metric") or {}).items():
      if isinstance(mv, Mapping) and mv.get("localization") == "aligned":
        verified_metrics_for_knob.add(str(m_id))

  base_metrics = mdata.get("baseline") or {}
  preds: list[dict[str, Any]] = []
  for mid, st in km.items():
    mu = float(st.get("mu_signed", 0.0))
    ms = float(st.get("mu_star", 0.0))
    raw_sg = st.get("sigma")
    sg = float(raw_sg) if raw_sg is not None else 0.0
    n_samples = int(st.get("n", 0))
    base_val = base_metrics.get(mid)
    scale = max(abs(float(base_val or 0.0)), 0.05)
    est_delta = mu * du
    if abs(est_delta) / scale < 0.02 and ms / scale < 0.05:
      continue
    spec = METRIC_BY_ID.get(mid)
    unit_str = spec.unit if spec else ""
    pref = spec.preference if spec else "diagnostic"
    direction_assessment = "neutral"
    if pref == "lower_is_better" and abs(est_delta) > 1e-6:
      direction_assessment = "improves" if est_delta < 0 else "worsens"
    elif pref == "higher_is_better" and abs(est_delta) > 1e-6:
      direction_assessment = "improves" if est_delta > 0 else "worsens"

    o_st = ((odata.get("morris") or {}).get(nid) or {}).get(mid)
    pushback_note = None
    if actual_mode == "active" and o_st:
      f_mu = float(o_st.get("mu_signed", 0.0))
      f_n = int(o_st.get("n", 0))
      pb = _assess_pushback(f_mu, mu, base_val, metric_id=mid, active_n=n_samples, frozen_n=f_n)
      if pb["is_pushback"]:
        att = pb["attenuation"] if pb["attenuation"] is not None else 0.0
        pushback_note = f"autotuner_pushback(frozen_delta={f_mu * du:+.4f}, attenuation={att:.0%})"

    est_new = None
    if base_val is not None:
      raw_new = float(base_val) + est_delta
      if ("%" in unit_str) or mid.endswith("_pct"):
        raw_new = max(0.0, min(100.0, raw_new))
      est_new = round(raw_new, 5)

    preds.append({
      "metric": mid,
      "unit": unit_str,
      "baseline": base_val,
      "estimated_delta": round(est_delta, 5),
      "estimated_new": est_new,
      "assessment": direction_assessment,
      "n": n_samples,
      "nonlinear_or_coupled": bool(ms > 1e-9 and (sg / ms) > 0.85),
      "pushback": pushback_note,
      "rel_impact": round(abs(est_delta) / scale, 4),
      "real_world_ab_verified": mid in verified_metrics_for_knob,
    })

  preds.sort(key=lambda p: -p["rel_impact"])
  top_preds = preds[:top_k]
  if any(p["nonlinear_or_coupled"] for p in top_preds):
    warnings.append("High Morris sigma/mu* on top affected metrics — check 2D interactions before assuming linear scaling.")

  coupled_2d = query_interactions(bundle=bundle, knob=nid, regime=rid, min_s_int=0.12, top_k=5).get("interactions", [])
  partners = sorted({c["knob_b"] if c["knob_a"] == nid else c["knob_a"] for c in coupled_2d})
  if partners:
    warnings.append(f"Strong 2D coupling in {rid} with: {', '.join(partners)}. Inspect paired grid before tuning in isolation.")

  verified_top_metrics = [p["metric"] for p in top_preds if p["real_world_ab_verified"]]
  real_verified = bool(verified_top_metrics)
  if not verified_metrics_for_knob:
    warnings.append(f"No `verified` on-road A/B validation for {nid} in bundle yet — treat as closed-loop sim prediction only.")
  elif not all(p["real_world_ab_verified"] for p in top_preds):
    warnings.append(
      f"Verified on-road A/B evidence for {nid} covers only {sorted(verified_metrics_for_knob)}; "
      "unverified metrics remain closed-loop sim estimates only."
    )

  return {
    "evidence_scope": "closed_loop_sim_linear_morris_approximation",
    "knob_id": nid,
    "from_value": v0,
    "to_value": v1,
    "sweep_bounds": [lo, hi],
    "normalized_step_du": round(du, 4),
    "regime": rid,
    "mode": actual_mode,
    "requested_mode": mode,
    "mode_fallback": mode_fallback,
    "real_world_ab_verified": real_verified,
    "verified_metrics": sorted(verified_metrics_for_knob),
    "warnings": warnings,
    "predicted_effects": top_preds,
    "coupled_2d_surfaces": coupled_2d,
  }


# ---------------------------------------------------------------------------
# 7. Sim-to-Real Trust & Parity Inspector
# ---------------------------------------------------------------------------

def summarize_sim_real_trust(bundle: Mapping[str, Any] | None = None) -> dict[str, Any]:
  """Summarize which simulator metrics match real drives and which remain divergent or unverified."""
  if not bundle:
    return {"error": "no_bundle"}
  twins_out = []
  for tw in (bundle.get("baseline_twins") or []):
    par = tw.get("parity") or {}
    pm = par.get("per_metric") or {}
    good_m = [k for k, v in pm.items() if v.get("grade") == "good"]
    mod_m = [k for k, v in pm.items() if v.get("grade") == "moderate"]
    div_m = [
      {"metric": k, "real": v.get("real"), "sim": v.get("sim"), "rel_err": v.get("rel_err")}
      for k, v in pm.items()
      if v.get("grade") == "divergent"
    ]
    twins_out.append({
      "label": tw.get("label"),
      "status": par.get("status"),
      "twin_invalid": bool(tw.get("twin_invalid") or par.get("twin_invalid") or par.get("status") == "twin_invalid"),
      "invalid_reasons": list(par.get("invalid_reasons") or tw.get("invalid_reasons") or []),
      "clip_pinned_fields": list(
        tw.get("clip_pinned_fields")
        or (tw.get("fitted_plant") or {}).get("clip_pinned_fields")
        or (tw.get("plant_fit_diagnostics") or {}).get("clip_pinned_fields")
        or []
      ),
      "good_or_moderate_pct": par.get("good_or_moderate_pct"),
      "good_metrics": good_m,
      "moderate_metrics": mod_m,
      "divergent_metrics": div_m,
      "fitted_plant": tw.get("fitted_plant"),
    })

  diffs_out = [
    {
      "pair_id": d.get("pair_id"),
      "changed_knobs": d.get("changed_knobs"),
      "confounder_status": d.get("confounder_status"),
      "confounders": d.get("confounders"),
      "confidence": d.get("confidence"),
      "summary": d.get("summary"),
    }
    for d in (bundle.get("differential_validations") or [])
  ]
  stale_warning, live_commit = _check_bundle_staleness(bundle)
  return {
    "provenance": bundle.get("provenance"),
    "live_starpilot_commit": live_commit,
    "stale_bundle_warning": stale_warning,
    "baseline_twins": twins_out,
    "differential_validations": diffs_out,
    "guidance": (
      "Metrics graded `good`/`moderate` in dry baseline twins track real behavior closely; "
      "`divergent` metrics (e.g. neural modelV2 micro-chatter or unmodeled wet puddles) must be "
      "validated via unconfounded on-car `ti_ab` alternation (`validate-ab`) before claiming real-world parity."
    ),
  }


# ---------------------------------------------------------------------------
# 8. Compact Agent-Readable Markdown Formatter
# ---------------------------------------------------------------------------

def format_query_markdown(kind: str, payload: Mapping[str, Any]) -> str:
  """Render any query result into concise, consistent Markdown for LLM agents and humans."""
  priv = audit_privacy(payload)
  if not priv["passed"]:
    raise ValueError(f"Privacy audit blocked query output: {priv['issues']}")

  def _finalize(md_text: str) -> str:
    priv_md = audit_privacy(md_text)
    if not priv_md["passed"]:
      raise ValueError(f"Privacy audit blocked rendered Markdown output: {priv_md['issues']}")
    return md_text

  if "error" in payload:
    return _finalize(f"**Query error (`{payload['error']}`):**\n```json\n{json.dumps(payload, indent=2)}\n```")

  lines: list[str] = []
  if kind == "summary":
    lines.append(f"## Parameter Graph Summary ({payload['node_count']} nodes, {payload['edge_count']} edges)")
    if payload.get("stale_bundle_warning"):
      lines.append(f"- **Warning:** {payload['stale_bundle_warning']}")
    prov = payload.get("provenance")
    if isinstance(prov, Mapping):
      lines.append(
        f"- **Provenance:** StarPilot `{prov.get('starpilot_commit') or 'unknown'}` "
        f"| Generated `{prov.get('generated_at_utc') or 'unknown'}`"
      )
    aud = payload.get("audit")
    if aud:
      lines.append(f"- **Self-Audit:** `passed={aud['passed']}` (`issues={aud['issue_count']}`)")
    lines.append(f"- **Bundle:** `{payload.get('bundle_path') or '(structural spec only)'}`")
    lines.append(f"- **Node counts:** {payload['nodes_by_kind']}")
    lines.append("- **Coupling Hubs:** " + ", ".join(f"`{h['id']}`" for h in payload["hubs"]))
    lines.append("- **Autotuners:** " + ", ".join(f"`{a['id']}`" for a in payload["autotuners"]))
    if payload["regimes"]:
      lines.append("- **Swept Regimes:** " + ", ".join(f"`{r['id']}` ({r['init_speed_mph']} mph)" for r in payload["regimes"]))
    if payload["interaction_pairs"]:
      lines.append("- **2D Surfaces:** " + ", ".join(f"`{p['knob_a']}×{p['knob_b']}`@{p['regime']}" for p in payload["interaction_pairs"]))
    if payload["baseline_twins"]:
      lines.append("- **Baseline Twins:** " + ", ".join(
        f"`{t['label']}`={t['good_or_moderate_pct']}% ({t['good']}g/{t['moderate']}m/{t['divergent']}d)"
        for t in payload["baseline_twins"]
      ))
    return _finalize("\n".join(lines))

  if kind == "explain":
    n = payload["node"]
    lines.append(f"## Node: `{n['id']}` — {n['label']} (`{n['kind']}`, `{n['domain']}`)")
    lines.append(f"- **Description:** {n.get('description', '')}")
    if n.get("module_path"):
      lines.append(f"- **Code Anchor:** `{n['module_path']}:{n.get('symbol', '')}` (`sign={n.get('sign_convention')}`)")
    if n.get("default_value") is not None or n.get("sweep_low") is not None:
      lines.append(f"- **Default / Sweep:** `{n.get('default_value')}` (range `[{n.get('sweep_low')}, {n.get('sweep_high')}]` {n.get('unit', '')})")
    if payload["incoming_edges"]:
      lines.append("\n### Incoming Edges")
      for e in payload["incoming_edges"]:
        lines.append(f"- `{e['src']}` --(`{e['kind']}`, sign `{e['sign']:+d}`)--> `{n['id']}`: {e['mechanism']}")
    if payload["outgoing_edges"]:
      lines.append("\n### Outgoing Edges")
      for e in payload["outgoing_edges"]:
        lines.append(f"- `{n['id']}` --(`{e['kind']}`, sign `{e['sign']:+d}`)--> `{e['dst']}`: {e['mechanism']}")
    if payload["morris_sensitivities"]:
      lines.append("\n### Empirical Morris Sensitivities (Closed-Loop `VirtualCX5World`)")
      for rid, rows in payload["morris_sensitivities"].items():
        lines.append(f"**Regime `{rid}`:**")
        if n["kind"] == "metric":
          lines.append("| Knob | Active `mu` | `mu*` | `sigma` | `n` | Frozen `mu` | Nonlin |")
          lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
          for r in rows:
            sg_str = f"{r['sigma']:.4f}" if isinstance(r.get("sigma"), (int, float)) else "-"
            lines.append(f"| `{r['knob_id']}` | {r['mu_signed']:+.4f} | {r['mu_star']:.4f} | {sg_str} | {r.get('n', '-')} | {r.get('frozen_mu_signed')} | {r['nonlinearity_flag']} |")
        else:
          lines.append("| Metric | Base | Active `mu` | Frozen `mu` | `sigma` | `n` | Pushback |")
          lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
          for r in rows:
            pb = f"{r['autotuner_pushback_attenuation']:.0%}" if r["autotuner_pushback_attenuation"] is not None else "-"
            sg_str = f"{r['active_sigma']:.4f}" if isinstance(r.get("active_sigma"), (int, float)) else "-"
            lines.append(f"| `{r['metric']}` | {r['baseline']} | {r['active_mu_signed']} | {r['frozen_mu_signed']} | {sg_str} | {r.get('n', '-')} | {pb} |")
    if payload["key_2d_interactions"]:
      lines.append("\n### Coupled 2D Interaction Surfaces (`s_int >= 0.05`)")
      for c in payload["key_2d_interactions"]:
        lines.append(f"- `{c['knob_a']} × {c['knob_b']}` on `{c['metric']}` (`{c['regime']}`): `s1_a={c['s1_a']}`, `s1_b={c['s1_b']}`, **`s_int={c['s_int']}`**, `span={c['span']}`")
    return _finalize("\n".join(lines))

  if kind == "paths":
    lines.append(f"## Causal Paths: `{payload['src']}` → `{payload['dst']}` ({payload['path_count']} found)")
    for idx, p in enumerate(payload["paths"], 1):
      sgn = f"{p['composed_structural_sign']:+d}" if p["composed_structural_sign"] != 0 else "regime-dependent"
      lines.append(f"{idx}. **{' → '.join(f'`{x}`' for x in p['chain'])}** (hops={p['hops']}, structural sign: `{sgn}`)")
      for e in p["edges"]:
        lines.append(f"   - `{e['src']} → {e['dst']}` [{e['kind']}, `{e['sign']:+d}`]: {e['mechanism']}")
    lines.append(f"\n> {payload['note']}")
    return _finalize("\n".join(lines))

  if kind == "rank":
    m = payload["metric"]
    lines.append(f"## Top Drivers of `{m['id']}` ({m['label']}, `{m['unit']}`, `{m['preference']}`) in `{payload['regime']}` (`{payload['mode']}`)")
    lines.append(f"- Baseline: `{payload['baseline']}` (evidence: `{payload['evidence_scope']}`)")
    for w in (payload.get("warnings") or []):
      lines.append(f"- **Warning:** {w}")
    lines.append("\n| Knob / Plant State | `mu_signed` | `mu*` | `sigma` | `n` | Norm Impact | Nonlin | Other Mode `mu` |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |")
    other_k = "frozen_mu_signed" if payload["mode"] == "active" else "active_mu_signed"
    for d in payload["drivers"]:
      sg_str = f"{d['sigma']:.4f}" if isinstance(d.get("sigma"), (int, float)) else "-"
      lines.append(f"| `{d['knob_id']}` | {d['mu_signed']:+.4f} | {d['mu_star']:.4f} | {sg_str} | {d.get('n', '-')} | {d['norm_importance']:.3f} | {d['nonlinearity_flag']} | {d.get(other_k)} |")
    return _finalize("\n".join(lines))

  if kind == "what-if":
    lines.append(f"## What-If Estimate: `{payload['knob_id']}` `{payload['from_value']} → {payload['to_value']}` in `{payload['regime']}` (`{payload['mode']}`)")
    lines.append(f"- Evidence: `{payload['evidence_scope']}` | On-road A/B verified: `{payload['real_world_ab_verified']}`")
    for w in payload["warnings"]:
      lines.append(f"- **Warning:** {w}")
    lines.append("\n| Metric | Baseline | Est. Delta | Est. New | Direction | `n` | Coupled? | A/B Verified | Pushback |")
    lines.append("| --- | ---: | ---: | ---: | --- | ---: | --- | --- | --- |")
    for p in payload["predicted_effects"]:
      lines.append(f"| `{p['metric']}` | {p['baseline']} | {p['estimated_delta']:+.4f} | {p['estimated_new']} | {p['assessment']} | {p.get('n', '-')} | {p['nonlinear_or_coupled']} | {p.get('real_world_ab_verified', False)} | {p['pushback'] or '-'} |")
    if payload.get("coupled_2d_surfaces"):
      lines.append("\n### Coupled 2D Grid Corners (Check Before Linear Extrapolation)")
      for c in payload["coupled_2d_surfaces"][:5]:
        lines.append(
          f"- `{c['knob_a']} × {c['knob_b']}` on `{c['metric']}` (`s_int={c['s_int']}`, `span={c['span']}`): "
          f"min=`{c['min_corner']}`, max=`{c['max_corner']}`"
        )
    return _finalize("\n".join(lines))

  if kind == "interactions":
    lines.append(f"## 2D Parameter Interactions ({payload['count']} shown)")
    for w in (payload.get("warnings") or []):
      lines.append(f"- **Warning:** {w}")
    lines.append("| Regime | Pair | Metric | `S1_a` | `S1_b` | `S_int` | Span | Min Corner | Max Corner |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |")
    for c in payload["interactions"]:
      lines.append(
        f"| `{c['regime']}` | `{c['knob_a']} × {c['knob_b']}` | `{c['metric']}` | {c['s1_a']} | {c['s1_b']} | **{c['s_int']}** | {c['span']} | `{c['min_corner']}` | `{c['max_corner']}` |"
      )
    return _finalize("\n".join(lines))

  if kind == "sim-real":
    lines.append("## Sim-to-Real Validation Trust Summary")
    if payload.get("stale_bundle_warning"):
      lines.append(f"- **Warning:** {payload['stale_bundle_warning']}")
    prov = payload.get("provenance")
    if isinstance(prov, Mapping):
      lines.append(
        f"- **Provenance:** StarPilot `{prov.get('starpilot_commit') or 'unknown'}` "
        f"| Generated `{prov.get('generated_at_utc') or 'unknown'}`"
      )
    for tw in payload["baseline_twins"]:
      inv_note = " **[TWIN INVALID]**" if tw.get("twin_invalid") else ""
      lines.append(f"\n### Twin `{tw['label']}`{inv_note} — `{tw['good_or_moderate_pct']}%` good/moderate (`status={tw['status']}`)")
      if tw.get("clip_pinned_fields"):
        lines.append("- **Clip-Pinned Plant Fit Fields:** " + ", ".join(f"`{f}`" for f in tw["clip_pinned_fields"]))
      lines.append(f"- Good ({len(tw['good_metrics'])}): " + ", ".join(f"`{m}`" for m in tw["good_metrics"]))
      lines.append(f"- Moderate ({len(tw['moderate_metrics'])}): " + ", ".join(f"`{m}`" for m in tw["moderate_metrics"]))
      if tw["divergent_metrics"]:
        lines.append("- Divergent: " + ", ".join(f"`{d['metric']}` (real={d['real']}, sim={d['sim']})" for d in tw["divergent_metrics"]))
    if payload["differential_validations"]:
      lines.append("\n### Differential A/B Validations")
      for d in payload["differential_validations"]:
        lines.append(f"- `{d['pair_id']}`: `confidence={d['confidence']}`, `confounder_status={d['confounder_status']}`, knobs=`{d['changed_knobs']}`")
    else:
      lines.append("\n- *No differential A/B validations in this bundle yet — run `cli.py validate-ab` after an on-car `ti_ab` drive.*")
    lines.append(f"\n> {payload['guidance']}")
    return _finalize("\n".join(lines))

  return _finalize(json.dumps(payload, indent=2))
