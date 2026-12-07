"""Self-contained interactive HTML workbench renderer for the Mazda CX-5 TI Parameter Graph.

Zero external network dependencies (no CDN scripts/styles); safe to open directly via file://.
Runs privacy self-audit before writing so no forbidden fields can ever leak into HTML output.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Mapping

from .graph_audit import audit_privacy


def render_workbench_html(bundle: Mapping[str, Any], *, title: str = "Mazda CX-5 TI Parameter Relationship Workbench") -> str:
  """Render a complete interactive HTML workbench from a combined graph/sweep/validation/audit bundle."""
  priv = audit_privacy(bundle)
  if not priv["passed"]:
    raise ValueError(f"Privacy audit failed before rendering HTML: {priv['issues']}")

  safe_title = html.escape(str(title), quote=True)
  safe_json = json.dumps(bundle, separators=(",", ":")).replace("</", "<\\/")

  return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{safe_title}</title>
<style>
  :root {{
    --bg: #0f141b;
    --panel: #161d27;
    --panel2: #1c2532;
    --border: #2a3648;
    --text: #e6edf3;
    --muted: #8b9bb0;
    --accent: #4ea1ff;
    --pos: #3fb950;
    --neg: #f85149;
    --warn: #d29922;
    --purple: #a371f7;
    --cyan: #39c5cf;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg); color: var(--text); font-size: 13px;
  }}
  header {{
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border);
    flex-wrap: wrap; gap: 10px;
  }}
  header h1 {{ margin: 0; font-size: 16px; font-weight: 600; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge {{
    padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--panel2); border: 1px solid var(--border);
  }}
  .badge.ok {{ border-color: var(--pos); color: var(--pos); }}
  .badge.fail {{ border-color: var(--neg); color: var(--neg); }}
  .badge.warn {{ border-color: var(--warn); color: var(--warn); }}
  nav.tabs {{
    display: flex; gap: 4px; padding: 8px 18px 0; background: var(--panel);
    border-bottom: 1px solid var(--border);
  }}
  nav.tabs button {{
    background: transparent; border: 1px solid transparent; border-bottom: none;
    color: var(--muted); padding: 8px 14px; cursor: pointer; font-weight: 600;
    border-radius: 6px 6px 0 0;
  }}
  nav.tabs button.active {{
    background: var(--bg); color: var(--text); border-color: var(--border);
  }}
  .tab-panel {{ display: none; padding: 14px 18px; }}
  .tab-panel.active {{ display: block; }}
  .controls {{
    display: flex; gap: 12px; align-items: center; flex-wrap: wrap;
    margin-bottom: 12px; padding: 10px 12px; background: var(--panel);
    border: 1px solid var(--border); border-radius: 8px;
  }}
  .controls label {{ color: var(--muted); font-size: 12px; display: flex; align-items: center; gap: 6px; }}
  select, input[type=text] {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 5px; padding: 4px 8px; font-size: 12px;
  }}
  .graph-layout {{
    display: grid; grid-template-columns: 1fr 370px; gap: 14px;
    align-items: start;
  }}
  @media (max-width: 1050px) {{ .graph-layout {{ grid-template-columns: 1fr; }} }}
  .canvas-wrap {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    overflow: auto; min-height: 680px; position: relative;
  }}
  .inspector {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    padding: 14px; max-height: 760px; overflow-y: auto;
  }}
  .inspector h2 {{ margin: 0 0 6px; font-size: 15px; }}
  .inspector h3 {{ margin: 14px 0 6px; font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }}
  .kv {{ display: grid; grid-template-columns: 110px 1fr; gap: 4px 8px; font-size: 12px; margin-bottom: 8px; }}
  .kv .k {{ color: var(--muted); }}
  .bar-row {{ margin: 6px 0; }}
  .bar-label {{ display: flex; justify-content: space-between; font-size: 11px; margin-bottom: 2px; }}
  .bar-track {{ height: 7px; background: var(--panel2); border-radius: 4px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: var(--panel2); color: var(--muted); font-weight: 600; }}
  .card-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 14px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }}
  .card h3 {{ margin: 0 0 8px; font-size: 14px; }}
  .heat {{ display: grid; gap: 3px; margin-top: 8px; }}
  .heat-cell {{ padding: 8px 4px; text-align: center; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .pill {{ display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
  .pill.high, .pill.error, .pill.divergent, .pill.mismatch_flagged {{ background: rgba(248,81,73,0.18); color: var(--neg); }}
  .pill.medium, .pill.moderate, .pill.directional_only, .pill.plant_drifted {{ background: rgba(210,153,34,0.18); color: var(--warn); }}
  .pill.info, .pill.good, .pill.verified, .pill.aligned {{ background: rgba(63,185,80,0.18); color: var(--pos); }}
  .pill.confounded_unqualified, .pill.confounded, .pill.unavailable {{ background: rgba(139,155,176,0.18); color: var(--muted); }}
  .legend {{ display: flex; gap: 14px; font-size: 11px; color: var(--muted); margin-left: auto; }}
  .legend span {{ display: flex; align-items: center; gap: 5px; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
</style>
</head>
<body>
<header>
  <h1>{safe_title}</h1>
  <div class="badges" id="header-badges"></div>
</header>
<nav class="tabs">
  <button class="active" data-tab="graph">1. Relationship Graph</button>
  <button data-tab="interactions">2. Pairwise Interactions</button>
  <button data-tab="simreal">3. Sim-to-Real Validation</button>
  <button data-tab="audit">4. Bug &amp; Self-Audit Triage</button>
</nav>

<section id="tab-graph" class="tab-panel active">
  <div class="controls">
    <label>Regime: <select id="sel-regime"></select></label>
    <label>Autotuners:
      <select id="sel-mode">
        <option value="active">Active (On-Car Realistic)</option>
        <option value="frozen">Frozen (Raw Controller)</option>
      </select>
    </label>
    <label>Focus Metric: <select id="sel-metric"></select></label>
    <label>Search: <input type="text" id="txt-search" placeholder="Filter node id..." /></label>
    <div class="legend">
      <span><i class="dot" style="background:#4ea1ff"></i>Knob</span>
      <span><i class="dot" style="background:#d29922"></i>Plant</span>
      <span><i class="dot" style="background:#a371f7"></i>Hub</span>
      <span><i class="dot" style="background:#39c5cf"></i>Autotuner</span>
      <span><i class="dot" style="background:#3fb950"></i>Metric</span>
    </div>
  </div>
  <div class="graph-layout">
    <div class="canvas-wrap"><svg id="dag-svg" width="980" height="820"></svg></div>
    <div class="inspector" id="inspector">
      <h2>Select a node</h2>
      <p style="color:var(--muted)">Click any parameter, coupling hub, autotuner, or metric in the graph to inspect equations, signed Morris sensitivities, autotuner pushback, and code anchors.</p>
    </div>
  </div>
</section>

<section id="tab-interactions" class="tab-panel">
  <div class="controls">
    <label>Interaction Metric: <select id="sel-int-metric"></select></label>
  </div>
  <div class="card-grid" id="interactions-grid"></div>
</section>

<section id="tab-simreal" class="tab-panel">
  <div id="simreal-content"></div>
</section>

<section id="tab-audit" class="tab-panel">
  <div id="audit-content"></div>
</section>

<script>
const BUNDLE = {safe_json};

function esc(v) {{
  if (v === null || v === undefined) return '';
  return String(v)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}}

// Tab switching
document.querySelectorAll('nav.tabs button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('nav.tabs button').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
  }});
}});

const GRAPH = BUNDLE.graph || (BUNDLE.sweep && BUNDLE.sweep.graph) || {{nodes: [], edges: []}};
const SWEEP = BUNDLE.sweep || {{}};
const REGIMES = SWEEP.regimes || {{}};
const ANOMALIES = SWEEP.anomalies || [];
const INTERACTIONS = SWEEP.interactions || [];
const AUDIT = BUNDLE.audit || null;
const PROVENANCE = BUNDLE.provenance || null;
const TWINS = BUNDLE.baseline_twins || [];
const DIFFS = BUNDLE.differential_validations || [];

const nodeById = Object.fromEntries(GRAPH.nodes.map(n => [n.id, n]));

// Header badges
(() => {{
  const el = document.getElementById('header-badges');
  const hasAudit = Boolean(AUDIT && typeof AUDIT.passed === 'boolean');
  const auditPassed = hasAudit && AUDIT.passed === true;
  const auditCls = !hasAudit ? 'warn' : (auditPassed ? 'ok' : 'fail');
  const auditTxt = !hasAudit ? 'UNKNOWN' : (auditPassed ? 'PASS' : ('FAIL (' + esc(AUDIT.issue_count || 0) + ')'));
  const hiAnom = ANOMALIES.filter(a => a.severity === 'high').length;
  let provBadges = '';
  if (PROVENANCE) {{
    if (PROVENANCE.starpilot_commit) {{
      provBadges += `<span class="badge">StarPilot: ${{esc(PROVENANCE.starpilot_commit)}}</span>`;
    }}
    if (PROVENANCE.generated_at_utc) {{
      provBadges += `<span class="badge">Generated: ${{esc(PROVENANCE.generated_at_utc)}}</span>`;
    }}
  }}
  el.innerHTML = `
    <span class="badge ${{auditCls}}">Graph Self-Audit: ${{auditTxt}}</span>
    <span class="badge ${{hiAnom ? 'warn' : 'ok'}}">High Anomalies: ${{hiAnom}}</span>
    <span class="badge">Nodes: ${{GRAPH.nodes.length}} | Edges: ${{GRAPH.edges.length}}</span>
    <span class="badge">Regimes: ${{Object.keys(REGIMES).length}} | Twins: ${{TWINS.length}} | Diffs: ${{DIFFS.length}}</span>
    ${{provBadges}}
  `;
}})();

// Populate selectors
const selRegime = document.getElementById('sel-regime');
const selMode = document.getElementById('sel-mode');
const selMetric = document.getElementById('sel-metric');
const selIntMetric = document.getElementById('sel-int-metric');
const txtSearch = document.getElementById('txt-search');

const regimeIds = Object.keys(REGIMES);
if (regimeIds.length === 0) {{
  selRegime.innerHTML = '<option value="">(no sweep loaded)</option>';
}} else {{
  regimeIds.forEach(rid => {{
    const opt = document.createElement('option');
    opt.value = rid;
    opt.textContent = REGIMES[rid].label || rid;
    selRegime.appendChild(opt);
  }});
}}

const metricNodes = GRAPH.nodes.filter(n => n.kind === 'metric');
const allOpt = document.createElement('option');
allOpt.value = ''; allOpt.textContent = '(All metrics — structural view)';
selMetric.appendChild(allOpt);
metricNodes.forEach(mn => {{
  const mid = mn.symbol;
  const opt = document.createElement('option');
  opt.value = mid; opt.textContent = mn.label;
  selMetric.appendChild(opt);
  const opt2 = opt.cloneNode(true);
  selIntMetric.appendChild(opt2);
}});
if (selIntMetric.options.length > 0) selIntMetric.value = 'straight_steer_rate_rms';

let selectedNodeId = null;

function nodeColor(kind) {{
  if (kind === 'knob_param' || kind === 'knob_const') return '#4ea1ff';
  if (kind === 'plant_state') return '#d29922';
  if (kind === 'hub') return '#a371f7';
  if (kind === 'autotuner_state') return '#39c5cf';
  return '#3fb950';
}}

function currentMorris() {{
  const rid = selRegime.value;
  const mode = selMode.value;
  if (!rid || !REGIMES[rid] || !REGIMES[rid].modes || !REGIMES[rid].modes[mode]) return {{}};
  return REGIMES[rid].modes[mode].morris || {{}};
}}

function currentBaseline() {{
  const rid = selRegime.value;
  const mode = selMode.value;
  if (!rid || !REGIMES[rid] || !REGIMES[rid].modes || !REGIMES[rid].modes[mode]) return {{}};
  return REGIMES[rid].modes[mode].baseline || {{}};
}}

function renderDAG() {{
  const svg = document.getElementById('dag-svg');
  const q = (txtSearch.value || '').trim().toLowerCase();
  const focusMetric = selMetric.value;
  const morris = currentMorris();
  const base = currentBaseline();

  const col0 = GRAPH.nodes.filter(n => ['knob_param', 'knob_const', 'plant_state'].includes(n.kind));
  const col1 = GRAPH.nodes.filter(n => ['hub', 'autotuner_state'].includes(n.kind));
  const col2 = GRAPH.nodes.filter(n => n.kind === 'metric');

  const rowH = 30;
  const height = Math.max(700, Math.max(col0.length, col1.length, col2.length) * rowH + 60);
  svg.setAttribute('height', String(height));
  svg.setAttribute('width', '980');

  const pos = {{}};
  const place = (arr, x) => {{
    const step = (height - 50) / Math.max(1, arr.length);
    arr.forEach((n, i) => {{ pos[n.id] = {{ x, y: 30 + i * step + step * 0.5 }}; }});
  }};
  place(col0, 120);
  place(col1, 480);
  place(col2, 830);

  let html = `<defs>
    <marker id="arr-pos" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#3fb950"/></marker>
    <marker id="arr-neg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#f85149"/></marker>
    <marker id="arr-neu" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#6e7f96"/></marker>
    <marker id="arr-fb" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#39c5cf"/></marker>
  </defs>`;

  // Edges
  GRAPH.edges.forEach(e => {{
    const p1 = pos[e.src], p2 = pos[e.dst];
    if (!p1 || !p2) return;
    const isSel = selectedNodeId && (e.src === selectedNodeId || e.dst === selectedNodeId);
    const isFb = e.kind === 'feedback_loop';
    let stroke = isFb ? '#39c5cf' : (e.expected_sign > 0 ? '#3fb950' : (e.expected_sign < 0 ? '#f85149' : '#6e7f96'));
    let marker = isFb ? 'url(#arr-fb)' : (e.expected_sign > 0 ? 'url(#arr-pos)' : (e.expected_sign < 0 ? 'url(#arr-neg)' : 'url(#arr-neu)'));
    let op = selectedNodeId ? (isSel ? 0.95 : 0.12) : 0.42;
    let sw = isSel ? 2.4 : 1.25;
    const x1 = p1.x + (p2.x > p1.x ? 95 : (p2.x < p1.x ? -95 : 0));
    const x2 = p2.x + (p2.x > p1.x ? -95 : (p2.x < p1.x ? 95 : 0));
    const mx = (x1 + x2) / 2 + (isFb ? 35 : 0);
    const my = (p1.y + p2.y) / 2 + (isFb ? -24 : 0);
    const dash = isFb ? 'stroke-dasharray="5,3"' : (e.kind === 'limiter' ? 'stroke-dasharray="2,2"' : '');
    html += `<path d="M${{x1}},${{p1.y}} Q${{mx}},${{my}} ${{x2}},${{p2.y}}" fill="none" stroke="${{stroke}}" stroke-width="${{sw}}" opacity="${{op}}" ${{dash}} marker-end="${{marker}}" />`;
  }});

  // Nodes
  GRAPH.nodes.forEach(n => {{
    const p = pos[n.id];
    if (!p) return;
    const matchSearch = !q || n.id.toLowerCase().includes(q) || n.label.toLowerCase().includes(q);
    const isSel = n.id === selectedNodeId;
    let fill = '#1c2532';
    let border = nodeColor(n.kind);
    let badgeText = '';
    if (focusMetric && morris[n.id] && morris[n.id][focusMetric]) {{
      const st = morris[n.id][focusMetric];
      const sc = Math.max(Math.abs(base[focusMetric] || 0), 0.05);
      const rel = st.mu_signed / sc;
      badgeText = (st.mu_signed >= 0 ? '+' : '') + st.mu_signed.toFixed(3);
      if (Math.abs(rel) > 0.08) {{
        fill = st.mu_signed > 0 ? 'rgba(63,185,80,0.22)' : 'rgba(248,81,73,0.22)';
      }}
    }}
    const op = matchSearch ? 1.0 : 0.2;
    const w = 190, h = 23;
    const labelText = esc(String(n.label || '').slice(0, 26));
    const tooltipText = esc(String(n.label || n.id || '') + (n.description ? ' — ' + n.description : ''));
    html += `<g class="node" data-id="${{esc(n.id)}}" style="cursor:pointer" opacity="${{op}}">
      <title>${{tooltipText}}</title>
      <rect x="${{p.x - w/2}}" y="${{p.y - h/2}}" width="${{w}}" height="${{h}}" rx="5" fill="${{fill}}" stroke="${{isSel ? '#ffffff' : border}}" stroke-width="${{isSel ? 2.4 : 1.2}}" />
      <text x="${{p.x - w/2 + 7}}" y="${{p.y + 4}}" fill="#e6edf3" font-size="11">${{labelText}}</text>
      ${{badgeText ? `<text x="${{p.x + w/2 - 6}}" y="${{p.y + 4}}" text-anchor="end" fill="#e6edf3" font-size="10" font-weight="700">${{esc(badgeText)}}</text>` : ''}}
    </g>`;
  }});

  svg.innerHTML = html;
  svg.querySelectorAll('g.node').forEach(g => {{
    g.addEventListener('click', () => {{
      selectedNodeId = (selectedNodeId === g.dataset.id) ? null : g.dataset.id;
      renderDAG();
      renderInspector();
    }});
  }});
}}

function renderInspector() {{
  const el = document.getElementById('inspector');
  if (!selectedNodeId || !nodeById[selectedNodeId]) {{
    el.innerHTML = '<h2>Select a node</h2><p style="color:var(--muted)">Click any node to inspect equations, sensitivities, and autotuner pushback.</p>';
    return;
  }}
  const n = nodeById[selectedNodeId];
  const incoming = GRAPH.edges.filter(e => e.dst === n.id);
  const outgoing = GRAPH.edges.filter(e => e.src === n.id);
  const morris = currentMorris();
  const base = currentBaseline();

  let sensHtml = '';
  if (morris[n.id]) {{
    const rows = Object.entries(morris[n.id])
      .map(([mid, st]) => {{
        const sc = Math.max(Math.abs(base[mid] || 0), 0.05);
        return {{ mid, ...st, norm: st.mu_star / sc }};
      }})
      .sort((a, b) => b.norm - a.norm)
      .slice(0, 10);
    const maxN = Math.max(0.01, ...rows.map(r => r.norm));
    sensHtml = '<h3>Top Morris Sensitivities (' + esc(selRegime.value) + ' / ' + esc(selMode.value) + ')</h3>' + rows.map(r => {{
      const pct = Math.min(100, (r.norm / maxN) * 100);
      const col = r.mu_signed >= 0 ? 'var(--pos)' : 'var(--neg)';
      return `<div class="bar-row">
        <div class="bar-label"><span>${{esc(r.mid)}}</span><span>&mu;=${{r.mu_signed >= 0 ? '+' : ''}}${{r.mu_signed.toFixed(4)}} (&sigma;=${{r.sigma.toFixed(4)}})</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{col}}"></div></div>
      </div>`;
    }}).join('');
  }} else if (n.kind === 'metric') {{
    const mid = n.symbol;
    const rows = Object.entries(morris)
      .filter(([, m]) => m[mid])
      .map(([kid, m]) => ({{ kid, ...m[mid] }}))
      .sort((a, b) => b.mu_star - a.mu_star)
      .slice(0, 10);
    const maxM = Math.max(1e-6, ...rows.map(r => r.mu_star));
    sensHtml = '<h3>Top Driving Knobs (' + esc(selRegime.value) + ' / ' + esc(selMode.value) + ')</h3>' + rows.map(r => {{
      const pct = Math.min(100, (r.mu_star / maxM) * 100);
      const col = r.mu_signed >= 0 ? 'var(--pos)' : 'var(--neg)';
      return `<div class="bar-row">
        <div class="bar-label"><span>${{esc(r.kid)}}</span><span>&mu;=${{r.mu_signed >= 0 ? '+' : ''}}${{r.mu_signed.toFixed(4)}}</span></div>
        <div class="bar-track"><div class="bar-fill" style="width:${{pct}}%;background:${{col}}"></div></div>
      </div>`;
    }}).join('');
  }}

  const edgeList = (arr, dir) => arr.length === 0 ? '<div style="color:var(--muted)">None</div>' : arr.map(e => {{
    const other = esc(dir === 'in' ? e.src : e.dst);
    const sgn = e.expected_sign > 0 ? '+' : (e.expected_sign < 0 ? '-' : '~');
    return `<div style="margin:5px 0;padding:6px;background:var(--panel2);border-radius:5px;">
      <div><strong>${{dir === 'in' ? other + ' &rarr; ' : '&rarr; ' + other}}</strong> <span class="pill info">${{esc(e.kind)}} (${{sgn}})</span></div>
      <div style="color:var(--muted);margin-top:2px;">${{esc(e.mechanism)}}</div>
    </div>`;
  }}).join('');

  el.innerHTML = `
    <h2>${{esc(n.label)}}</h2>
    <p style="color:var(--muted);margin-top:0">${{esc(n.description || '')}}</p>
    <div class="kv">
      <div class="k">ID / Kind</div><div><code>${{esc(n.id)}}</code> (${{esc(n.kind)}})</div>
      <div class="k">Domain</div><div>${{esc(n.domain)}} | Sign: ${{esc(n.sign_convention)}}</div>
      <div class="k">Code Anchor</div><div><code>${{esc(n.module_path || '-')}} :: ${{esc(n.symbol || '-')}}</code></div>
      <div class="k">Default / Range</div><div>${{esc(n.default_value ?? '-')}} ${{esc(n.unit || '')}} [${{esc(n.sweep_low ?? '-')}}, ${{esc(n.sweep_high ?? '-')}}]</div>
    </div>
    ${{sensHtml}}
    <h3>Incoming Edges (${{incoming.length}})</h3>
    ${{edgeList(incoming, 'in')}}
    <h3>Outgoing Edges (${{outgoing.length}})</h3>
    ${{edgeList(outgoing, 'out')}}
  `;
}}

function renderInteractions() {{
  const grid = document.getElementById('interactions-grid');
  const mid = selIntMetric.value;
  if (!INTERACTIONS.length) {{
    grid.innerHTML = '<div class="card">No 2D interaction surfaces in this bundle.</div>';
    return;
  }}
  grid.innerHTML = INTERACTIONS.map(item => {{
    const m = item.metrics && item.metrics[mid];
    if (!m) return `<div class="card"><h3>${{esc(item.knob_a)}} &times; ${{esc(item.knob_b)}}</h3><p style="color:var(--muted)">Metric ${{esc(mid)}} unavailable in ${{esc(item.regime)}}.</p></div>`;
    const flat = m.grid.flat();
    const mn = Math.min(...flat), mx = Math.max(...flat);
    const n = item.ys.length;
    let cells = `<div class="heat" style="grid-template-columns: 70px repeat(${{n}}, 1fr)">`;
    cells += `<div></div>` + item.ys.map(y => `<div style="text-align:center;color:var(--muted);font-size:11px">${{esc(item.knob_b)}}=${{esc(y)}}</div>`).join('');
    item.xs.forEach((x, i) => {{
      cells += `<div style="color:var(--muted);font-size:11px;display:flex;align-items:center">${{esc(x)}}</div>`;
      item.ys.forEach((y, j) => {{
        const v = m.grid[i][j];
        const t = mx > mn ? (v - mn) / (mx - mn) : 0.5;
        const bg = `rgba(${{Math.round(78 + 170 * t)}}, ${{Math.round(180 - 100 * t)}}, ${{Math.round(255 - 180 * t)}}, 0.35)`;
        cells += `<div class="heat-cell" style="background:${{bg}}">${{v.toFixed(4)}}</div>`;
      }});
    }});
    cells += '</div>';
    return `<div class="card">
      <h3>${{esc(item.knob_a)}} &times; ${{esc(item.knob_b)}} <span style="color:var(--muted);font-size:11px">(${{esc(item.regime)}})</span></h3>
      <div class="kv">
        <div class="k">Main S1(${{esc(item.knob_a)}})</div><div>${{(m.s1_a * 100).toFixed(1)}}%</div>
        <div class="k">Main S1(${{esc(item.knob_b)}})</div><div>${{(m.s1_b * 100).toFixed(1)}}%</div>
        <div class="k">Interaction S_int</div><div><strong>${{(m.s_int * 100).toFixed(1)}}%</strong> (span=${{esc(m.span)}})</div>
      </div>
      ${{cells}}
    </div>`;
  }}).join('');
}}

function renderSimReal() {{
  const el = document.getElementById('simreal-content');
  let html = '';
  if (TWINS.length) {{
    html += '<h2>Baseline Digital Twin Calibration (Real Drive vs. VirtualCX5World)</h2>';
    html += TWINS.map(tw => {{
      const p = tw.parity || {{}};
      const fp = tw.fitted_plant || {{}};
      const twinInvalid = Boolean(tw.twin_invalid || p.twin_invalid || p.status === 'twin_invalid');
      const invalidReasons = Array.isArray(p.invalid_reasons) ? p.invalid_reasons : (Array.isArray(tw.invalid_reasons) ? tw.invalid_reasons : []);
      const clipPinned = tw.clip_pinned_fields || fp.clip_pinned_fields || (tw.plant_fit_diagnostics && tw.plant_fit_diagnostics.clip_pinned_fields) || [];
      const invalidDetail = tw.twin_invalid_reason || (invalidReasons.length ? invalidReasons.join('; ') : '');
      const statusBadge = twinInvalid
        ? `<span class="pill error">TWIN INVALID${{invalidDetail ? ': ' + esc(invalidDetail) : ''}}</span>`
        : (p.status ? `<span class="pill ${{p.status === 'scored' ? 'good' : 'medium'}}">${{esc(p.status)}}</span>` : '');
      const clipHtml = (Array.isArray(clipPinned) && clipPinned.length)
        ? `<p><span class="pill medium">Clip-Pinned Plant Fit Fields</span> <code>${{esc(clipPinned.join(', '))}}</code></p>`
        : '';
      const rows = Object.entries(p.per_metric || {{}})
        .filter(([, v]) => v.grade !== 'unavailable')
        .map(([mid, v]) => `<tr><td>${{esc(mid)}}</td><td>${{esc(v.real)}}</td><td>${{esc(v.sim)}}</td><td>${{v.abs_err >= 0 ? '+' : ''}}${{esc(v.abs_err)}}</td><td>${{(v.rel_err * 100).toFixed(1)}}%</td><td><span class="pill ${{esc(v.grade)}}">${{esc(v.grade)}}</span></td></tr>`)
        .join('');
      return `<div class="card" style="margin-bottom:14px">
        <h3>${{esc(tw.label)}} ${{statusBadge}} &mdash; Parity Good/Moderate: ${{esc(p.good_or_moderate_pct)}}% (${{esc(p.good_count)}} good, ${{esc(p.moderate_count)}} mod, ${{esc(p.divergent_count)}} divergent)</h3>
        ${{clipHtml}}
        <p style="color:var(--muted)">Fitted Plant: tau=${{esc(fp.rack_tau_s)}}s, delay=${{esc(fp.steer_delay_s)}}s, stiction=${{esc(fp.rack_stiction_counts)}} counts (kin=${{esc(fp.rack_kinetic_frac)}}), L/R=${{esc(fp.left_gain)}}/${{esc(fp.right_gain)}}, curv_noise=${{esc(fp.curv_noise_std)}} | Track: ${{esc(tw.track_length_m)}} m</p>
        <table><thead><tr><th>Metric</th><th>Real</th><th>Sim</th><th>Sim - Real</th><th>Rel Err</th><th>Grade</th></tr></thead><tbody>${{rows}}</tbody></table>
      </div>`;
    }}).join('');
  }} else {{
    html += '<div class="card" style="margin-bottom:14px">No Baseline Twin validations included yet. Run <code>validate-twin</code> on real StarPilot rlogs.</div>';
  }}

  if (DIFFS.length) {{
    html += '<h2>Differential Parameter-Change Validations (&Delta;sim vs. &Delta;real)</h2>';
    html += DIFFS.map(df => {{
      const rows = Object.entries(df.per_metric || {{}})
        .filter(([, v]) => v.localization !== 'below_noise')
        .map(([mid, v]) => `<tr><td>${{esc(mid)}}</td><td>${{v.delta_real >= 0 ? '+' : ''}}${{esc(v.delta_real)}}</td><td>${{v.delta_sim >= 0 ? '+' : ''}}${{esc(v.delta_sim)}}</td><td>${{v.sign_match ? 'YES' : 'NO'}}</td><td>${{esc(v.gain_ratio ?? '-')}}</td><td><span class="pill ${{esc(v.localization)}}">${{esc(v.localization)}}</span></td></tr>`)
        .join('');
      const summary = df.summary || {{}};
      return `<div class="card" style="margin-bottom:14px">
        <h3>${{esc(df.pair_id)}} <span class="pill ${{esc(df.confidence)}}">${{esc(df.confidence)}}</span> <span class="pill ${{esc(df.confounder_status)}}">${{esc(df.confounder_status)}}</span></h3>
        <p style="color:var(--muted)">Changed: <code>${{esc(JSON.stringify(df.changed_knobs))}}</code> | Sign Agreement: ${{esc(summary.sign_agreement_rate ?? '-')}} | Median Gain Ratio: ${{esc(summary.median_gain_ratio ?? '-')}} | Confounders: ${{esc((df.confounders || []).join(', ') || 'none')}}</p>
        <table><thead><tr><th>Metric</th><th>&Delta;Real</th><th>&Delta;Sim</th><th>Sign Match</th><th>&Delta;Real/&Delta;Sim</th><th>Localization</th></tr></thead><tbody>${{rows || '<tr><td colspan=6 style="color:var(--muted)">All deltas below noise floor.</td></tr>'}}</tbody></table>
      </div>`;
    }}).join('');
  }}
  el.innerHTML = html;
}}

function renderAudit() {{
  const el = document.getElementById('audit-content');
  let provHtml = '';
  if (PROVENANCE) {{
    const digests = Object.entries(PROVENANCE.file_digests || {{}})
      .map(([fn, h]) => `<code>${{esc(fn)}}:${{esc(h)}}</code>`)
      .join(', ');
    provHtml = `
      <h2>Bundle Provenance</h2>
      <div class="card" style="margin-bottom:16px">
        <div class="kv">
          <div class="k">StarPilot Commit</div><div><code>${{esc(PROVENANCE.starpilot_commit || 'unknown')}}</code></div>
          <div class="k">Param-Graph Commit</div><div><code>${{esc(PROVENANCE.param_graph_commit || 'unknown')}}</code></div>
          <div class="k">Generated (UTC)</div><div>${{esc(PROVENANCE.generated_at_utc || 'unknown')}}</div>
          ${{PROVENANCE.last_attached_at_utc ? `<div class="k">Last Attached (UTC)</div><div>${{esc(PROVENANCE.last_attached_at_utc)}}</div>` : ''}}
          ${{digests ? `<div class="k">Key File SHA-256</div><div>${{digests}}</div>` : ''}}
        </div>
      </div>
    `;
  }}

  const checks = Object.entries((AUDIT && AUDIT.checks) || {{}}).map(([k, v]) => `<tr>
    <td><code>${{esc(k)}}</code></td>
    <td><span class="pill ${{v.passed ? 'good' : 'error'}}">${{v.passed ? 'PASS' : 'FAIL'}}</span></td>
    <td>${{(v.issues || []).length}}</td>
    <td>${{esc((v.issues || []).map(i => i.message).join('; ') || 'Clean')}}</td>
  </tr>`).join('');

  const anomRows = ANOMALIES.map(a => `<tr>
    <td><span class="pill ${{esc(a.severity)}}">${{esc(a.severity)}}</span></td>
    <td><code>${{esc(a.kind)}}</code></td>
    <td>${{esc(a.regime || 'all')}}</td>
    <td><code>${{esc(a.knob_id || '-')}}</code></td>
    <td>${{esc(a.message)}}</td>
  </tr>`).join('');

  el.innerHTML = `
    ${{provHtml}}
    <h2>Graph Self-Verification Audits (Finding Bugs in the Graph)</h2>
    <table style="margin-bottom:16px"><thead><tr><th>Audit Check</th><th>Status</th><th>Issues</th><th>Details</th></tr></thead><tbody>${{checks || '<tr><td colspan=4>No audit record in bundle.</td></tr>'}}</tbody></table>
    <h2>Controller &amp; Simulator Anomalies Detected by Sweeps</h2>
    <table><thead><tr><th>Severity</th><th>Anomaly</th><th>Regime</th><th>Knob</th><th>Details</th></tr></thead><tbody>${{anomRows || '<tr><td colspan=5 style="color:var(--muted)">No anomalies detected.</td></tr>'}}</tbody></table>
  `;
}}

selRegime.addEventListener('change', () => {{ renderDAG(); renderInspector(); }});
selMode.addEventListener('change', () => {{ renderDAG(); renderInspector(); }});
selMetric.addEventListener('change', renderDAG);
txtSearch.addEventListener('input', renderDAG);
selIntMetric.addEventListener('change', renderInteractions);

renderDAG();
renderInteractions();
renderSimReal();
renderAudit();
</script>
</body>
</html>
"""


def write_workbench_html(bundle: Mapping[str, Any], out_path: str | Path, *, title: str = "Mazda CX-5 TI Parameter Relationship Workbench") -> Path:
  """Render and write the privacy-audited interactive HTML workbench."""
  html_str = render_workbench_html(bundle, title=title)
  priv_html = audit_privacy(html_str)
  if not priv_html["passed"]:
    raise ValueError(f"Privacy audit failed on rendered HTML: {priv_html['issues']}")
  path = Path(out_path)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(html_str, encoding="utf-8")
  return path
