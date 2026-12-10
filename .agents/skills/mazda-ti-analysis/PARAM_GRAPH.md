# Mazda CX-5 TI Parameter Relationship Graph & Agent Query Workflow

Use this reference whenever tuning Mazda CX-5 TI parameters, answering parameter-coupling or wet-road/hydroplaning questions, checking whether `VirtualCX5World` matches reality, or analyzing an on-car `ti_ab` A/B drive.

> **Pruned-mode caveat:** `param_graph` was originally built around the legacy `latcontrol_torque` path (`pruned_control=0`). Active production runs `MazdaTiPrunedController` (`pruned_control.flag = 1`), where legacy `onlineFriction` / `onlineAngleFloor` knobs are inactive. Always run `cli audit` and verify a knob is active in pruned mode before acting on `what-if` or `rank` output.

## 1. Architecture & Capabilities (`tools/mazda_ti/param_graph/`)

- **Canonical Equation-Derived Graph (`graph_spec.py`):** **71 nodes** (`knob_param`, `knob_const`, `plant_state`, `hub`, `autotuner_state`, `metric`) and **83 typed edges** anchored directly to StarPilot source files (`F:\repos\starpilot`) via Python AST verification:
  - **6 Coupling Hubs:** `hub_angle_floor_la` (straight deadzone), `hub_turnin_phase` (turn-in & unwind phase), `hub_torque_budget` (TI torque sum & rate limiters), `hub_speed_authority` (curve slowing & `<45/52 kph` LKAS_BLOCK cliff), `hub_rack_stiction_physics` (Stribeck EPS stiction/lag/asymmetry), and `hub_tire_traction_slip` (tire friction $\mu$, standing-water hydroplaning, asymmetric puddle drag, and 3-stage `TractionGuard`).
  - **3 Online Autotuner Feedback Loops:** `auto_online_friction`, `auto_online_floor`, `auto_online_alpha` (swept both **Active** and **Frozen** to expose autotuner pushback).
  - **33 Standardized 100 Hz Metrics (`common_metrics.py`):** Shared identically by `VirtualCX5World` tick streams and real `rlog.zst` streams (including 0–2 tick async `controlsd -> card` IPC alignment and raw CAN `WHEEL_SPEEDS` fallback).
- **Multi-Regime Sensitivity & 2D Interaction Engine (`sensitivity_sweep.py`):**
  - 5 canonical regimes: `hwy_straight_70`, `commute_twisty_55`, `chained_s_curve_50`, `low_speed_lkas_32`, and `wet_hydroplane_48` (calibrated to `00000026` seg 39 hydroplane float + segs 44/46/47 puddle-drag pulls).
  - Exact 2D ANOVA/Sobol grids (`s1_a`, `s1_b`, `s_int`) and automatic anomaly detectors (`dead_knob`, `sign_flip`, `autotuner_pushback`, `strong_interaction`).
- **Sim-to-Real Validator (`sim_real_validator.py`):**
  - `validate-twin`: Fits `RlogPlantConfig` (including debiased Stribeck stiction + AR(1) vision jitter) and scores baseline parity (`good` / `moderate` / `divergent`).
  - `validate-diff` & `validate-ab`: Scores $\Delta_{\text{sim}}$ vs. $\Delta_{\text{real}}$ with confounder gating (`git_commit_changed`, speed, road load, driving model, stiction drift), wash-in exclusion for single-drive `ti_ab` blocks, and 3-way open-loop command-replay fault localization (`aligned` vs. `sim_physics_or_vision_gap` vs. `controller_or_param_bug`).
- **6 Self-Audits (`graph_audit.py`):** AST code-sync (`audit_code_sync`), DAG topology/orphans/sign hygiene (`audit_topology_and_signs`), privacy gate (`audit_privacy`), sweep mathematical invariants (`audit_sweep_integrity`), and evidence boundary enforcement (`audit_evidence_boundaries`).
- **Offline Interactive HTML Workbench (`render_graph.py`):** `C:\Temp\param_graph\workbench.html` backed by `C:\Temp\param_graph\bundle.json`.

---

## 2. Fast Native-Python Agent Query Tools (Use First — `<0.2 s`, No Docker Needed)

**Do NOT eyeball raw 1 MB `bundle.json` files or guess parameter couplings from memory.** Always query via `tools.mazda_ti.param_graph.cli` (auto-loads `C:\Temp\param_graph\bundle.json`, supports `--bundle <path>` and `--format md|json`, privacy-audited on every call):

```powershell
# 1. Orient: graph size, self-audit status, provenance/staleness warning, hubs, regimes, 2D surfaces, and twin parity
python -m tools.mazda_ti.param_graph.cli summary

# 2. Explain any knob, plant state, hub, autotuner, or metric (code anchor, edges, Active vs Frozen Morris, 2D couplings)
python -m tools.mazda_ti.param_graph.cli explain SteerKP --regime wet_hydroplane_48
python -m tools.mazda_ti.param_graph.cli explain hub_tire_traction_slip

# 3. Trace directed causal mechanisms between any two nodes
python -m tools.mazda_ti.param_graph.cli paths SLIP_WHIP_DAMP_MAX slip_whip_active_pct
python -m tools.mazda_ti.param_graph.cli paths SteerKP curve_min_clearance_m --include-feedback

# 4. Rank top drivers of a target metric in a specific regime (Active or Frozen autotuners)
python -m tools.mazda_ti.param_graph.cli rank slip_whip_active_pct --regime wet_hydroplane_48 --mode active

# 5. What-if estimate for a proposed tuning tweak (linear Morris + automatic pushback, 2D-coupling & evidence warnings)
python -m tools.mazda_ti.param_graph.cli what-if TiSteerDeltaDown --from 15 --to 28 --regime wet_hydroplane_48

# 6. Inspect 2D Sobol interaction surfaces and min/max corner cliffs
python -m tools.mazda_ti.param_graph.cli interactions --regime wet_hydroplane_48 --min-s-int 0.15

# 7. Check which metrics are trusted vs. divergent in sim-to-real twins & differential A/B runs
python -m tools.mazda_ti.param_graph.cli sim-real
```

Use `--format json` when chaining results into scripts or subagents, and `--format md` (default) when synthesizing answers directly.

---

## 3. Mandatory Agent Interpretation & Evidence Guardrails

1. **Audit & check provenance before trusting:** Check `summary` shows `passed=True (issues=0)` and no `stale_bundle_warning` (bundles embed `provenance` with `starpilot_commit`, `generated_at_utc`, and key file SHA-256 digests; `summary` and `sim-real` warn automatically if live StarPilot HEAD diverges). After any StarPilot tuning/controller constant edit, run `python -m tools.mazda_ti.param_graph.cli --starpilot F:/repos/starpilot audit` — AST code-sync catches stale defaults or renamed symbols immediately.
2. **Always check Active vs. Frozen pushback:** Online autotuners (`auto_online_friction`, `auto_online_floor`, `auto_online_alpha`) often absorb or reverse static prior changes (e.g., `PLANT_ANGLE_FLOOR_DEG` on twisty roads). Never recommend a knob change without checking `explain` / `what-if` for `autotuner_pushback`.
3. **Never extrapolate linearly across high `S_int` or high `sigma/mu*`:** When `what-if` warns of nonlinearity or strong 2D coupling, always inspect `interactions` for corner cliffs (for example, `SLIP_WHIP_DAMP_MAX × TiSteerDeltaDown` has a strong sweet spot at `0.50–0.65 × 25–30`, but maxing both to `0.85 × 40` causes a curve push-wide cliff with `S_int = 0.49`).
4. **Separate evidence tiers explicitly:**
   - `what-if`, `rank`, and `interactions` are **closed-loop `VirtualCX5World` simulation** evidence — never present them as proven on-road outcomes.
   - Check live parity via `cli.py sim-real` before relying on any metric: for example, dry rural baseline parity reached `76.7%` (`dry_fof223_seg11_13`), while `straight_chatter_rev_s`, `breaker_active_pct`, and unmodeled wet puddles remain divergent.
   - Never promote `confounded_unqualified` (e.g., `git_commit_changed`, speed/model shift), `plant_drifted` (`stiction_drift > 20 counts`), underpowered (`active_comparisons < 3`), or `qlog_decimated` comparisons to `verified`.
5. **Privacy is non-negotiable:** `audit_privacy` acts as a hard publication gate across queries (JSON and Markdown), sweeps, validations, `attach`, and HTML renders — blocking forbidden fields (`lat`, `lon`, IPv4, dongle IDs, VINs, auth/API tokens) without writing files or leaking values; never bypass it.

---

## 4. Docker Commands (Sweeps, Validation & Self-Verification)

Heavy `VirtualCX5World` sweeps and rlog validations run inside `starpilot-preflight:latest` (cache compiled `libparams_c.so` in `C:/Temp/preflight_build`):

```powershell
# Self-verification & planted-bug canary suite (9 tests: AST sync, cycles, sim=rlog, oracles, TiSteerMax, wet hydroplane)
docker run --rm -e OPENPILOT_PARAMS_LIB=/tmp/preflight_build/libparams_c.so `
  -v F:/repos/openpilot-mazda-ti:/work:ro -v F:/repos/starpilot:/starpilot:ro `
  -v C:/Temp/preflight_build:/tmp/preflight_build:ro -w /work starpilot-preflight:latest `
  python3 -m unittest -v tools.mazda_ti.param_graph.test_param_graph

# Regenerate sweep bundle + offline HTML workbench (--mode quick or full)
docker run --rm -e OPENPILOT_PARAMS_LIB=/tmp/preflight_build/libparams_c.so `
  -v F:/repos/openpilot-mazda-ti:/work:ro -v F:/repos/starpilot:/starpilot:ro `
  -v E:/openpilot-mazda-ti-data:/data:ro -v C:/Temp/param_graph:/out `
  -v C:/Temp/preflight_build:/tmp/preflight_build:ro -w /work starpilot-preflight:latest `
  python3 -m tools.mazda_ti.param_graph.cli sweep --mode quick --out /out/bundle.json --html /out/workbench.html

# Score an on-car single-drive ti_ab A/B experiment (e.g., SteerKP 0.50 vs 0.65)
docker run --rm -e OPENPILOT_PARAMS_LIB=/tmp/preflight_build/libparams_c.so `
  -v F:/repos/openpilot-mazda-ti:/work:ro -v F:/repos/starpilot:/starpilot:ro `
  -v E:/openpilot-mazda-ti-data:/data:ro -v C:/Temp/param_graph:/out `
  -v C:/Temp/preflight_build:/tmp/preflight_build:ro -w /work starpilot-preflight:latest `
  python3 -m tools.mazda_ti.param_graph.cli validate-ab --rlogs /data/<ab_route_folder> --pair-id steerkp_050_065 --max-sim-segments 8 --out /out/ab_result.json

# Attach scored A/B and/or baseline twin JSONs into an existing bundle, re-audit, and re-render HTML (native Python)
python -m tools.mazda_ti.param_graph.cli attach --bundle C:/Temp/param_graph/bundle.json --ab C:/Temp/param_graph/ab_result.json --html C:/Temp/param_graph/workbench.html
```

For full baseline dry and wet-road hydroplaning findings, see [FINDINGS_REPORT.md](../../../tools/mazda_ti/param_graph/FINDINGS_REPORT.md).
