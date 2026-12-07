# Mazda CX-5 TI Parameter Relationship Graph & Sim-to-Real Workbench

A closed-loop parameter dependency graph, sensitivity sweeper, anomaly detector, and sim-to-real
differential validator for the StarPilot Mazda CX-5 Gen1 TI (`mazda-ti-port`) stack.

## Architecture

| Module | Purpose |
| --- | --- |
| `common_metrics.py` | Single 100 Hz privacy-safe metric engine (33 metrics including wet-road/TractionGuard slip, whip, yaw mismatch) shared identically by `VirtualCX5World` and real `rlog.zst` drives (with raw CAN `WHEEL_SPEEDS` fallback). |
| `graph_spec.py` | Equation-derived typed DAG (`knob_param`, `knob_const`, `plant_state`, `hub` including Hub #6 `hub_tire_traction_slip`, `autotuner_state`, `metric`) with source anchors and expected signs. |
| `graph_audit.py` | Self-verification suite catching bugs **in the graph itself**: AST code-sync, topology/cycles/orphans, sign hygiene, sweep mathematical invariants, evidence boundaries, and privacy leaks. |
| `sensitivity_sweep.py` | Multi-regime `VirtualCX5World` Morris screening (Autotuners Active vs. Frozen, including `wet_hydroplane_48`), 2D ANOVA/Sobol interaction grids, and automatic anomaly detectors (`dead_knob`, `sign_flip`, `autotuner_pushback`, `strong_interaction`). |
| `sim_real_validator.py` | Baseline digital-twin parity against real drives (`fit_plant_from_rlog` including Stribeck breakaway stiction + vision curvature jitter) and differential validation (`Delta_sim` vs. `Delta_real`) with confounder gating and 3-way fault localization. |
| `render_graph.py` | Self-contained offline interactive HTML workbench (zero external CDNs, privacy-audited before write). |
| `query.py` | Fast native-Python (`<0.2 s`, no Docker) agent query engine (`summary`, `explain`, `paths`, `rank`, `what-if`, `interactions`, `sim-real`) returning privacy-audited Markdown or JSON. |
| `test_param_graph.py` | Unit + planted-bug canary test suite covering all 6 graph-verification checks, agent query tools, and real `VirtualCX5World` regression canaries. |

## Fast Native-Python Agent Queries (No Docker Required)

Query the AST-verified graph and latest `C:/Temp/param_graph/bundle.json` directly from Python (`--format md|json`):
```powershell
python -m tools.mazda_ti.param_graph.cli summary
python -m tools.mazda_ti.param_graph.cli explain SteerKP --regime wet_hydroplane_48
python -m tools.mazda_ti.param_graph.cli paths SLIP_WHIP_DAMP_MAX slip_whip_active_pct
python -m tools.mazda_ti.param_graph.cli rank slip_whip_active_pct --regime wet_hydroplane_48
python -m tools.mazda_ti.param_graph.cli what-if TiSteerDeltaDown --from 15 --to 28 --regime wet_hydroplane_48
python -m tools.mazda_ti.param_graph.cli interactions --regime wet_hydroplane_48 --min-s-int 0.15
python -m tools.mazda_ti.param_graph.cli sim-real
```

## Running Inside `starpilot-preflight:latest`

All commands run inside `starpilot-preflight:latest` with `/starpilot` and `/work` mounted (and `/data` mounted for real rlogs). Write bulky outputs to `C:` temp per `tools/mazda_ti/STORAGE.md`.

### 1. Run Self-Verification & Planted-Bug Canaries
```powershell
docker run --rm `
  -v F:/repos/starpilot:/starpilot:ro `
  -v F:/repos/openpilot-mazda-ti:/work:ro `
  -w /work starpilot-preflight:latest `
  python3 -c "import os,sys,subprocess; sys.path.insert(0,'/starpilot/openpilot/starpilot/mazda_ti/preflight'); import run_preflight; lib=run_preflight.ensure_libparams_c(); env=os.environ.copy(); env['OPENPILOT_PARAMS_LIB']=str(lib); env['PYTHONPATH']='/starpilot/openpilot/starpilot/mazda_ti/preflight/shim_py:/starpilot:/starpilot/opendbc_repo:/starpilot/msgq_repo:/work'; raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-v','-o','cache_dir=/tmp/pytest_cache','tools/mazda_ti/param_graph/test_param_graph.py'],env=env))"
```

### 2. Run Quick or Full Sensitivity Sweep + Interactive HTML Workbench
```powershell
docker run --rm `
  -v F:/repos/starpilot:/starpilot:ro `
  -v F:/repos/openpilot-mazda-ti:/work:ro `
  -v E:/openpilot-mazda-ti-data:/data:ro `
  -v C:/Temp/param_graph:/out `
  -w /work starpilot-preflight:latest `
  python3 -c "import os,sys,subprocess; sys.path.insert(0,'/starpilot/openpilot/starpilot/mazda_ti/preflight'); import run_preflight; lib=run_preflight.ensure_libparams_c(); env=os.environ.copy(); env['OPENPILOT_PARAMS_LIB']=str(lib); env['PYTHONPATH']='/starpilot/openpilot/starpilot/mazda_ti/preflight/shim_py:/starpilot:/starpilot/opendbc_repo:/starpilot/msgq_repo:/work'; raise SystemExit(subprocess.call([sys.executable,'-m','tools.mazda_ti.param_graph.cli','sweep','--mode','quick','--out','/out/bundle.json','--html','/out/workbench.html'],env=env))"
```

### 3. Validate Baseline Twin or Differential Parameter Change Against Real Rlogs
- Baseline twin: replace `sweep ...` with `validate-twin --rlogs /data/<route_folder> --label routeA --out /out/twin.json`
- Differential A/B: replace `sweep ...` with `validate-diff --base /data/<route_A> --mod /data/<route_B> --pair-id ab_test --out /out/diff.json`

## Evidence & Privacy Guarantees
- Never reads or emits raw GPS lat/lon, LAN IPs, dongle IDs, VINs, or tokens (`audit_privacy` blocks HTML generation on any violation).
- Confounded (`speed_shift`, `road_load_shift`, `driving_model_changed`) or `plant_drifted` (`stiction_drift > 20 counts`) real pairs are never promoted to `verified`.
