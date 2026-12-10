# StarPilot `mazda-ti-port` Development, Preflight & Deploy Workflow

Use this workflow for all production Mazda CX-5 Gen1 TI work in `F:\repos\starpilot` (`mazda-ti-port` branch). See [ARCHITECTURE_SEAMS.md](ARCHITECTURE_SEAMS.md) for process/IPC ownership and seam contracts.

## 0. Pre-Edit & Pre-Commit Seam Discipline
1. **Before editing a cross-cutting feature** (plant capacity, curve authority, standstill, lateral FF, wet grip, lane changes, UI params, SLC, A/B), list all coupled files via `@seam:` tags:
   ```powershell
   python -c "import sys; sys.path.insert(0, r'F:\repos\starpilot'); from openpilot.starpilot.mazda_ti.preflight import parity_enforcement as pe; raise SystemExit(pe.main(['--seam', 'all']))"
   ```
2. **Before committing**, run `--diff-check HEAD` on host Python (where `git` is installed) to verify every edited `# LINT.IfChange` block also updated its paired `# LINT.ThenChange` targets:
   ```powershell
   python -c "import sys; sys.path.insert(0, r'F:\repos\starpilot'); from openpilot.starpilot.mazda_ti.preflight import parity_enforcement as pe; raise SystemExit(pe.main(['--diff-check', 'HEAD']))"
   ```

## 1. Local Docker Preflight (`starpilot-preflight:latest`)
Run the full unfiltered preflight gate (compiles x86_64 `libparams_c.so` & `libsafety.so`, runs all **17 mandatory parity gates** in `test_sim_parity_gates.py` including Layer 2 `LINT.IfChange`/`@seam:`, Layer 3 12-regime `DrivingRegime` registry, and Gate 17 UI↔`values.py`↔`params_keys.h` param-contract & no-monkey-patch check, then `test_preflight_daemons.py`, closed-loop, adversarial, settings, `W1`–`W25` `VirtualCX5World`, `test_rlogs_0034_regressions.py`, `test_cold_start_robustness.py`, curve, software cruise, and lateral suites):
```powershell
docker run --rm -v F:/repos/starpilot:/starpilot -v C:/Temp/preflight_build:/tmp/preflight_build -w /starpilot starpilot-preflight:latest python3 openpilot/starpilot/mazda_ti/preflight/run_preflight.py
```
- **Cache invalidation rule:** Whenever `openpilot/common/params_keys.h` changes, **delete cached `C:\Temp\preflight_build\libparams_c.so`** first so preflight recompiles the updated C++ defaults.
- **Targeted iteration** (pass specific paths after `run_preflight.py`; Pass 1 always enforces all 17 parity gates):
  - Parity gates only: `openpilot/starpilot/mazda_ti/preflight/test_sim_parity_gates.py`
  - Daemon & cereal schema gate: `openpilot/starpilot/mazda_ti/preflight/test_preflight_daemons.py`
  - Full `VirtualCX5World` (`W1`–`W25`): `openpilot/starpilot/mazda_ti/preflight/test_preflight_world.py`
  - Closed-loop regression & cold-start suites: `openpilot/starpilot/mazda_ti/tests/test_rlogs_0034_regressions.py`, `test_cold_start_robustness.py`, `preflight/test_lane_change_matrix.py`
  - Lateral / curve / cruise / UI / A/B / MCP: `openpilot/selfdrive/controls/tests/test_mazda_ti_latcontrol.py`, `openpilot/starpilot/mazda_ti/tests/test_curve_fixes_20261204.py`, `test_mazda_ti_ab.py`, `test_ti_panel_logic.py`, `test_ti_mcp_server.py`, `test_car_hooks.py`, `openpilot/starpilot/car/mazda/tests/test_mazda_redneck_cruise.py`, `openpilot/starpilot/software_cruise/tests/test_software_cruise.py`

## 1b. 3-Model GPU-Parallel ONNX Regression-Diff Gate (Required for Lateral Changes)
Run whenever changing lateral control, `lateral_plant`, `HORIZON_FF`, `d_hat`, lane-change handling, or `world_physics`/`world_runner` (note `--entrypoint python3` on `mazda-sim:gpu`):
```powershell
docker run --rm --gpus all --entrypoint python3 `
  -v F:/repos/starpilot:/starpilot:ro -v F:/repos/openpilot-mazda-ti:/work:ro `
  -v E:/openpilot-mazda-ti-data:/data:ro -v <scratch>:/out `
  -v <scratch>/preflight_build:/tmp/preflight_build:ro mazda-sim:gpu `
  /work/tools/mazda_ti/onnx_parallel_bench.py --models vfof223,fof223,tsf --only-live --pruned-control --provider cuda --out-dir /out --out-prefix <tag>

python F:/repos/openpilot-mazda-ti/tools/mazda_ti/onnx_regression_gate.py `
  --baseline-dir <scratch> --baseline-prefix <baseline_tag> `
  --candidate-dir <scratch> --candidate-prefix <tag>
```
Gate enforces `0` lane crossings, `100%` road completion, `0` off-road events, `0` `ff_opposing_p_on_unwind_ticks`, and tight relative tolerances on `min_clr`, `mean_clr`, `max_exBnc`, `mean_strSD`, and `mean_jrk` across `vfof223`, `fof223`, and `tsf` (`PHASE2B_COLD` & `PHASE2B_WARM`).

## 2. Commit, Push & Safe Comma 3X Deploy
1. **Commit hygiene:**
   - **One repo per commit**; inspect `git status --short` to ensure only intended files are staged.
   - Keep **structural/contract refactors separate from behavioral control-loop rewrites** so real-drive feel attribution stays clean.
   - On Windows with 1Password SSH signing, run `git commit`, `git push`, Docker, and SSH with `BypassSandbox: true`.
2. **Offroad safety check before touching `/data/openpilot`:**
   - Verify `Params().get_bool("IsOffroad") == True` on the Comma 3X first. **Never** fetch, checkout, or restart services if the device is onroad/driving.
3. **Fast-forward `/data/openpilot` & preserve learned state:**
   - `git fetch origin mazda-ti-port && git checkout mazda-ti-port && git merge --ff-only origin/mazda-ti-port`.
   - Never reset dirty compiled binaries unless an SCons rebuild is intended.
   - Always preserve `/data/ti_curve/plant_alpha_learned.json` and confirm `/data/ti_curve/pruned_control.flag == 1` (`spatial_preview.flag` absent).
4. **Mandatory live on-device smoke check** (catches cereal/capnp/venv/tmpfs mismatches before driving):
   Run `/usr/local/venv/bin/python -` with `sys.path` / `PYTHONPATH` including **`/data/openpilot/openpilot`** (required for `cereal`) alongside `/data/openpilot`, `/data/openpilot/opendbc_repo`, and `/data/openpilot/msgq_repo` to verify:
   - `messaging.SubMaster([*SUBMASTER_BASE_SERVICES, *GPS_SERVICES])` (`GPS_SERVICES` from `openpilot.starpilot.gps.source`)
   - `isinstance(MazdaTiControllerHooks._open_mem_params(Params()), TmpfsStore)` (proves tmpfs, not flash!)
   - `ti_curve_plannerd.model_name(Params())` & `OnlineFcRatioLearner(mname, Planner(memory=None).fc_ratio, path=None)`
   - `MazdaTiPrunedController`, `LatControlTorque`, `TiLateralPlant.coulomb_counts()` (including under `LKAS_BLOCK`), `select_target_speed`, and `LIVE_DEPLOY_SMOKE_CHECK_OK`.

## 3. Post-Drive Log Analysis
1. Pull new routes from `/data/media/0/realdata/` throttled near `10 MB/s` into `E:\openpilot-mazda-ti-data\`. Preserve raw logs; keep bulky scratch in `C:` temp.
2. Run the StarPilot post-drive diagnostic tool inside `starpilot-preflight:latest` (never prints GPS/IP/VIN/dongle data):
   ```powershell
   docker run --rm -v F:/repos/starpilot:/starpilot:ro -v F:/repos/openpilot-mazda-ti:/work:ro -v E:/openpilot-mazda-ti-data:/data:ro -w /work starpilot-preflight:latest python3 -m tools.mazda_ti.starpilot_drive_check /data/<route_folder>
   ```
3. Inspect:
   - Straight-road `y_SD`, `p95-p05`, `steer_rate_RMS`, `stuck%`, and `d_hat` / `f_c` stability.
   - B4 3×3 RLS convergence (`alpha_ti_L/R`, `alpha_stock_L/R`, `c_off_L/R`, `b_off`) and live `TiLivePlant` capacity scaling.
   - Curve-exit unwind behavior (`ff_opposing_p_on_unwind_ticks`, saturation, exit bounce).
   - Curve slowing authority (`TiCurvePlan` vs `CurveHost`), MRCC standstill hold/RES behavior, `/data/ti_curve/fc_ratio_learned.json`, and post-curve E2E restore latency.
4. Distinguish command diagnostics from observed physical lane motion and rider confirmation before tuning further.
5. For `param_graph` queries or single-drive `ti_ab` A/B scoring, follow [PARAM_GRAPH.md](PARAM_GRAPH.md).
