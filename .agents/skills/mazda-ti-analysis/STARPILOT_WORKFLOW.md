# StarPilot `mazda-ti-port` Development, Preflight & Deploy Workflow

Use this workflow for all production Mazda CX-5 Gen1 TI work in `F:\repos\starpilot` (`mazda-ti-port` branch).

## 1. Local Docker Preflight (`starpilot-preflight:latest`)
Run the full preflight gate (compiles x86_64 `libparams_c.so` in `/tmp`, runs `test_preflight_daemons.py`, closed-loop, adversarial, settings, `W1`–`W15` `VirtualCX5World`, curve, software cruise, and lateral tests):
```powershell
docker run --rm -v F:/repos/starpilot:/starpilot:ro starpilot-preflight:latest python3 /starpilot/openpilot/starpilot/mazda_ti/preflight/run_preflight.py
```
For targeted iteration, pass specific test paths after `run_preflight.py`:
- Daemon & cereal schema gate: `openpilot/starpilot/mazda_ti/preflight/test_preflight_daemons.py`
- Closed-loop lateral/cruise: `openpilot/starpilot/mazda_ti/preflight/test_preflight_closed_loop.py`
- Full `VirtualCX5World` (`W1`–`W15`, Stribeck stiction, 1 Hz GPS, offline maps): `openpilot/starpilot/mazda_ti/preflight/test_preflight_world.py`
- Lateral plant & autotuner unit tests: `openpilot/selfdrive/controls/tests/test_mazda_ti_latcontrol.py`
- Curve fixes & `OnlineFcRatioLearner`: `openpilot/starpilot/mazda_ti/tests/test_curve_fixes_20261204.py`
- Software cruise & E2E recovery: `openpilot/starpilot/software_cruise/tests/test_software_cruise.py`

When changing online autotuning or lateral physics, run a multi-regime long-route simulation with Stribeck stiction (`rack_stiction_counts` = `45`, `75`, `105`, and mid-drive drift `105 → 40`) to verify convergence, zero chatter, and zero lane crossings.

## 2. Commit, Push & Deploy to Comma 3X
1. Verify `git -C F:/repos/starpilot status --short` has only intended changes and full preflight passed (`exit=0`).
2. Commit and push to `origin/mazda-ti-port`.
3. Fast-forward `/data/openpilot` on the Comma 3X (`git fetch origin mazda-ti-port && git merge --ff-only origin/mazda-ti-port`). Never reset dirty compiled binaries unless SCons rebuild is intended.
4. **Mandatory live on-device smoke check** (catches cereal/capnp/venv mismatches before driving):
   Run Python with `/usr/local/venv/bin/python` and `PYTHONPATH=/data/openpilot:/data/openpilot/opendbc_repo:/data/openpilot/msgq_repo` to instantiate:
   - `messaging.SubMaster([*ti_curve_plannerd.SUBMASTER_BASE_SERVICES, *GPS_SERVICES])`
   - `ti_curve_plannerd.model_name(Params())` and `OnlineFcRatioLearner`
   - `latcontrol_torque` constants/classes
   - `software_cruise.engine.select_target_speed`

## 3. Post-Drive Log Analysis
1. Pull new routes from `/data/media/0/realdata/` throttled near `10 MB/s` into `E:\openpilot-mazda-ti-data\`. Preserve raw logs; keep bulky scratch in `C:` temp.
2. Run the StarPilot post-drive diagnostic tool inside `starpilot-preflight:latest` (never prints GPS/IP/VIN/dongle data):
   ```powershell
   docker run --rm -v F:/repos/starpilot:/starpilot:ro -v F:/repos/openpilot-mazda-ti:/work:ro -v E:/openpilot-mazda-ti-data:/data:ro -w /work starpilot-preflight:latest python3 -m tools.mazda_ti.starpilot_drive_check /data/<route_folder>
   ```
3. Inspect:
   - Straight-road `y_SD`, `p95-p05`, `steer_rate_RMS`, `stuck%`, and measured breakaway stiction (`|tq|`, `|eff|`).
   - Online autotuner convergence (`onlineFriction`, `onlineAngleFloor`, `chatterRate`, `straightStuck`, `onlineAlpha`).
   - Curve-exit `pid.i` unwind behavior and saturation events.
   - Curve slowing lock/minimap coverage, `/data/ti_curve/fc_ratio_learned.json`, and post-curve E2E restore latency.
4. Distinguish command diagnostics from observed physical lane motion and rider confirmation before tuning further.
5. For baseline digital-twin parity (`validate-twin`), single-drive on-car `ti_ab` A/B scoring (`validate-ab`), or querying parameter couplings/what-if impacts, follow [PARAM_GRAPH.md](PARAM_GRAPH.md).
