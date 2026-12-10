---
name: mazda-ti-analysis
description: >-
  Use this skill whenever the user works on the Mazda CX-5 Gen1 Torque Interceptor (TI) StarPilot
  port, asks how to tune the car or understand parameter couplings/interdependencies, asks what
  happens if a setting is changed (what-if / sensitivity / 2D interactions / workbench), investigates
  lateral control, online EPS stiction/FC_RATIO autotuning, curve slowing, road memory, software
  cruise/SLC/E2E, or wet-road/hydroplaning traction control, runs VirtualCX5World / Docker preflight,
  deploys to Comma 3X, validates sim-to-real or ti_ab A/B drive logs, analyzes rlogs/qlogs, designs
  or modifies Comma 3X UI / test panel / HUD / sidebar layouts, or checks project terminology, sign
  conventions, or fixed-motion replay audits.
---

# Mazda CX-5 TI Skill Hub

Establish current repo state (`git status`, `HEAD`, active driving model, and target drive/commit) before acting. Keep domain language aligned with [CONTEXT.md](../../../CONTEXT.md) and route to the right reference below rather than guessing across sessions or compaction.

## Disclosed References (Read on Trigger)

- **Terms, repo map, sign conventions & gotchas** (read first after compaction, when checking left+ vs right+ signs, or when touching `mazda_ti_pruned_control`, `latcontrol_torque`, `ti_curve_plannerd`, `software_cruise`, or driving models):
  → [GLOSSARY.md](GLOSSARY.md) and [CONTEXT.md](../../../CONTEXT.md)
- **System architecture, IPC transports, single-source contract owners, 9 enforced `@seam:` tags & comfort scorecard** (read before editing cross-process signals, limits/clamps, curve/cruise authority, standstill handling, simulator seams, or adding new regimes like cold weather / wet grip):
  → [ARCHITECTURE_SEAMS.md](ARCHITECTURE_SEAMS.md)
- **StarPilot `mazda-ti-port` build, 17 parity gates, Docker preflight, 3-model GPU ONNX gate, Comma 3X deploy & post-drive rlog check** (read whenever editing `F:\repos\starpilot`, running `VirtualCX5World`, deploying to Comma 3X, or diagnosing a recent StarPilot drive):
  → [STARPILOT_WORKFLOW.md](STARPILOT_WORKFLOW.md)
- **Parameter relationship graph, 2D sensitivity/interaction workbench, wet-road/hydroplaning couplings & sim-to-real / `ti_ab` A/B validation** (read whenever tuning parameters, answering knob interdependency or what-if questions, checking autotuner pushback, investigating wet-road traction/whip couplings, or validating `VirtualCX5World` against real rlogs):
  → [PARAM_GRAPH.md](PARAM_GRAPH.md)
- **Comma 3X display ergonomics, typography floors & on-car UI design** (read before designing or modifying any StarPilot / Mazda TI screen, test panel, sidebar card, or HUD element):
  → [UI_ERGONOMICS.md](UI_ERGONOMICS.md)
- **Historical fixed-motion replay harness, batch/canary qualification & `tools/mazda_ti` diagnostic audits** (read when running `tools/mazda_ti` replay, sampling sensitivity, `audit_diagnostics`, `verify_replay`, or FrogPilot/MoreTore corpus comparisons):
  → [REPLAY_HARNESS.md](REPLAY_HARNESS.md)

## Non-Negotiable Invariants

1. **Privacy:** Keep raw GPS coordinates (even rounded), LAN IPs, dongle IDs, VINs, SSH keys, and tokens out of all user replies, logs, and committed fixtures.
2. **Sign hygiene:** Openpilot curvature, `modelV2.orientationRate.z`, `LatControlTorque` internal `setpoint`/`measurement`/`error`/`command`/`pid.i`, and `y_err` are **RIGHT-positive**; `steeringAngleDeg`, `steeringRateDeg`, `actuators.torque`, `ti_curve_memory.kap`, and `ti_curve_plan.yaw_k` are **LEFT-positive**. Verify signs explicitly whenever crossing module boundaries.
3. **Real-time runtime budgets:** Keep 100 Hz control loops (`card`, `controlsd`, `latcontrol_torque.py`) strictly zero-allocation scalar math with zero disk I/O. Keep 5 Hz `ti_curve_plannerd.py` off the control core (cores 0–3), with bounded containers and throttled atomic persistence (`fc_ratio_learned.json` ≥ 60 s).
4. **Daemon & deploy gate:** Never subscribe to recorder-only cereal services (e.g. `modelIdentity`) in `SubMaster`. Before deploying to Comma 3X, pass full Docker preflight (`run_preflight.py`, including `test_preflight_daemons.py`); after fast-forwarding `/data/openpilot`, run the live on-device startup smoke check.
5. **Evidence separation:** Distinguish software/command equivalence (fixed-motion replay), closed-loop simulation (`VirtualCX5World`), and real on-road handling (observed lane motion + rider confirmation). Preserve the vehicle envelope (`TI ±600`, `stock EPS ±308`, no unapproved Panda safety edits).
6. **Storage discipline:** Write bulky scratch/caches to `C:` temp; preserve raw drive logs in `E:\openpilot-mazda-ti-data\`; pull from `/data/media/0/realdata/` throttled near `10 MB/s`.
7. **Zero-sprawl, derived constants & cold-start first:** Prefer physics-derived formulas over hardcoded magic-constant stacks (enforced by Gate 18 `CORE_CONSTANT_BUDGETS` in `parity_enforcement.py`; tag hardware specs `# @const-physical: <reason>` and report `Constants: +N / -M` in sub-agent summaries). Every controller/curve change must work cleanly for a cold-start / new-car entrant, not just a pre-warmed car.
8. **Root-cause parity (never mask in sim or loosen tests):** Never monkey-patch production hooks in `world_runner.py`, feed unshipped sensor rates to sim `latcontrol`, or loosen a failing test; diagnose and fix the underlying root cause.
9. **Seam & attribution discipline:** Query `parity_enforcement --seam` before editing cross-process contracts, keep `# LINT.IfChange`/`ThenChange` blocks in sync (`--diff-check HEAD`), and keep behavioral control rewrites separate from structural cleanups when deploying for a test drive.
10. **Dual-repo skill sync:** Full copies of `mazda-ti-analysis` live in both `F:\repos\openpilot-mazda-ti\.agents\skills\mazda-ti-analysis\` and `F:\repos\starpilot\.agents\skills\mazda-ti-analysis\`. Whenever updating this skill in one repo, sync the update to the other repo too.
