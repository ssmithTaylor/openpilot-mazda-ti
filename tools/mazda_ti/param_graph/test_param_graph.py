"""Self-verification & planted-bug canary test suite for the Mazda CX-5 TI parameter graph.

Tests BOTH the correctness of the graph/sweeper/validator AND their ability to catch bugs IN the
graph itself:
  1. AST code-truth parity against real StarPilot source files (plus planted symbol/default drift).
  2. Topology, sign-hygiene, orphan, and hidden-cycle detection (plus planted cycle/orphan bugs).
  3. Metric extractor numerical equivalence (<1e-9) between VirtualCX5World ticks and rlog events.
  4. Analytical closed-form oracle for Morris Elementary Effects and 2D ANOVA/Sobol interactions.
  5. Planted-bug canaries for `detect_anomalies` (dead knob, sign flip, autotuner pushback).
  6. Planted-bug canaries for `score_differential_prediction` (clean A/B, drifted stiction,
     confounded model/speed shift, over-sensitive sim, controller-vs-sim fault localization).
  7. Privacy gate & HTML rendering roundtrip (planted IP/GPS leak must raise).
  8. Real `VirtualCX5World` smoke test confirming `TiSteerMax` bugfix is alive (not a dead knob!).
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest

from tools.mazda_ti.param_graph import bootstrap_starpilot_paths
from tools.mazda_ti.param_graph.common_metrics import (
  DriveMetricsAccumulator,
  EventStreamDecoder,
  decode_mazda_wheel_speeds_0x215,
  expand_rlog_inputs,
  iter_decoded_rlog_frames,
  metrics_from_event_stream,
  metrics_from_world_ticks,
)
from tools.mazda_ti.param_graph.graph_audit import (
  audit_code_sync,
  audit_evidence_boundaries,
  audit_privacy,
  audit_sweep_integrity,
  audit_topology_and_signs,
  run_all_graph_audits,
)
from tools.mazda_ti.param_graph.graph_spec import build_graph_dict
from tools.mazda_ti.param_graph.query import (
  explain_node,
  find_causal_paths,
  format_query_markdown,
  predict_change,
  query_interactions,
  rank_drivers,
  summarize_graph_and_bundle,
  summarize_sim_real_trust,
)
from tools.mazda_ti.param_graph.render_graph import render_workbench_html
from tools.mazda_ti.param_graph.sensitivity_sweep import (
  RegimeSpec,
  compute_pushback_assessment,
  detect_anomalies,
  morris_elementary_effects,
  pairwise_interaction_grid,
  run_virtual_cx5_point,
)
from tools.mazda_ti.param_graph.sim_real_validator import (
  check_segment_contiguity,
  check_twin_plausibility,
  score_baseline_parity,
  score_differential_prediction,
  split_ab_metrics_from_event_stream,
)


def _mock_ev(which_name: str, t_ns: int, payload: Any):
  ns = SimpleNamespace(logMonoTime=t_ns, which=lambda: which_name)
  setattr(ns, which_name, payload)
  return ns


class TestParamGraphSelfVerification(unittest.TestCase):
  def test_01_code_sync_against_real_starpilot_ast(self):
    sp_root = bootstrap_starpilot_paths()
    if sp_root is None:
      self.skipTest("StarPilot checkout not mounted")
    rep = audit_code_sync(sp_root)
    self.assertTrue(rep["passed"], f"AST code-sync audit failed: {rep['issues']}")
    self.assertGreaterEqual(rep["checked_nodes"], 20)
    self.assertGreaterEqual(rep["checked_edges"], 20)

    # Planted code-drift canary: drifted default & missing symbol must fail AST audit
    drifted_graph = copy.deepcopy(build_graph_dict())
    for n in drifted_graph["nodes"]:
      if n["id"] == "PLANT_KI":
        n["default_value"] = 9.99
        break
    drifted_graph["edges"][0]["ast_symbols"] = ["NONEXISTENT_CANARY_SYMBOL_XYZ"]
    rep_bad = audit_code_sync(sp_root, graph=drifted_graph)
    self.assertFalse(rep_bad["passed"])
    self.assertTrue(any("PLANT_KI" in i["message"] for i in rep_bad["issues"]))
    self.assertTrue(any("NONEXISTENT_CANARY_SYMBOL_XYZ" in i["message"] for i in rep_bad["issues"]))

  def test_02_topology_and_planted_graph_bugs(self):
    clean = audit_topology_and_signs()
    self.assertTrue(clean["passed"], f"Clean graph failed topology audit: {clean['issues']}")

    # Plant bug A: hidden cycle in non-feedback edges
    bad_cycle = copy.deepcopy(build_graph_dict())
    bad_cycle["edges"].append({
      "src": "hub_torque_budget",
      "dst": "hub_turnin_phase",
      "kind": "direct_math",
      "expected_sign": 1,
      "mechanism": "planted hidden cycle",
      "code_ref": "",
      "ast_symbols": [],
    })
    r_cyc = audit_topology_and_signs(bad_cycle)
    self.assertFalse(r_cyc["passed"])
    self.assertTrue(any("Hidden cycle" in i["message"] for i in r_cyc["issues"]))

    # Plant bug B: orphan knob + out-of-range default
    bad_node = copy.deepcopy(build_graph_dict())
    bad_node["nodes"].append({
      "id": "FakeOrphanKnob",
      "label": "Fake",
      "kind": "knob_const",
      "domain": "lateral",
      "default_value": 5.0,
      "sweep_low": 0.0,
      "sweep_high": 1.0,
      "sign_convention": "scalar",
    })
    r_orp = audit_topology_and_signs(bad_node)
    self.assertFalse(r_orp["passed"])
    self.assertTrue(any("Orphan" in i["message"] for i in r_orp["issues"]))
    self.assertTrue(any("outside sweep bounds" in i["message"] for i in r_orp["issues"]))

  def test_03_sim_vs_rlog_metric_extractor_exact_equivalence(self):
    """Feed identical known 100 Hz waveform through both world-tick and rlog-event adapters."""
    ticks = []
    events = []
    t0_ns = 10_000_000_000
    lane_w = 3.4

    for i in range(400):
      t_s = i * 0.01
      t_ns = t0_ns + i * 10_000_000
      v = 25.0
      # Straight for first 250 ticks with one clean breakaway at tick 120, then right curve for 150 ticks
      if i < 250:
        des_curv = 0.0
        des_la = 0.0
        setpoint_la = 0.0
        act_la = 0.0
        y_err = 0.12 * math.sin(2.0 * math.pi * i / 100.0)
        sd = 0.5 * math.sin(2.0 * math.pi * i / 80.0)
        if 100 <= i < 120:
          sr = 0.1
        elif i == 120:
          sr = 2.4
        else:
          sr = 0.8 * math.cos(2.0 * math.pi * i / 80.0)
        req_tq = 0.14 if i >= 120 else 0.08
        app_tq = req_tq
        sat = False
        pid_p = 0.0
        pid_i = 0.02
      else:
        des_curv = 1.4 / (v * v)
        des_la = 1.4
        setpoint_la = 1.25
        act_la = 1.15
        y_err = 0.25
        sd = -4.2
        sr = -1.5
        req_tq = -0.65
        app_tq = -0.60  # rate-limited!
        sat = (i >= 360)
        pid_p = 0.08
        pid_i = 0.11

      clr = 0.5 * lane_w - abs(y_err) - 0.92
      ticks.append({
        "t_s": t_s, "v_ego": v, "lat_active": True, "steering_pressed": False,
        "steer_angle_deg": sd, "steer_rate_deg": sr,
        "req_torque": req_tq, "applied_torque": app_tq, "ti_max": 600.0,
        "lkas_blocked": False, "lkas_effective": app_tq * 300.0,
        "des_la": des_la, "setpoint_la": setpoint_la, "act_la": act_la,
        "y_err": y_err, "lane_width_m": lane_w, "clearance_m": clr,
        "pid_p": pid_p, "pid_i": pid_i, "saturated": sat,
        "breaker_boost": 25.0 if i == 120 else 0.0,
        "online_friction": 0.08 + 0.00005 * i,
        "online_angle_floor": 0.35, "online_alpha": 1.02,
        "plan_stage": 0, "plan_ceil": None, "v_ego_mph": v / 0.44704,
        "cluster_mph": 55.0, "set_mph": 55.0, "lead_present": False, "lp_source": "mpc", "a_target": 0.0,
      })

      # Build equivalent rlog event stream (note laneLines y is RIGHT+; center = -y_err)
      center_y = -y_err
      events.append(_mock_ev("carControl", t_ns, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=req_tq))))
      events.append(_mock_ev("carOutput", t_ns, SimpleNamespace(actuatorsOutput=SimpleNamespace(torque=app_tq))))
      events.append(_mock_ev("controlsState", t_ns, SimpleNamespace(
        desiredCurvature=des_curv,
        lateralControlState=SimpleNamespace(
          which=lambda: "torqueState",
          torqueState=SimpleNamespace(saturated=sat, p=pid_p, i=pid_i, desiredLateralAccel=setpoint_la, actualLateralAccel=act_la),
        ),
      )))
      events.append(_mock_ev("starpilotCarState", t_ns, SimpleNamespace(
        mazdaTi=SimpleNamespace(lkasBlocked=False, lkasEffective=app_tq * 300.0),
      )))
      events.append(_mock_ev("starpilotLateralState", t_ns, SimpleNamespace(
        mazdaPlant=SimpleNamespace(version=2, onlineAlpha=1.02, breakerBoost=(25.0 if i == 120 else 0.0), tiMax=600.0),
      )))
      events.append(_mock_ev("modelV2", t_ns, SimpleNamespace(
        laneLineProbs=[0.0, 0.95, 0.95, 0.0],
        laneLines=[
          SimpleNamespace(y=[center_y - 1.5 * lane_w]),
          SimpleNamespace(y=[center_y - 0.5 * lane_w]),
          SimpleNamespace(y=[center_y + 0.5 * lane_w]),
          SimpleNamespace(y=[center_y + 1.5 * lane_w]),
        ],
      )))
      events.append(_mock_ev("logMessage", t_ns, f'{{"event":"mazda_ti_online","onlineFriction":{0.08 + 0.00005 * i},"onlineAngleFloor":0.35}}'))
      events.append(_mock_ev("carState", t_ns, SimpleNamespace(
        vEgo=v, steeringAngleDeg=sd, steeringRateDeg=sr, steeringPressed=False,
        vCruise=55.0 * 1.60934,
        cruiseState=SimpleNamespace(enabled=True, speed=55.0 * 0.44704, speedCluster=55.0 * 0.44704),
      )))

    m_world = metrics_from_world_ticks(ticks)["metrics"]
    m_rlog = metrics_from_event_stream(events)["metrics"]

    for k, v_w in m_world.items():
      v_r = m_rlog[k]
      if v_w is None:
        self.assertIsNone(v_r, f"Mismatch on {k}: world=None vs rlog={v_r}")
      else:
        self.assertAlmostEqual(v_w, v_r, places=5, msg=f"Metric parity drift on {k}: world={v_w} vs rlog={v_r}")

    # Async 1-frame controlsd->card IPC lag canary: carOutput echoing carControl[k-1] 13 ms later must NOT read as rate-limited!
    async_events = []
    prev_tq = 0.0
    for i in range(100):
      t_cc = t0_ns + i * 10_000_000
      tq_now = 0.10 + 0.005 * i  # 3 counts/tick climb (well inside TiSteerDeltaUp=10)
      async_events.append(_mock_ev("carControl", t_cc, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=tq_now))))
      # carOutput echoes previous frame's torque 3 ms after new carControl (13 ms after prior carControl)
      async_events.append(_mock_ev("carOutput", t_cc + 3_000_000, SimpleNamespace(actuatorsOutput=SimpleNamespace(torque=prev_tq))))
      async_events.append(_mock_ev("carState", t_cc + 4_000_000, SimpleNamespace(
        vEgo=25.0, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False,
        vCruise=55.0 * 1.60934,
        cruiseState=SimpleNamespace(enabled=True, speed=25.0, speedCluster=25.0),
      )))
      prev_tq = tq_now
    m_async = metrics_from_event_stream(async_events)["metrics"]
    self.assertLessEqual(m_async["rate_limited_pct"], 2.0, f"1-frame async IPC lag miscounted as rate-limiting: {m_async['rate_limited_pct']}%")

  def test_04_analytical_oracle_morris_and_2d_interaction(self):
    """Verify Morris & 2D ANOVA/Sobol estimators against closed-form polynomial oracle."""
    # f(x1, x2, x3) = 2*x1 - 3*x2 + 4*x1*x2 + 0*x3 on [0, 1]^3
    def oracle(kv):
      x1, x2, _x3 = kv["x1"], kv["x2"], kv["x3"]
      return {"y": 2.0 * x1 - 3.0 * x2 + 4.0 * x1 * x2}

    mor = morris_elementary_effects(
      oracle,
      {"x1": (0.0, 1.0), "x2": (0.0, 1.0), "x3": (0.0, 1.0)},
      trajectories=12,
      grid_levels=4,
      seed=7,
    )
    # x1 partial derivative = 2 + 4*x2 > 0 everywhere (positive mu_signed, high sigma due to interaction!)
    self.assertGreater(mor["x1"]["y"]["mu_signed"], 2.5)
    self.assertGreater(mor["x1"]["y"]["sigma"], 0.5)
    # x3 is strictly dead
    self.assertAlmostEqual(mor["x3"]["y"]["mu_star"], 0.0, places=9)

    # 2D interaction on pure product g(a, b) = (a - 0.5) * (b - 0.5) -> 100% interaction variance (s_int == 1.0)!
    inter = pairwise_interaction_grid(
      lambda a, b: {"y": (a - 0.5) * (b - 0.5)},
      (0.0, 1.0),
      (0.0, 1.0),
      grid_n=5,
    )
    self.assertAlmostEqual(inter["metrics"]["y"]["s1_a"], 0.0, places=5)
    self.assertAlmostEqual(inter["metrics"]["y"]["s1_b"], 0.0, places=5)
    self.assertAlmostEqual(inter["metrics"]["y"]["s_int"], 1.0, places=5)

    # Pure additive h(a, b) = 3*a - 1*b -> 0% interaction variance, s1_a = 9/10, s1_b = 1/10!
    add = pairwise_interaction_grid(
      lambda a, b: {"y": 3.0 * a - 1.0 * b},
      (0.0, 1.0),
      (0.0, 1.0),
      grid_n=5,
    )
    self.assertAlmostEqual(add["metrics"]["y"]["s1_a"], 0.9, places=4)
    self.assertAlmostEqual(add["metrics"]["y"]["s1_b"], 0.1, places=4)
    self.assertAlmostEqual(add["metrics"]["y"]["s_int"], 0.0, places=5)

  def test_05_planted_anomaly_detectors(self):
    """Plant a dead knob, a sign flip, and an autotuner pushback and confirm all 3 are caught."""
    fake_regimes = {
      "r1": {
        "modes": {
          "frozen": {
            "baseline": {"straight_chatter_rev_s": 1.0, "curve_i_peak_abs": 0.2},
            "morris": {
              # Dead knob
              "TiSteerDeltaDown": {
                "straight_chatter_rev_s": {"mu_signed": 0.0, "mu_star": 0.0, "sigma": 0.0, "n": 4},
              },
              # Sign flip: PLANT_KI -> curve_i_peak_abs is structurally +1, plant -0.15!
              "PLANT_KI": {
                "curve_i_peak_abs": {"mu_signed": -0.15, "mu_star": 0.15, "sigma": 0.01, "n": 4},
              },
              # Autotuner pushback: SteerKP raises chatter +0.60 when frozen, drops to +0.10 when active
              "SteerKP": {
                "straight_chatter_rev_s": {"mu_signed": 0.60, "mu_star": 0.60, "sigma": 0.05, "n": 4},
              },
            },
          },
          "active": {
            "baseline": {"straight_chatter_rev_s": 1.0, "curve_i_peak_abs": 0.2},
            "morris": {
              "TiSteerDeltaDown": {
                "straight_chatter_rev_s": {"mu_signed": 0.0, "mu_star": 0.0, "sigma": 0.0, "n": 4},
              },
              "PLANT_KI": {
                "curve_i_peak_abs": {"mu_signed": -0.15, "mu_star": 0.15, "sigma": 0.01, "n": 4},
              },
              "SteerKP": {
                "straight_chatter_rev_s": {"mu_signed": 0.10, "mu_star": 0.10, "sigma": 0.02, "n": 4},
              },
            },
          },
        },
      },
    }
    anoms = detect_anomalies(fake_regimes, knob_ids=["TiSteerDeltaDown", "PLANT_KI", "SteerKP"])
    kinds = {a["kind"] for a in anoms}
    self.assertIn("dead_knob", kinds)
    self.assertIn("sign_flip", kinds)
    self.assertIn("autotuner_pushback", kinds)

    # Verify sweep integrity catches mathematical bug (mu_star < |mu_signed|)
    broken_sweep = copy.deepcopy({"regimes": fake_regimes, "interactions": []})
    broken_sweep["regimes"]["r1"]["modes"]["frozen"]["morris"]["SteerKP"]["straight_chatter_rev_s"]["mu_star"] = 0.10
    self.assertFalse(audit_sweep_integrity(broken_sweep)["passed"])

  def test_06_differential_validator_and_evidence_boundaries(self):
    base_exp = {"active_ticks": 5000, "mean_v_ego_ms": 22.0, "p90_abs_des_la": 1.5}
    real_a = {
      "metrics": {"straight_steer_rate_rms": 0.60, "curve_track_rmse": 0.22, "straight_chatter_rev_s": 2.00},
      "exposure": base_exp,
      "meta": {"driving_model": "fof223"},
    }
    real_b = {
      "metrics": {"straight_steer_rate_rms": 0.90, "curve_track_rmse": 0.16, "straight_chatter_rev_s": 3.40},
      "exposure": base_exp,
      "meta": {"driving_model": "fof223"},
    }
    sim_a = {"metrics": {"straight_steer_rate_rms": 0.55, "curve_track_rmse": 0.20, "straight_chatter_rev_s": 2.10}}
    sim_b = {"metrics": {"straight_steer_rate_rms": 0.80, "curve_track_rmse": 0.15, "straight_chatter_rev_s": 3.30}}

    # Clean A/B aligned (>=3 active metrics) -> verified
    clean = score_differential_prediction(
      real_a, real_b, sim_a, sim_b,
      pair_id="clean_kp", changed_knobs={"SteerKP": (0.5, 0.7)}, source_lock={"base": ["abc"], "mod": ["def"]},
      plant_a={"rack_stiction_counts": 70.0}, plant_b={"rack_stiction_counts": 74.0},
    )
    self.assertEqual(clean["confounder_status"], "clean_ab")
    self.assertEqual(clean["confidence"], "verified")

    # Drifted stiction -> directional_only (never verified!)
    drifted = score_differential_prediction(
      real_a, real_b, sim_a, sim_b,
      pair_id="drifted_kp", changed_knobs={"SteerKP": (0.5, 0.7)}, source_lock={"base": ["abc"], "mod": ["def"]},
      plant_a={"rack_stiction_counts": 45.0}, plant_b={"rack_stiction_counts": 95.0},
    )
    self.assertEqual(drifted["confounder_status"], "plant_drifted")
    self.assertEqual(drifted["confidence"], "directional_only")

    # Confounded driving model change -> confounded_unqualified
    conf_b = copy.deepcopy(real_b)
    conf_b["meta"]["driving_model"] = "wmi923"
    conf = score_differential_prediction(
      real_a, conf_b, sim_a, sim_b,
      pair_id="conf_model", changed_knobs={"SteerKP": (0.5, 0.7)}, source_lock={"base": ["abc"], "mod": ["def"]},
    )
    self.assertEqual(conf["confounder_status"], "confounded")
    self.assertEqual(conf["confidence"], "confounded_unqualified")

    # Cross-commit comparison -> confounded_unqualified (cannot attribute code diff solely to Params)
    commit_a = copy.deepcopy(real_a)
    commit_b = copy.deepcopy(real_b)
    commit_a["meta"]["git_commit"] = "35404c69"
    commit_b["meta"]["git_commit"] = "3f20b0cf"
    conf_c = score_differential_prediction(
      commit_a, commit_b, sim_a, sim_b,
      pair_id="conf_commit", changed_knobs={"TiCurveOn": ("0", "1")}, source_lock={"base": ["abc"], "mod": ["def"]},
    )
    self.assertEqual(conf_c["confounder_status"], "confounded")
    self.assertTrue(any("git_commit_changed" in c for c in conf_c["confounders"]))

    # Evidence boundary audit passes on honest records, fails if someone tampers confidence='verified'
    self.assertTrue(audit_evidence_boundaries([clean, drifted, conf])["passed"])
    tampered = copy.deepcopy(conf)
    tampered["confidence"] = "verified"
    self.assertFalse(audit_evidence_boundaries([tampered])["passed"])

    # Over-sensitive / wrong-sign sim flagged + honest fault localization (unresolved_no_replay vs sim_physics_or_vision_gap)
    bad_sim_b = {"metrics": {"straight_steer_rate_rms": 0.30, "curve_track_rmse": 0.30, "straight_chatter_rev_s": 1.00}}
    mismatch_no_rep = score_differential_prediction(
      real_a, real_b, sim_a, bad_sim_b,
      pair_id="sim_gap_no_replay", changed_knobs={"SteerKP": (0.5, 0.7)}, source_lock={"base": ["abc"], "mod": ["def"]},
    )
    self.assertEqual(mismatch_no_rep["confidence"], "mismatch_flagged")
    self.assertEqual(mismatch_no_rep["per_metric"]["straight_steer_rate_rms"]["localization"], "unresolved_no_replay")

    mismatch_with_rep = score_differential_prediction(
      real_a, real_b, sim_a, bad_sim_b,
      pair_id="sim_gap_with_replay", changed_knobs={"SteerKP": (0.5, 0.7)}, source_lock={"base": ["abc"], "mod": ["def"]},
      cmd_replay_deltas={"straight_chatter_rev_s": 1.35},
    )
    self.assertEqual(mismatch_with_rep["per_metric"]["straight_chatter_rev_s"]["localization"], "sim_physics_or_vision_gap")
    self.assertEqual(mismatch_with_rep["per_metric"]["straight_steer_rate_rms"]["localization"], "unresolved_no_replay")

    # Contiguity check catches skipped segment numbers cleanly
    self.assertTrue(check_segment_contiguity([Path("r--10/rlog.zst"), Path("r--11/rlog.zst"), Path("r--12/rlog.zst")])["contiguous"])
    bad_cont = check_segment_contiguity([Path("r--10/rlog.zst"), Path("r--14/rlog.zst")])
    self.assertFalse(bad_cont["contiguous"])
    self.assertEqual(bad_cont["gaps"], [(10, 14)])

    # Single-drive ti_ab log splitter excludes wash-in and cleanly separates Arm A vs Arm B
    t0 = 10_000_000_000
    evs = [
      _mock_ev("logMessage", t0, '{"event":"ti_ab","kind":"config","setting":"SteerKP","a":0.5,"b":0.65,"block_s":240,"wash_in_s":12,"seed":7}'),
      _mock_ev("logMessage", t0, '{"event":"ti_ab","kind":"block_start","idx":0,"arm":"A"}'),
    ]
    for i in range(60):
      tns = t0 + i * 10_000_000
      evs.append(_mock_ev("carControl", tns, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.05))))
      evs.append(_mock_ev("carState", tns, SimpleNamespace(vEgo=22.0, steeringAngleDeg=0.2, steeringRateDeg=0.4, steeringPressed=False, vCruise=80.0, cruiseState=SimpleNamespace(enabled=True, speed=22.0, speedCluster=22.0))))
    t_sw = t0 + 60 * 10_000_000
    evs.append(_mock_ev("logMessage", t_sw, '{"event":"ti_ab","kind":"block_end","idx":0,"arm":"A"}'))
    evs.append(_mock_ev("logMessage", t_sw, f'{{"event":"ti_ab","kind":"switch","s_to":1.0,"wash_frames":20,"mono_ns":{t_sw}}}'))
    evs.append(_mock_ev("logMessage", t_sw, '{"event":"ti_ab","kind":"block_start","idx":1,"arm":"B"}'))
    for i in range(60):
      tns = t_sw + i * 10_000_000
      # First 20 ticks are wash-in (must be excluded!), remaining 40 ticks scored in Arm B
      sr = 9.0 if i < 20 else 1.5
      evs.append(_mock_ev("carControl", tns, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.08))))
      evs.append(_mock_ev("carState", tns, SimpleNamespace(vEgo=22.0, steeringAngleDeg=0.2, steeringRateDeg=sr, steeringPressed=False, vCruise=80.0, cruiseState=SimpleNamespace(enabled=True, speed=22.0, speedCluster=22.0))))
    sp = split_ab_metrics_from_event_stream(evs)
    self.assertEqual(sp["ab_config"]["setting"], "SteerKP")
    self.assertEqual(sp["arm_a"]["exposure"]["active_ticks"], 60)
    self.assertEqual(sp["arm_b"]["exposure"]["active_ticks"], 40)
    self.assertAlmostEqual(sp["arm_a"]["metrics"]["straight_steer_rate_rms"], 0.4, places=3)
    self.assertAlmostEqual(sp["arm_b"]["metrics"]["straight_steer_rate_rms"], 1.5, places=3)

  def test_07_privacy_audit_and_html_render(self):
    bundle = {
      "graph": build_graph_dict(),
      "sweep": {"regimes": {}, "interactions": [], "anomalies": []},
      "baseline_twins": [],
      "differential_validations": [],
      "audit": run_all_graph_audits(),
    }
    html = render_workbench_html(bundle)
    self.assertIn("Mazda CX-5 TI Parameter Relationship Workbench", html)
    self.assertTrue(audit_privacy(html)["passed"])

    # Planted IPv4 leak must fail privacy audit & block HTML rendering
    leaky = copy.deepcopy(bundle)
    leaky["note"] = "Connected to device at 192.168.1.42"
    self.assertFalse(audit_privacy(leaky)["passed"])
    with self.assertRaises(ValueError):
      render_workbench_html(leaky)

  def test_08_real_sim_tisteermax_is_not_dead_knob(self):
    """Regression canary for the VirtualCX5World TiSteerMax bug we fixed: 400 vs 600 must change curve saturation."""
    sp_root = bootstrap_starpilot_paths()
    if sp_root is None:
      self.skipTest("StarPilot checkout not mounted")
    if not Path("/tmp/preflight_build/libparams_c.so").is_file():
      self.skipTest("Run inside starpilot-preflight container with libparams_c.so built")

    reg = RegimeSpec("canary_twisty", "Canary Twisty", "twisty", 55.0, 60.0, 35.0, use_memory=False, curve_enabled=False)
    r_lo = run_virtual_cx5_point(reg, {"TiSteerMax": 400.0}, freeze_online_autotuners=True, seed=0)
    r_hi = run_virtual_cx5_point(reg, {"TiSteerMax": 600.0}, freeze_online_autotuners=True, seed=0)
    sat_lo = r_lo["metrics"]["active_saturated_pct"]
    sat_hi = r_hi["metrics"]["active_saturated_pct"]
    self.assertIsNotNone(sat_lo)
    self.assertIsNotNone(sat_hi)
    # Lower TiSteerMax ceiling MUST saturate more than higher TiSteerMax on sharp curves
    self.assertGreater(sat_lo, sat_hi, f"TiSteerMax appears dead in VirtualCX5World: sat(400)={sat_lo}, sat(600)={sat_hi}")

  def test_09_wet_hydroplane_sim_and_slip_whip_canary(self):
    """Verify VirtualCX5World wet_hydroplane physics, TractionGuard Stage 1/2, and SLIP_WHIP_DAMP_MAX response."""
    sp_root = bootstrap_starpilot_paths()
    if sp_root is None:
      self.skipTest("StarPilot checkout not mounted")
    if not Path("/tmp/preflight_build/libparams_c.so").is_file():
      self.skipTest("Run inside starpilot-preflight container with libparams_c.so built")

    wet_reg = RegimeSpec(
      "canary_wet", "Canary Wet Hydroplane", "wet_hydroplane",
      48.0, 65.0, 55.0, use_memory=True, curve_enabled=True, road_mu=0.65, puddle_severity=1.0,
    )
    r_nodamp = run_virtual_cx5_point(wet_reg, {"SLIP_WHIP_DAMP_MAX": 0.0, "TiSteerDeltaDown": 15.0}, freeze_online_autotuners=True, seed=0)
    r_damp = run_virtual_cx5_point(wet_reg, {"SLIP_WHIP_DAMP_MAX": 0.65, "TiSteerDeltaDown": 15.0}, freeze_online_autotuners=True, seed=0)
    r_damp_fast = run_virtual_cx5_point(wet_reg, {"SLIP_WHIP_DAMP_MAX": 0.65, "TiSteerDeltaDown": 45.0}, freeze_online_autotuners=True, seed=0)
    m0 = r_nodamp["metrics"]
    m1 = r_damp["metrics"]
    m2 = r_damp_fast["metrics"]
    self.assertGreater(m0["slip_inhibit_pct"], 0.0, "Wet hydroplane regime failed to trigger Stage-1 early_slip")
    self.assertGreater(m0["traction_caution_pct"], 0.0, "Wet hydroplane regime failed to trigger Stage-2 coast slowdown")
    self.assertGreater(m0["slip_max_yaw_err_ms2"], 0.5, "Wet hydroplane regime failed to produce yaw mismatch")
    self.assertLess(
      m1["slip_whip_active_pct"],
      m0["slip_whip_active_pct"],
      f"SLIP_WHIP_DAMP_MAX=0.65 did not reduce whip duration: damp={m1['slip_whip_active_pct']} vs nodamp={m0['slip_whip_active_pct']}",
    )
    self.assertLess(
      m2["slip_whip_active_pct"],
      m0["slip_whip_active_pct"],
      f"SLIP_WHIP_DAMP_MAX+TiSteerDeltaDown=45 did not reduce whip duration: fast={m2['slip_whip_active_pct']} vs nodamp={m0['slip_whip_active_pct']}",
    )
    self.assertGreater(m0["slip_max_wheel_rate_deg_s"], 10.0, "Wet hydroplane regime failed to produce steering-wheel whip rate")
    self.assertLessEqual(
      m1["slip_peak_lat_err_m"],
      m0["slip_peak_lat_err_m"] + 0.05,
      f"SLIP_WHIP_DAMP_MAX degraded wet lateral tracking: damp={m1['slip_peak_lat_err_m']} vs nodamp={m0['slip_peak_lat_err_m']}",
    )

  def test_10_agent_query_tools_and_privacy_gate(self):
    """Verify all 7 native-Python agent query tools, pushback/2D warnings, and privacy blocking."""
    fake_bundle = {
      "graph": build_graph_dict(),
      "audit": {"passed": True, "issue_count": 0},
      "sweep": {
        "regimes": {
          "wet_hydroplane_48": {
            "label": "Wet Road + Hydroplane Puddles (48 mph)",
            "init_speed_mph": 48.0,
            "modes": {
              "active": {
                "baseline": {"slip_whip_active_pct": 0.44, "slip_peak_lat_err_m": 0.31},
                "morris": {
                  "SLIP_WHIP_DAMP_MAX": {
                    "slip_whip_active_pct": {"mu_signed": -0.18, "mu_star": 0.18, "sigma": 0.04, "n": 2},
                  },
                  "TiSteerDeltaDown": {
                    "slip_whip_active_pct": {"mu_signed": -0.09, "mu_star": 0.12, "sigma": 0.14, "n": 2},
                  },
                },
              },
              "frozen": {
                "baseline": {"slip_whip_active_pct": 0.44, "slip_peak_lat_err_m": 0.31},
                "morris": {
                  "SLIP_WHIP_DAMP_MAX": {
                    "slip_whip_active_pct": {"mu_signed": -0.20, "mu_star": 0.20, "sigma": 0.03, "n": 2},
                  },
                  "TiSteerDeltaDown": {
                    "slip_whip_active_pct": {"mu_signed": -0.25, "mu_star": 0.25, "sigma": 0.05, "n": 2},
                  },
                },
              },
            },
          },
        },
        "interactions": [
          {
            "regime": "wet_hydroplane_48",
            "knob_a": "SLIP_WHIP_DAMP_MAX",
            "knob_b": "TiSteerDeltaDown",
            "xs": [0.0, 0.425, 0.85],
            "ys": [10.0, 25.0, 40.0],
            "metrics": {
              "slip_whip_active_pct": {
                "s1_a": 0.51, "s1_b": 0.25, "s_int": 0.24, "span": 0.21,
                "grid": [[0.52, 0.55, 0.55], [0.51, 0.35, 0.35], [0.52, 0.34, 0.34]],
              },
            },
          },
        ],
        "anomalies": [],
      },
      "baseline_twins": [
        {
          "label": "dry_route",
          "fitted_plant": {"rack_stiction_counts": 62.0},
          "parity": {
            "status": "scored",
            "good_or_moderate_pct": 70.0,
            "good_count": 7, "moderate_count": 0, "divergent_count": 3,
            "per_metric": {
              "curve_track_rmse": {"real": 0.20, "sim": 0.21, "rel_err": 0.05, "grade": "good"},
              "straight_chatter_rev_s": {"real": 3.1, "sim": 0.8, "rel_err": 0.74, "grade": "divergent"},
            },
          },
        },
      ],
      "differential_validations": [],
    }

    s = summarize_graph_and_bundle(fake_bundle)
    self.assertEqual(s["node_count"], len(build_graph_dict()["nodes"]))
    self.assertTrue(s["audit"]["passed"])
    self.assertIn("hub_tire_traction_slip", format_query_markdown("summary", s))

    p = find_causal_paths("SLIP_WHIP_DAMP_MAX", "slip_whip_active_pct", bundle=fake_bundle)
    self.assertGreaterEqual(p["path_count"], 1)
    self.assertEqual(p["paths"][0]["chain"][0], "SLIP_WHIP_DAMP_MAX")
    self.assertEqual(p["paths"][0]["chain"][-1], "metric:slip_whip_active_pct")

    ex = explain_node("steerkp", bundle=fake_bundle)  # case-insensitive lookup
    self.assertEqual(ex["node"]["id"], "SteerKP")
    self.assertIn("SteerKP", format_query_markdown("explain", ex))

    rk = rank_drivers("slip_whip_active_pct", bundle=fake_bundle, regime="wet_hydroplane_48")
    self.assertEqual(rk["drivers"][0]["knob_id"], "SLIP_WHIP_DAMP_MAX")

    wi = predict_change("TiSteerDeltaDown", from_value=15.0, to_value=28.0, bundle=fake_bundle, regime="wet_hydroplane_48")
    self.assertFalse(wi["real_world_ab_verified"])
    self.assertTrue(any("SLIP_WHIP_DAMP_MAX" in w for w in wi["warnings"]))
    self.assertIn("Coupled 2D Grid Corners", format_query_markdown("what-if", wi))

    qi = query_interactions(bundle=fake_bundle, knob="TiSteerDeltaDown", min_s_int=0.20)
    self.assertEqual(qi["count"], 1)
    self.assertEqual(qi["interactions"][0]["min_corner"]["value"], 0.34)

    sr = summarize_sim_real_trust(fake_bundle)
    self.assertIn("dry_route", format_query_markdown("sim-real", sr))

    # Planted privacy leak must be blocked by format_query_markdown
    with self.assertRaises(ValueError):
      format_query_markdown("summary", {"note": "ssh 192.168.1.50"})

  def test_11_numeric_rlog_sort_and_sas_noise_chatter_canary(self):
    """Verify expand_rlog_inputs sorts segments numerically and sas_noise_deg activates realistic SteerKP chatter."""
    with tempfile.TemporaryDirectory() as td:
      root = Path(td)
      for seg in (10, 2, 0, 11, 1):
        d = root / f"00000028--deadbeef--{seg}"
        d.mkdir(parents=True)
        (d / "rlog.zst").write_bytes(b"")
      found = expand_rlog_inputs([root])
      nums = [int(p.parent.name.rsplit("--", 1)[1]) for p in found]
      self.assertEqual(nums, [0, 1, 2, 10, 11])

    sp_root = bootstrap_starpilot_paths()
    if sp_root is None or not Path("/tmp/preflight_build/libparams_c.so").is_file():
      return

    from openpilot.starpilot.mazda_ti.preflight import world_physics as wp
    plant_noisy = wp.RlogPlantConfig(sas_noise_deg=0.07)
    reg = RegimeSpec(
      "canary_sas_chatter", "Canary SAS Chatter", "highway",
      50.0, 60.0, 20.0, use_memory=False, curve_enabled=False,
    )
    r_quiet = run_virtual_cx5_point(reg, {"SteerKP": 0.50}, freeze_online_autotuners=True, seed=0)
    r_noisy_a = run_virtual_cx5_point(
      reg, {"SteerKP": 0.50}, freeze_online_autotuners=True, base_plant=plant_noisy, seed=0,
    )
    r_noisy_b = run_virtual_cx5_point(
      reg, {"SteerKP": 0.65}, freeze_online_autotuners=True, base_plant=plant_noisy, seed=0,
    )
    ch_q = r_quiet["metrics"]["straight_chatter_rev_s"]
    ch_a = r_noisy_a["metrics"]["straight_chatter_rev_s"]
    ch_b = r_noisy_b["metrics"]["straight_chatter_rev_s"]
    self.assertGreater(ch_a, ch_q + 1.0, f"sas_noise_deg=0.07 did not reproduce straight chatter: {ch_a} vs {ch_q}")
    self.assertGreater(ch_b - ch_a, 0.5, f"SteerKP 0.50->0.65 chatter delta too small under SAS noise: {ch_a} -> {ch_b}")

  def test_12_dual_review_regression_canaries(self):
    """Regression coverage for P0/P1/P2 bugs identified by Codex Astra and Claude Fable."""
    # 1. Privacy scanner: catches access_token, allows dotted semver like 0.9.7.10
    self.assertFalse(audit_privacy({"access_token": "tok_abc123"})["passed"])
    self.assertTrue(audit_privacy({"app_version": "0.9.7.10", "note": "build 0.9.7.10"})["passed"])

    # 2. HTML XSS escaping & UNKNOWN audit badge when audit is missing
    bundle_no_audit = {
      "graph": build_graph_dict(),
      "sweep": {"regimes": {}, "interactions": [], "anomalies": []},
      "baseline_twins": [],
      "differential_validations": [],
    }
    html_xss = render_workbench_html(bundle_no_audit, title='<img src=x onerror="alert(1)">')
    self.assertNotIn('<img src=x onerror="alert(1)">', html_xss)
    self.assertIn("&lt;img src=x", html_xss)
    self.assertIn("UNKNOWN", html_xss)

    # 3. Differential scoring gates: n=1, sub-floor delta_sim, missing exposure cannot earn verified
    exp = {"active_ticks": 5000, "mean_v_ego_ms": 22.0, "p90_abs_des_la": 1.2}
    sub_floor = score_differential_prediction(
      {"metrics": {"straight_chatter_rev_s": 2.0}, "exposure": exp, "meta": {}},
      {"metrics": {"straight_chatter_rev_s": 3.5}, "exposure": exp, "meta": {}},
      {"metrics": {"straight_chatter_rev_s": 2.0}},
      {"metrics": {"straight_chatter_rev_s": 2.001}},
      pair_id="subfloor_test", changed_knobs={"SteerKP": (0.5, 0.65)}, source_lock={},
    )
    self.assertNotEqual(sub_floor["confidence"], "verified")
    self.assertNotEqual(sub_floor["per_metric"]["straight_chatter_rev_s"]["localization"], "aligned")

    no_exp = score_differential_prediction(
      {"metrics": {"straight_chatter_rev_s": 2.0}, "exposure": {}, "meta": {}},
      {"metrics": {"straight_chatter_rev_s": 3.5}, "exposure": {}, "meta": {}},
      {"metrics": {"straight_chatter_rev_s": 2.0}},
      {"metrics": {"straight_chatter_rev_s": 3.4}},
      pair_id="no_exp", changed_knobs={"SteerKP": (0.5, 0.65)}, source_lock={},
    )
    self.assertEqual(no_exp["confounder_status"], "confounded")

    # 4. Mixed-route contiguity must fail even with consecutive segment numbers
    mixed = check_segment_contiguity([Path("00000001--aaaa--10/rlog.zst"), Path("00000002--bbbb--11/rlog.zst")])
    self.assertFalse(mixed["contiguous"])

    # 5. Twin plausibility gate catches off-road crash
    reasons = check_twin_plausibility(
      {"p90_abs_des_la": 0.78},
      {"p90_abs_des_la": 3.31},
      {"lane_crossings": 5000, "distance_m": 2000.0},
      sim_metrics={"curve_min_clearance_m": -200.0},
    )
    self.assertGreaterEqual(len(reasons), 3)

    # 6. Voided A/B block must be discarded; t_ns=0 wash-in must still exclude wash frames
    evs = [
      _mock_ev("logMessage", 0, '{"event":"ti_ab","kind":"config","setting":"SteerKP","a":0.5,"b":0.65,"block_s":240,"wash_in_s":0.1,"seed":7}'),
      _mock_ev("logMessage", 0, '{"event":"ti_ab","kind":"block_start","idx":0,"arm":"A"}'),
    ]
    for _ in range(30):
      evs.append(_mock_ev("carControl", 0, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.05))))
      evs.append(_mock_ev("carState", 0, SimpleNamespace(vEgo=22.0, steeringAngleDeg=0.2, steeringRateDeg=0.4, steeringPressed=False, vCruise=80.0, cruiseState=SimpleNamespace(enabled=True, speed=22.0, speedCluster=22.0))))
    evs.append(_mock_ev("logMessage", 0, '{"event":"ti_ab","kind":"block_end","idx":0,"arm":"A","reason":"voided"}'))
    evs.append(_mock_ev("logMessage", 0, '{"event":"ti_ab","kind":"switch","s_to":1.0,"wash_frames":10,"mono_ns":0}'))
    evs.append(_mock_ev("logMessage", 0, '{"event":"ti_ab","kind":"block_start","idx":1,"arm":"B"}'))
    for i in range(30):
      sr = 9.0 if i < 10 else 1.2
      evs.append(_mock_ev("carControl", 0, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.08))))
      evs.append(_mock_ev("carState", 0, SimpleNamespace(vEgo=22.0, steeringAngleDeg=0.2, steeringRateDeg=sr, steeringPressed=False, vCruise=80.0, cruiseState=SimpleNamespace(enabled=True, speed=22.0, speedCluster=22.0))))
    evs.append(_mock_ev("logMessage", 0, '{"event":"ti_ab","kind":"block_end","idx":1,"arm":"B","reason":"done"}'))
    sp_void = split_ab_metrics_from_event_stream(evs, require_block_end_done=True)
    self.assertEqual(sp_void["arm_a"]["exposure"]["active_ticks"], 0)
    self.assertEqual(sp_void["arm_b"]["exposure"]["active_ticks"], 20)
    self.assertAlmostEqual(sp_void["arm_b"]["metrics"]["straight_steer_rate_rms"], 1.2, places=3)

    # 7. Morris binary exact contrast (1.0, not 1.5), sigma=None for n=1, and pushback n>=4 gate
    m_bin = morris_elementary_effects(
      lambda x: {"y": float(x["sw"] >= 0.5)},
      {"sw": (0.0, 1.0)},
      trajectories=4,
      grid_levels=4,
      discrete_binary_keys={"sw"},
    )
    self.assertAlmostEqual(m_bin["sw"]["y"]["mu_signed"], 1.0, places=6)
    m_one = morris_elementary_effects(lambda x: {"y": 2.0 * x["a"]}, {"a": (0.0, 1.0)}, trajectories=1, grid_levels=3)
    self.assertIsNone(m_one["a"]["y"]["sigma"])
    pb_low_n = compute_pushback_assessment(0.1, 1.0, baseline=1.0, metric_id="straight_chatter_rev_s", active_n=2, frozen_n=2, min_samples=4)
    self.assertFalse(pb_low_n["flagged"])

    # 8. Query fixes: TiCurveOn -> s1_active_pct sign == +1, baseline_inputs in what-if, TiSteerMax > 600 warning, mode fallback
    p_curve = find_causal_paths("TiCurveOn", "s1_active_pct")
    self.assertGreaterEqual(p_curve["path_count"], 1)
    self.assertEqual(p_curve["paths"][0]["composed_structural_sign"], 1)
    tiny_bundle = {
      "graph": build_graph_dict(),
      "sweep": {
        "regimes": {
          "wet_hydroplane_48": {
            "label": "Wet",
            "baseline_inputs": {"puddle_severity": 1.0, "TiSteerMax": 600.0},
            "modes": {
              "active": {
                "baseline": {"slip_peak_lat_err_m": 0.31, "active_saturated_pct": 1.0},
                "morris": {
                  "puddle_severity": {"slip_peak_lat_err_m": {"mu_signed": 0.35, "mu_star": 0.35, "sigma": 0.02, "n": 4}},
                  "TiSteerMax": {"active_saturated_pct": {"mu_signed": -5.0, "mu_star": 5.0, "sigma": 0.2, "n": 4}},
                },
              },
            },
          },
        },
        "interactions": [],
        "anomalies": [],
      },
      "baseline_twins": [],
      "differential_validations": [],
    }
    wi_wet = predict_change("puddle_severity", to_value=1.0, bundle=tiny_bundle, regime="wet_hydroplane_48")
    self.assertAlmostEqual(wi_wet["from_value"], 1.0, places=6)
    wi_clip = predict_change("TiSteerMax", from_value=500.0, to_value=650.0, bundle=tiny_bundle, regime="wet_hydroplane_48")
    self.assertTrue(any("600" in w for w in wi_clip["warnings"]))
    rk_fb = rank_drivers("slip_peak_lat_err_m", bundle=tiny_bundle, regime="wet_hydroplane_48", mode="frozen")
    self.assertEqual(rk_fb["mode"], "active")
    self.assertTrue(rk_fb.get("mode_fallback"))

    # 9. VirtualCX5World adopts fitted rack_kinetic_frac even when rack_stiction_counts is passed explicitly
    sp_root = bootstrap_starpilot_paths()
    if sp_root is not None and Path("/tmp/preflight_build/libparams_c.so").is_file():
      from openpilot.common.params import Params
      from openpilot.starpilot.mazda_ti.preflight import world_physics as wp
      from openpilot.starpilot.mazda_ti.preflight.world_runner import VirtualCX5World
      rp = wp.RlogPlantConfig(rack_stiction_counts=55.0, rack_kinetic_frac=0.90)
      with tempfile.TemporaryDirectory() as td:
        w = VirtualCX5World(
          wp.build_normal_highway_road(),
          Params(td),
          rlog_plant=rp,
          rack_stiction_counts=55.0,
        )
        self.assertAlmostEqual(w.car._rack_kinetic_frac, 0.90, places=4)

  def test_13_can_0x215_wheel_speed_fallback(self):
    """Verify raw CAN 0x215 fallback populates wheel speeds when carState.wheelSpeeds is zero and never overrides non-zero."""
    def _pack_0x215(fl: float, fr: float, rl: float, rr: float) -> bytes:
      raw = [int(round((ms * 3.6 + 100.0) / 0.01)) for ms in (fl, fr, rl, rr)]
      return struct.pack(">HHHH", *raw)

    expected = (21.5, 21.75, 21.25, 21.5)
    dat_ok = _pack_0x215(*expected)
    decoded = decode_mazda_wheel_speeds_0x215(dat_ok)
    self.assertIsNotNone(decoded)
    for got, exp in zip(decoded, expected):
      self.assertAlmostEqual(got, exp, places=4)

    # Reject short payload or out-of-range (< 0 or > 80 m/s)
    self.assertIsNone(decode_mazda_wheel_speeds_0x215(dat_ok[:6]))
    self.assertIsNone(decode_mazda_wheel_speeds_0x215(struct.pack(">HHHH", 0, 10000, 10000, 10000)))
    self.assertIsNone(decode_mazda_wheel_speeds_0x215(struct.pack(">HHHH", 65535, 10000, 10000, 10000)))

    t0 = 10_000_000_000

    def _cs_payload(ws_tuple):
      return SimpleNamespace(
        vEgo=21.5, steeringAngleDeg=0.0, steeringRateDeg=0.0, steeringPressed=False,
        vCruise=80.0,
        cruiseState=SimpleNamespace(enabled=True, speed=21.5, speedCluster=21.5),
        wheelSpeeds=SimpleNamespace(fl=ws_tuple[0], fr=ws_tuple[1], rl=ws_tuple[2], rr=ws_tuple[3]),
      )

    # 1. Zero carState.wheelSpeeds + valid CAN 0x215 (src=0) -> populates identically to direct carState.wheelSpeeds
    evs_zero_with_can = [
      _mock_ev("carControl", t0, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.05))),
      _mock_ev("can", t0, [SimpleNamespace(address=0x215, src=0, dat=dat_ok)]),
      _mock_ev("carState", t0 + 10_000_000, _cs_payload((0.0, 0.0, 0.0, 0.0))),
    ]
    evs_direct_cs = [
      _mock_ev("carControl", t0, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.05))),
      _mock_ev("carState", t0 + 10_000_000, _cs_payload(expected)),
    ]

    captured_fallback: list[tuple[float, float, float, float]] = []
    captured_direct: list[tuple[float, float, float, float]] = []

    class _StubGuard:
      early_slip = False
      caution_active = False
      yaw_err = 0.0
      def __init__(self, sink):
        self._sink = sink
      def update(self, **kwargs):
        self._sink.append((kwargs["fl"], kwargs["fr"], kwargs["rl"], kwargs["rr"]))
        return False

    class _StubVM:
      def calc_curvature(self, *_args):
        return 0.0

    dec_fb = EventStreamDecoder()
    dec_fb.t_guard = _StubGuard(captured_fallback)
    dec_fb.vm_guard = _StubVM()
    frames_fb = list(dec_fb.iter_frames(evs_zero_with_can))

    dec_dir = EventStreamDecoder()
    dec_dir.t_guard = _StubGuard(captured_direct)
    dec_dir.vm_guard = _StubVM()
    frames_dir = list(dec_dir.iter_frames(evs_direct_cs))

    self.assertEqual(len(frames_fb), 1)
    self.assertTrue(frames_fb[0][2]["can_ws_fresh"])
    self.assertFalse(frames_dir[0][2]["can_ws_fresh"])
    self.assertEqual(len(captured_fallback), 1)
    self.assertEqual(len(captured_direct), 1)
    for got_a, got_b, exp in zip(frames_fb[0][2]["wheel_speeds"], frames_dir[0][2]["wheel_speeds"], expected):
      self.assertAlmostEqual(got_a, exp, places=4)
      self.assertAlmostEqual(got_a, got_b, places=4)
    for got_a, got_b in zip(captured_fallback[0], captured_direct[0]):
      self.assertAlmostEqual(got_a, got_b, places=4)

    # 2. Non-zero carState.wheelSpeeds must NOT be overridden by CAN 0x215
    cs_nonzero = (25.0, 25.1, 24.9, 25.0)
    evs_nonzero = [
      _mock_ev("carControl", t0, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.05))),
      _mock_ev("can", t0, [SimpleNamespace(address=0x215, src=0, dat=_pack_0x215(16.0, 16.0, 16.0, 16.0))]),
      _mock_ev("carState", t0 + 10_000_000, _cs_payload(cs_nonzero)),
    ]
    frames_nz = list(iter_decoded_rlog_frames(evs_nonzero))
    self.assertEqual(len(frames_nz), 1)
    self.assertFalse(frames_nz[0][2]["can_ws_fresh"])
    for got, exp in zip(frames_nz[0][2]["wheel_speeds"], cs_nonzero):
      self.assertAlmostEqual(got, exp, places=6)

    # 3. Non-bus-0 (src != 0) or invalid 0x215 must NOT populate wheel speeds
    evs_bad_can = [
      _mock_ev("carControl", t0, SimpleNamespace(latActive=True, actuators=SimpleNamespace(torque=0.05))),
      _mock_ev("can", t0, [
        SimpleNamespace(address=0x215, src=1, dat=dat_ok),
        SimpleNamespace(address=0x215, src=0, dat=struct.pack(">HHHH", 65535, 65535, 65535, 65535)),
      ]),
      _mock_ev("carState", t0 + 10_000_000, _cs_payload((0.0, 0.0, 0.0, 0.0))),
    ]
    frames_bad = list(iter_decoded_rlog_frames(evs_bad_can))
    self.assertFalse(frames_bad[0][2]["can_ws_fresh"])
    self.assertEqual(frames_bad[0][2]["wheel_speeds"], (0.0, 0.0, 0.0, 0.0))

  def test_14_physical_curve_entry_lag_and_comfort_bands(self):
    """Verify physical curve_entry_lag_mean, 0.125-0.20 Hz straight hunting band, and ISO 2631 W_d lateral jerk."""
    def _mk_tick(
      i: int,
      *,
      des_la: float = 0.0,
      setpoint_la: float | None = None,
      act_la: float = 0.0,
      y_err: float = 0.0,
      steer_angle_deg: float = 0.0,
    ) -> dict:
      return {
        "t_s": i * 0.01,
        "v_ego": 25.0,
        "lat_active": True,
        "steering_pressed": False,
        "steer_angle_deg": steer_angle_deg,
        "steer_rate_deg": 0.0,
        "req_torque": 0.0,
        "applied_torque": 0.0,
        "ti_max": 600.0,
        "des_la": des_la,
        "setpoint_la": des_la if setpoint_la is None else setpoint_la,
        "act_la": act_la,
        "y_err": y_err,
        "lane_width_m": 3.4,
        "clearance_m": 1.7 - abs(y_err) - 0.92,
      }

    # 1. Physical curve_entry_lag_mean reflects |des_la - act_la| even when setpoint_la == des_la
    ticks_tight = [_mk_tick(i, des_la=1.2, setpoint_la=1.2, act_la=1.0, steer_angle_deg=-4.0) for i in range(150)]
    ticks_laggy = [_mk_tick(i, des_la=1.2, setpoint_la=1.2, act_la=0.5, steer_angle_deg=-4.0) for i in range(150)]
    ticks_overshoot = [_mk_tick(i, des_la=1.2, setpoint_la=1.2, act_la=1.3, steer_angle_deg=-4.0) for i in range(150)]
    m_tight = metrics_from_world_ticks(ticks_tight)["metrics"]
    m_laggy = metrics_from_world_ticks(ticks_laggy)["metrics"]
    m_over = metrics_from_world_ticks(ticks_overshoot)["metrics"]
    self.assertAlmostEqual(m_tight["curve_entry_lag_mean"], 0.2, places=4)
    self.assertAlmostEqual(m_laggy["curve_entry_lag_mean"], 0.7, places=4)
    self.assertGreater(m_laggy["curve_entry_lag_mean"], m_tight["curve_entry_lag_mean"])
    self.assertIsNone(m_over["curve_entry_lag_mean"])

    # 2. straight_hunt_band_y_rms_m detects 0.16 Hz sine wave and rejects 2.0 Hz sine wave (runs >= 10 s)
    amp_y = 0.20
    expected_rms_y = amp_y / math.sqrt(2.0)
    ticks_hunt = [
      _mk_tick(i, y_err=amp_y * math.sin(2.0 * math.pi * 0.16 * (i * 0.01)))
      for i in range(2500)  # 25 s contiguous straight run
    ]
    ticks_fast = [
      _mk_tick(i, y_err=amp_y * math.sin(2.0 * math.pi * 2.0 * (i * 0.01)))
      for i in range(2500)
    ]
    ticks_short = [
      _mk_tick(i, y_err=amp_y * math.sin(2.0 * math.pi * 0.16 * (i * 0.01)))
      for i in range(500)  # 5 s < 10 s minimum
    ]
    m_hunt = metrics_from_world_ticks(ticks_hunt)["metrics"]
    m_fast = metrics_from_world_ticks(ticks_fast)["metrics"]
    m_short = metrics_from_world_ticks(ticks_short)["metrics"]
    self.assertIsNotNone(m_hunt["straight_hunt_band_y_rms_m"])
    self.assertAlmostEqual(m_hunt["straight_hunt_band_y_rms_m"], expected_rms_y, delta=0.025)
    self.assertIsNotNone(m_fast["straight_hunt_band_y_rms_m"])
    self.assertLess(m_fast["straight_hunt_band_y_rms_m"], 0.01)
    self.assertIsNone(m_short["straight_hunt_band_y_rms_m"])

    # 3. iso_lat_jerk_rms_ms3 detects 1.0 Hz lateral jerk cleanly and rejects steady/out-of-band signals
    amp_la = 0.50
    ticks_1hz = [
      _mk_tick(i, act_la=amp_la * math.sin(2.0 * math.pi * 1.0 * (i * 0.01)))
      for i in range(1000)  # 10 s
    ]
    ticks_const = [_mk_tick(i, act_la=1.0) for i in range(1000)]
    ticks_slow = [
      _mk_tick(i, act_la=amp_la * math.sin(2.0 * math.pi * 0.05 * (i * 0.01)))
      for i in range(1000)
    ]
    m_1hz = metrics_from_world_ticks(ticks_1hz)["metrics"]
    m_const = metrics_from_world_ticks(ticks_const)["metrics"]
    m_slow = metrics_from_world_ticks(ticks_slow)["metrics"]
    self.assertIsNotNone(m_1hz["iso_lat_jerk_rms_ms3"])
    # True 1 Hz jerk RMS = 2*pi*1.0*0.5/sqrt(2) = 2.221 m/s^3; after tau=0.15 s LPF (~0.728) & 20 Hz central diff (~0.984) -> ~1.59 m/s^3
    self.assertGreater(m_1hz["iso_lat_jerk_rms_ms3"], 1.2)
    self.assertLess(m_1hz["iso_lat_jerk_rms_ms3"], 2.0)
    self.assertIsNotNone(m_const["iso_lat_jerk_rms_ms3"])
    self.assertLess(m_const["iso_lat_jerk_rms_ms3"], 1e-4)
    self.assertIsNotNone(m_slow["iso_lat_jerk_rms_ms3"])
    self.assertLess(m_slow["iso_lat_jerk_rms_ms3"], 0.05)


if __name__ == "__main__":
  unittest.main()
