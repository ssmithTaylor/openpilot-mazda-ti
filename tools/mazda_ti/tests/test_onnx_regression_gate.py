"""Unit tests for the automated 3-model ONNX baseline-diff regression gate."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import onnx_regression_gate as gate


def _make_road(
  road_id: str,
  *,
  min_clr: float = 0.35,
  ex_bnc: float | None = 0.25,
  str_sd: float = 0.08,
  jrk: float = 0.12,
  crossings: int = 0,
  sat_s: float = 0.0,
  ff_opp: int = 0,
  completed: bool = True,
  off_road: bool = False,
  dur_s: float = 48.0,
  dist_m: float = 950.0,
  set_plus: int = 0,
  set_minus: int = 0,
  net_steps: int | None = None,
) -> dict:
  row = {
    "road_id": road_id,
    "completed": completed,
    "off_road": off_road,
    "lane_crossings": crossings,
    "min_clearance_m": min_clr,
    "exit_bounce_max_m": ex_bnc,
    "straight_y_sd_m": str_sd,
    "lat_jerk_rms": jrk,
    "torque_sat_s": sat_s,
    "ff_opposing_p_on_unwind_ticks": ff_opp,
    "max_abs_ff_hor_on_unwind": 0.04 if ff_opp > 0 else 0.0,
    "dur_s": dur_s,
    "dist_m": dist_m,
    "n_set_plus_taps": set_plus,
    "n_set_minus_taps": set_minus,
  }
  if net_steps is not None:
    row["net_steps"] = net_steps
  return row


def _make_meta(
  model: str = "vfof223",
  *,
  pruned_control: bool = True,
  git_sha: str = "deadbeef1234",
  provider: str = "cuda",
  timestamp: str = "2026-12-10T17:00:00Z",
  plant_profile: dict | None = None,
) -> dict:
  meta = {
    "schema_version": 1,
    "model": model,
    "pruned_control": pruned_control,
    "git_sha": git_sha,
    "provider": provider,
    "timestamp": timestamp,
  }
  if plant_profile is not None:
    meta["plant_profile"] = plant_profile
  return meta


def _make_model_doc(overrides: dict | None = None, *, meta: dict | None = None) -> dict:
  roads = [
    _make_road("road-0037", min_clr=0.55, ex_bnc=None, str_sd=0.085, jrk=0.080),
    _make_road("road-0075", min_clr=0.32, ex_bnc=0.31, str_sd=0.095, jrk=0.145),
    _make_road("road-0078", min_clr=0.28, ex_bnc=0.36, str_sd=0.090, jrk=0.160),
  ]
  doc: dict = {
    "PHASE2B_COLD": copy.deepcopy(roads),
    "PHASE2B_WARM": copy.deepcopy(roads),
  }
  if meta is not None:
    doc["_meta"] = copy.deepcopy(meta)
  if overrides:
    for cfg_id, road_map in overrides.items():
      for row in doc[cfg_id]:
        if row["road_id"] in road_map:
          row.update(road_map[row["road_id"]])
  return doc


def _write_suite(root: Path, prefix: str, docs_by_model: dict[str, dict], *, underscore: bool = False) -> None:
  sep = "_" if underscore else ""
  for model, doc in docs_by_model.items():
    (root / f"{prefix}{sep}{model}.json").write_text(json.dumps(doc), encoding="utf-8")


class TestOnnxRegressionGate(unittest.TestCase):
  def _tmp_pair(self) -> tuple[Path, Path]:
    td = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    self.addCleanup(td.cleanup)
    base = Path(td.name) / "base"
    cand = Path(td.name) / "cand"
    base.mkdir()
    cand.mkdir()
    return base, cand

  def test_pass_identical_and_improved_candidate(self):
    base_dir, cand_dir = self._tmp_pair()
    models = ("vfof223", "fof223", "tsf")
    _write_suite(base_dir, "base_run", {m: _make_model_doc() for m in models}, underscore=False)
    # Candidate uses underscore separator and improves clearance / bounce slightly
    cand_docs = {
      m: _make_model_doc({"PHASE2B_WARM": {"road-0078": {"min_clearance_m": 0.295, "exit_bounce_max_m": 0.34}}})
      for m in models
    }
    _write_suite(cand_dir, "cand_run", cand_docs, underscore=True)

    rc = gate.main([
      "--baseline-dir", str(base_dir),
      "--baseline-prefix", "base_run",
      "--candidate-dir", str(cand_dir),
      "--candidate-prefix", "cand_run",
      "--models", ",".join(models),
    ])
    self.assertEqual(rc, 0)

  def test_fail_mean_clr_regression(self):
    base_dir, cand_dir = self._tmp_pair()
    models = ("vfof223", "fof223", "tsf")
    _write_suite(base_dir, "base_", {m: _make_model_doc() for m in models})
    cand_docs = {m: _make_model_doc() for m in models}
    # Regress mean_clr on vfof223 PHASE2B_COLD by -0.010 m (> 0.005 m tol) while min_clr stays within 0.015 m
    for row in cand_docs["vfof223"]["PHASE2B_COLD"]:
      row["min_clearance_m"] -= 0.010
    _write_suite(cand_dir, "cand_", cand_docs)

    cmps = gate.evaluate_gate(
      baseline_dir=base_dir,
      baseline_prefix="base_",
      candidate_dir=cand_dir,
      candidate_prefix="cand_",
      models=models,
    )
    vf_cold = [c for c in cmps if c.model == "vfof223" and c.config_id == "PHASE2B_COLD"][0]
    self.assertFalse(vf_cold.passed)
    self.assertTrue(any("mean_clr=" in f for f in vf_cold.failures), vf_cold.failures)
    rc = gate.main([
      "--baseline-dir", str(base_dir),
      "--baseline-prefix", "base_",
      "--candidate-dir", str(cand_dir),
      "--candidate-prefix", "cand_",
    ])
    self.assertEqual(rc, 1)

  def test_fail_max_exbnc_regression_relative_and_absolute(self):
    base_dir, cand_dir = self._tmp_pair()
    models = ("vfof223", "fof223", "tsf")
    _write_suite(base_dir, "base_", {m: _make_model_doc() for m in models})
    cand_docs = {m: _make_model_doc() for m in models}
    # Relative regression: +0.04 m on fof223 PHASE2B_WARM road-0078 (> +0.025 m tol)
    cand_docs["fof223"]["PHASE2B_WARM"][2]["exit_bounce_max_m"] = 0.40
    # Absolute cap violation: 0.60 m on tsf PHASE2B_COLD road-0075 (> 0.55 m abs cap)
    cand_docs["tsf"]["PHASE2B_COLD"][1]["exit_bounce_max_m"] = 0.60
    _write_suite(cand_dir, "cand_", cand_docs)

    cmps = gate.evaluate_gate(
      baseline_dir=base_dir,
      baseline_prefix="base_",
      candidate_dir=cand_dir,
      candidate_prefix="cand_",
      models=models,
    )
    fof_warm = [c for c in cmps if c.model == "fof223" and c.config_id == "PHASE2B_WARM"][0]
    tsf_cold = [c for c in cmps if c.model == "tsf" and c.config_id == "PHASE2B_COLD"][0]
    self.assertFalse(fof_warm.passed)
    self.assertTrue(any("max_exBnc=" in f and "road-0078" in f for f in fof_warm.failures), fof_warm.failures)
    self.assertFalse(tsf_cold.passed)
    self.assertTrue(any("abs cap" in f and "road-0075" in f for f in tsf_cold.failures), tsf_cold.failures)

  def test_fail_ff_opposing_p_on_unwind_ticks_nonzero(self):
    base_dir, cand_dir = self._tmp_pair()
    models = ("vfof223", "fof223", "tsf")
    _write_suite(base_dir, "base_", {m: _make_model_doc() for m in models})
    cand_docs = {m: _make_model_doc() for m in models}
    cand_docs["vfof223"]["PHASE2B_WARM"][1]["ff_opposing_p_on_unwind_ticks"] = 7
    _write_suite(cand_dir, "cand_", cand_docs)

    cmps = gate.evaluate_gate(
      baseline_dir=base_dir,
      baseline_prefix="base_",
      candidate_dir=cand_dir,
      candidate_prefix="cand_",
      models=models,
    )
    vf_warm = [c for c in cmps if c.model == "vfof223" and c.config_id == "PHASE2B_WARM"][0]
    self.assertFalse(vf_warm.passed)
    self.assertTrue(
      any("ff_opposing_p_on_unwind_ticks=7" in f and "road-0075=7" in f for f in vf_warm.failures),
      vf_warm.failures,
    )

  def test_fail_missing_road(self):
    base_dir, cand_dir = self._tmp_pair()
    models = ("vfof223", "fof223", "tsf")
    _write_suite(base_dir, "base_", {m: _make_model_doc() for m in models})
    cand_docs = {m: _make_model_doc() for m in models}
    # Drop road-0078 from tsf PHASE2B_WARM
    cand_docs["tsf"]["PHASE2B_WARM"] = [r for r in cand_docs["tsf"]["PHASE2B_WARM"] if r["road_id"] != "road-0078"]
    _write_suite(cand_dir, "cand_", cand_docs)

    cmps = gate.evaluate_gate(
      baseline_dir=base_dir,
      baseline_prefix="base_",
      candidate_dir=cand_dir,
      candidate_prefix="cand_",
      models=models,
    )
    tsf_warm = [c for c in cmps if c.model == "tsf" and c.config_id == "PHASE2B_WARM"][0]
    self.assertFalse(tsf_warm.passed)
    self.assertTrue(any("missing candidate roads" in f and "road-0078" in f for f in tsf_warm.failures), tsf_warm.failures)

  def test_fail_closed_codex_empty_road_only_row(self):
    """Codex counterexample #1: candidate row containing only a matching road_id MUST FAIL."""
    base_rows = [_make_road("road-0075")]
    cand_rows = [{"road_id": "road-0075"}]
    cmp = gate.compare_config("vfof223", "PHASE2B_WARM", base_rows, cand_rows, gate.GateTolerances())
    self.assertFalse(cmp.passed)
    self.assertTrue(any("missing required" in f for f in cmp.failures), cmp.failures)
    self.assertTrue(any("incomplete roads" in f for f in cmp.failures), cmp.failures)
    self.assertTrue(any("off_road" in f for f in cmp.failures), cmp.failures)

  def test_fail_closed_codex_1000_taps_and_60s_saturation(self):
    """Codex counterexample #2: 1000 SET+, 1000 SET-, 60 s saturation with fixed lateral metrics MUST FAIL."""
    base_rows = [_make_road("road-0075", sat_s=0.2)]
    cand_row = _make_road("road-0075", sat_s=60.0)
    cand_row["n_set_plus_taps"] = 1000
    cand_row["n_set_minus_taps"] = 1000
    cmp = gate.compare_config("vfof223", "PHASE2B_WARM", base_rows, [cand_row], gate.GateTolerances())
    self.assertFalse(cmp.passed)
    self.assertTrue(any("torque_sat_s=" in f for f in cmp.failures), cmp.failures)
    self.assertTrue(any("excess cruise taps" in f for f in cmp.failures), cmp.failures)
    self.assertTrue(any("reversing cruise taps" in f for f in cmp.failures), cmp.failures)

  def test_fail_closed_duplicate_road_ids_and_int_booleans_and_nan(self):
    """Duplicate road IDs, integer completed=0 / off_road=1, non-finite values, and zero exposure MUST FAIL."""
    base_rows = [_make_road("road-0075"), _make_road("road-0078")]
    # Duplicate road_id
    dup_cand = [_make_road("road-0075"), _make_road("road-0075"), _make_road("road-0078")]
    cmp_dup = gate.compare_config("fof223", "PHASE2B_COLD", base_rows, dup_cand, gate.GateTolerances())
    self.assertFalse(cmp_dup.passed)
    self.assertTrue(any("duplicate road_id" in f for f in cmp_dup.failures), cmp_dup.failures)

    # Integer completed=0 and off_road=1 (escaped `is False` / `is True` previously!)
    int_bool_cand = [_make_road("road-0075"), _make_road("road-0078")]
    int_bool_cand[0]["completed"] = 0  # type: ignore[assignment]
    int_bool_cand[1]["off_road"] = 1   # type: ignore[assignment]
    cmp_ib = gate.compare_config("fof223", "PHASE2B_COLD", base_rows, int_bool_cand, gate.GateTolerances())
    self.assertFalse(cmp_ib.passed)
    self.assertTrue(any("must be bool" in f and "completed" in f for f in cmp_ib.failures), cmp_ib.failures)
    self.assertTrue(any("must be bool" in f and "off_road" in f for f in cmp_ib.failures), cmp_ib.failures)
    self.assertTrue(any("incomplete roads" in f for f in cmp_ib.failures), cmp_ib.failures)
    self.assertTrue(any("off_road" in f for f in cmp_ib.failures), cmp_ib.failures)

    # Non-finite NaN / Inf and absent/zero exposure
    nan_cand = [_make_road("road-0075"), _make_road("road-0078")]
    nan_cand[0]["min_clearance_m"] = float("nan")
    nan_cand[1]["dur_s"] = 0.0
    cmp_nan = gate.compare_config("fof223", "PHASE2B_COLD", base_rows, nan_cand, gate.GateTolerances())
    self.assertFalse(cmp_nan.passed)
    self.assertTrue(any("finite float" in f for f in cmp_nan.failures), cmp_nan.failures)
    self.assertTrue(any("exposure" in f for f in cmp_nan.failures), cmp_nan.failures)

  def test_fail_closed_adversarial_hole1_negative_6m_clearance(self):
    """Adversarial payload #3 (Hole 1): -6.0 m clearance with off_road=False & crossings=0 MUST FAIL even if identical on baseline."""
    b = _make_road("road-0075", min_clr=-6.0, off_road=False, crossings=0, sat_s=0.0)
    c = _make_road("road-0075", min_clr=-6.0, off_road=False, crossings=0, sat_s=0.0)
    cmp = gate.compare_config("vfof223", "PHASE2B_WARM", [b], [c], gate.GateTolerances())
    self.assertFalse(cmp.passed)
    self.assertTrue(any("min_clearance_m=-6.0000" in f and "abs floor" in f for f in cmp.failures), cmp.failures)

    # Also fail if baseline is clean (+0.35 m) and candidate drops to 0.0 m with loose relative tolerance
    b_ok = _make_road("road-0075", min_clr=0.35)
    c_zero = _make_road("road-0075", min_clr=0.0)
    cmp_zero = gate.compare_config(
      "vfof223", "PHASE2B_WARM", [b_ok], [c_zero],
      gate.GateTolerances(min_clr_tol=1.0, mean_clr_tol=1.0),
    )
    self.assertFalse(cmp_zero.passed)
    self.assertTrue(any("abs floor" in f for f in cmp_zero.failures), cmp_zero.failures)

  def test_fail_closed_adversarial_hole2_unmatched_extra_candidate_road(self):
    """Adversarial payload #4 (Hole 2): unmatched extra candidate road MUST FAIL (exact 1-to-1 road set match)."""
    base_rows = [_make_road("road-0075", min_clr=0.35), _make_road("road-0078", min_clr=0.30)]
    cand_rows = [
      _make_road("road-0075", min_clr=0.35),
      _make_road("road-0078", min_clr=0.30),
      _make_road("road-0099", min_clr=0.95),  # extra road attempting to dilute means
    ]
    cmp = gate.compare_config("vfof223", "PHASE2B_COLD", base_rows, cand_rows, gate.GateTolerances())
    self.assertFalse(cmp.passed)
    self.assertTrue(any("unmatched extra candidate roads" in f and "road-0099" in f for f in cmp.failures), cmp.failures)

  def test_fail_closed_adversarial_hole3_corrupt_or_invalid_baseline(self):
    """Adversarial payload #5 (Hole 3): incomplete/off-road/corrupt baseline MUST FAIL even when candidate is clean."""
    cand_clean = [_make_road("road-0075", min_clr=0.40)]
    for bad_label, mut in (
      ("incomplete", {"completed": False}),
      ("off_road", {"off_road": True}),
      ("crossings", {"lane_crossings": 2}),
      ("ff_opp", {"ff_opposing_p_on_unwind_ticks": 3}),
      ("ex_bnc_abs", {"exit_bounce_max_m": 0.75}),
    ):
      base_bad = [_make_road("road-0075", min_clr=0.40)]
      base_bad[0].update(mut)
      cmp = gate.compare_config("fof223", "PHASE2B_WARM", base_bad, cand_clean, gate.GateTolerances())
      self.assertFalse(cmp.passed, f"Expected REGRESSION for corrupt baseline ({bad_label})")
      self.assertTrue(any("invalid baseline" in f for f in cmp.failures), (bad_label, cmp.failures))

  def test_fail_closed_adversarial_hole4_bilateral_absent_exposure_and_taps(self):
    """Adversarial payload #6 (Hole 4): bilaterally omitted dur_s/dist_m/tap counters or truncated net_steps MUST FAIL."""
    b_no_exp = _make_road("road-0075")
    c_no_exp = _make_road("road-0075")
    for k in ("dur_s", "dist_m", "n_set_plus_taps", "n_set_minus_taps"):
      del b_no_exp[k]
      del c_no_exp[k]
    cmp = gate.compare_config("tsf", "PHASE2B_COLD", [b_no_exp], [c_no_exp], gate.GateTolerances())
    self.assertFalse(cmp.passed)
    self.assertTrue(any("missing required exposure field 'dur_s'" in f for f in cmp.failures), cmp.failures)
    self.assertTrue(any("missing required exposure field 'dist_m'" in f for f in cmp.failures), cmp.failures)
    self.assertTrue(any("missing required cruise tap counter" in f for f in cmp.failures), cmp.failures)

    # Also reject 1 vs 1000 inference steps and 50% duration truncation
    b_full = _make_road("road-0075", dur_s=50.0, dist_m=1000.0, net_steps=1000)
    c_trunc = _make_road("road-0075", dur_s=25.0, dist_m=500.0, net_steps=1)
    cmp_trunc = gate.compare_config("tsf", "PHASE2B_COLD", [b_full], [c_trunc], gate.GateTolerances())
    self.assertFalse(cmp_trunc.passed)
    self.assertTrue(any("truncated exposure dur_s" in f for f in cmp_trunc.failures), cmp_trunc.failures)
    self.assertTrue(any("truncated exposure dist_m" in f for f in cmp_trunc.failures), cmp_trunc.failures)
    self.assertTrue(any("truncated exposure net_steps" in f for f in cmp_trunc.failures), cmp_trunc.failures)

  def test_fail_closed_adversarial_numeric_string_nested_nan_and_nan_tolerance(self):
    """Adversarial payload #7: numeric strings, booleans for floats, nested NaN, and NaN tolerances MUST FAIL."""
    b = _make_road("road-0075")
    c_str = _make_road("road-0075")
    c_str["min_clearance_m"] = "0.5"  # type: ignore[assignment]
    c_str["straight_y_sd_m"] = True   # type: ignore[assignment]
    c_str["extra_nested"] = {"sub": [0.1, float("nan")]}
    cmp_str = gate.compare_config("vfof223", "PHASE2B_WARM", [b], [c_str], gate.GateTolerances())
    self.assertFalse(cmp_str.passed)
    self.assertTrue(any("min_clearance_m" in f and "finite float" in f for f in cmp_str.failures), cmp_str.failures)
    self.assertTrue(any("straight_y_sd_m" in f and "finite float" in f for f in cmp_str.failures), cmp_str.failures)
    self.assertTrue(any("extra_nested.sub[1]" in f and "non-finite float" in f for f in cmp_str.failures), cmp_str.failures)

    # NaN tolerance must fail closed instead of disabling comparisons
    cmp_nan_tol = gate.compare_config(
      "vfof223", "PHASE2B_WARM", [b], [_make_road("road-0075")],
      gate.GateTolerances(min_clr_tol=float("nan")),
    )
    self.assertFalse(cmp_nan_tol.passed)
    self.assertTrue(any("invalid tolerance min_clr_tol" in f for f in cmp_nan_tol.failures), cmp_nan_tol.failures)

  def test_fail_closed_adversarial_provenance_pruned_false_and_require_provenance(self):
    """Adversarial payload #8: provenance pruned_control=False, missing required _meta, or plant mismatch MUST FAIL."""
    base_dir, cand_dir = self._tmp_pair()
    models = ("vfof223",)

    # (a) pruned_control=False in candidate _meta MUST fail even without --require-provenance
    _write_suite(base_dir, "b_", {"vfof223": _make_model_doc(meta=_make_meta("vfof223", pruned_control=True))})
    _write_suite(cand_dir, "c_", {"vfof223": _make_model_doc(meta=_make_meta("vfof223", pruned_control=False))})
    rc_legacy = gate.main([
      "--baseline-dir", str(base_dir), "--baseline-prefix", "b_",
      "--candidate-dir", str(cand_dir), "--candidate-prefix", "c_",
      "--models", "vfof223",
    ])
    self.assertEqual(rc_legacy, 1)

    # (b) --require-provenance rejects docs without _meta
    _write_suite(base_dir, "nometa_b_", {"vfof223": _make_model_doc()})
    _write_suite(cand_dir, "nometa_c_", {"vfof223": _make_model_doc()})
    rc_missing = gate.main([
      "--baseline-dir", str(base_dir), "--baseline-prefix", "nometa_b_",
      "--candidate-dir", str(cand_dir), "--candidate-prefix", "nometa_c_",
      "--models", "vfof223",
      "--require-provenance",
    ])
    self.assertEqual(rc_missing, 1)

    # (c) Mismatched plant_profile between baseline and candidate MUST fail
    _write_suite(base_dir, "pm_b_", {"vfof223": _make_model_doc(meta=_make_meta("vfof223", plant_profile={"preset": "nominal"}))})
    _write_suite(cand_dir, "pm_c_", {"vfof223": _make_model_doc(meta=_make_meta("vfof223", plant_profile={"preset": "test_car"}))})
    cmps_pm = gate.evaluate_gate(
      baseline_dir=base_dir, baseline_prefix="pm_b_",
      candidate_dir=cand_dir, candidate_prefix="pm_c_",
      models=models, require_provenance=True,
    )
    self.assertTrue(all(not c.passed for c in cmps_pm))
    self.assertTrue(any("plant_profile mismatch" in f for f in cmps_pm[0].failures), cmps_pm[0].failures)

    # (d) Valid matching provenance with pruned_control=True PASSES --require-provenance
    prof = {"preset": "unbiased_nominal", "rack_tau_s": 0.55}
    _write_suite(base_dir, "ok_b_", {"vfof223": _make_model_doc(meta=_make_meta("vfof223", git_sha="aaa111", plant_profile=prof))})
    _write_suite(cand_dir, "ok_c_", {"vfof223": _make_model_doc(meta=_make_meta("vfof223", git_sha="bbb222", plant_profile=prof))})
    rc_ok = gate.main([
      "--baseline-dir", str(base_dir), "--baseline-prefix", "ok_b_",
      "--candidate-dir", str(cand_dir), "--candidate-prefix", "ok_c_",
      "--models", "vfof223",
      "--require-provenance",
    ])
    self.assertEqual(rc_ok, 0)

  def test_calibrated_legit_curve_taps_and_held_bend_still_pass(self):
    """Calibrated gates must NOT false-fire on legitimate 19 down / 6 up taps or 3.45 s held bend at 0.405 m clearance."""
    b = _make_road("road-0075", min_clr=0.405, sat_s=3.0, dur_s=48.0, dist_m=950.0, set_minus=18, set_plus=5)
    c = _make_road("road-0075", min_clr=0.405, sat_s=3.45, dur_s=48.0, dist_m=950.0, set_minus=19, set_plus=6)
    cmp = gate.compare_config("vfof223", "PHASE2B_WARM", [b], [c], gate.GateTolerances())
    self.assertTrue(cmp.passed, cmp.failures)


if __name__ == "__main__":
  unittest.main()
