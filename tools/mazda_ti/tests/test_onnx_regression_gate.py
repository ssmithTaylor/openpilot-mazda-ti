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
) -> dict:
  return {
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
  }


def _make_model_doc(overrides: dict | None = None) -> dict:
  roads = [
    _make_road("road-0037", min_clr=0.55, ex_bnc=None, str_sd=0.085, jrk=0.080),
    _make_road("road-0075", min_clr=0.32, ex_bnc=0.31, str_sd=0.095, jrk=0.145),
    _make_road("road-0078", min_clr=0.28, ex_bnc=0.36, str_sd=0.090, jrk=0.160),
  ]
  doc = {
    "PHASE2B_COLD": copy.deepcopy(roads),
    "PHASE2B_WARM": copy.deepcopy(roads),
  }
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


if __name__ == "__main__":
  unittest.main()
