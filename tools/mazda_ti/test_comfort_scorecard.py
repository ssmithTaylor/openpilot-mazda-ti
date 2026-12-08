"""Unit tests for the 4-axis physical Comfort Scorecard."""
from __future__ import annotations

import math
import unittest

import numpy as np

from tools.mazda_ti.comfort_scorecard import ComfortAccumulator, _iso_weighted_rms


class TestComfortScorecard(unittest.TestCase):
  def _build_synthetic_drive(
    self,
    *,
    y_noise_m: float,
    ay_osc_amp: float,
    sr_noise_dps: float,
    tq_chatter_amp: float,
    entry_drift_m: float,
    exit_bounce_m: float,
    long_osc_amp: float,
  ) -> dict:
    acc = ComfortAccumulator(dt=0.01)
    rng = np.random.default_rng(42)
    n = 4000  # 40 s: 0-12 s straight, 12-20 s RIGHT curve, 20-28 s straight, 28-36 s LEFT curve, 36-40 s straight
    for i in range(n):
      t = i * 0.01
      v = 24.0
      if 12.0 <= t < 20.0:
        # Smooth RIGHT curve (+1.4 m/s^2)
        s = math.sin(math.pi * (t - 12.0) / 8.0)
        ay_base = 1.4 * s
        y_base = -entry_drift_m * math.exp(-((t - 13.5) / 0.8) ** 2)  # outside of RIGHT turn is LEFT (-y)
      elif 20.0 <= t < 22.5:
        ay_base = 0.0
        y_base = exit_bounce_m * math.sin(math.pi * (t - 20.0) / 1.2) * math.exp(-(t - 20.0))
      elif 28.0 <= t < 36.0:
        # Smooth LEFT curve (-1.4 m/s^2)
        s = math.sin(math.pi * (t - 28.0) / 8.0)
        ay_base = -1.4 * s
        y_base = +entry_drift_m * math.exp(-((t - 29.5) / 0.8) ** 2)  # outside of LEFT turn is RIGHT (+y)
      elif 36.0 <= t < 38.5:
        ay_base = 0.0
        y_base = -exit_bounce_m * math.sin(math.pi * (t - 36.0) / 1.2) * math.exp(-(t - 36.0))
      else:
        ay_base = 0.0
        y_base = 0.0

      ay_body = ay_base + ay_osc_amp * math.sin(2.0 * math.pi * 1.2 * t)
      lane_y = y_base + float(rng.normal(0.0, y_noise_m))
      sr = float(rng.normal(0.0, sr_noise_dps))
      tq = -0.35 * ay_base + tq_chatter_amp * (1.0 if (i % 6) < 3 else -1.0)
      a_ego = long_osc_amp * math.sin(2.0 * math.pi * 0.7 * t)
      acc.add_frame(
        t_s=t,
        v_ego=v,
        ay_body_r=ay_body,
        ay_req_r=ay_base,
        lane_y_r=lane_y,
        steer_deg=-ay_base * 6.0,
        steer_rate_deg=sr,
        torque=tq,
        a_ego=a_ego,
        cruise_on=True,
      )
    return acc.finalize()

  def test_chauffeur_vs_uncomfortable_separation(self):
    calm = self._build_synthetic_drive(
      y_noise_m=0.04,
      ay_osc_amp=0.01,
      sr_noise_dps=0.4,
      tq_chatter_amp=0.001,
      entry_drift_m=0.05,
      exit_bounce_m=0.03,
      long_osc_amp=0.02,
    )
    rough = self._build_synthetic_drive(
      y_noise_m=0.22,
      ay_osc_amp=0.18,
      sr_noise_dps=3.0,
      tq_chatter_amp=0.04,
      entry_drift_m=0.38,
      exit_bounce_m=0.30,
      long_osc_amp=0.45,
    )
    self.assertTrue(calm["safety_gates_passed"])
    self.assertEqual(calm["n_curves"], 2)
    self.assertGreaterEqual(calm["composite_score"], 85.0, f"Calm drive scored too low: {calm}")
    self.assertLessEqual(rough["composite_score"], 50.0, f"Rough drive scored too high: {rough}")
    for axis in ("body_lateral_jerk", "lane_calm_stiction", "curve_arc_trust", "wheel_long_polish"):
      self.assertGreater(
        calm["axis_scores"][axis],
        rough["axis_scores"][axis] + 20.0,
        f"Axis {axis} failed to separate calm vs rough: {calm['axis_scores']} vs {rough['axis_scores']}",
      )

  def test_iso_wd_band_peaks_around_1hz_vs_0_1hz_and_15hz(self):
    dt = 0.01
    t = np.arange(0.0, 20.0, dt)
    rms_1hz = _iso_weighted_rms(np.sin(2.0 * math.pi * 1.0 * t), dt)
    rms_01hz = _iso_weighted_rms(np.sin(2.0 * math.pi * 0.1 * t), dt)
    rms_15hz = _iso_weighted_rms(np.sin(2.0 * math.pi * 15.0 * t), dt)
    self.assertIsNotNone(rms_1hz)
    self.assertGreater(rms_1hz, 4.0 * rms_01hz)
    self.assertGreater(rms_1hz, 10.0 * rms_15hz)

  def test_safety_gate_flag_independent_of_comfort_score(self):
    acc = ComfortAccumulator(dt=0.01)
    for i in range(300):
      acc.add_frame(
        t_s=i * 0.01, v_ego=25.0, ay_body_r=0.0, ay_req_r=0.0,
        lane_y_r=0.0, steer_deg=0.0, steer_rate_deg=0.0, torque=0.0,
      )
    acc.set_safety_counters(lane_crossings=1)
    res = acc.finalize()
    self.assertFalse(res["safety_gates_passed"])
    self.assertEqual(res["safety_counters"]["lane_crossings"], 1)


if __name__ == "__main__":
  unittest.main()
