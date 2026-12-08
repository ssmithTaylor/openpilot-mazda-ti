"""Unit tests for `tools.mazda_ti.rlog_signal_id_fit`."""
from __future__ import annotations

import numpy as np
import pytest

from tools.mazda_ti.rlog_signal_id_fit import (
  decode_0x075,
  decode_0x078_ay,
  decode_0x240,
  decode_0x241,
  decode_0x24a,
  decode_lkas_req_12,
  disambiguate_0x075_signal,
  estimate_lag_ms,
  filter_fopdt,
  fit_coulomb_deadzone,
  fit_fopdt_dynamics,
  ols_regression,
  plant_forward_vec,
  sanitize_drive_label,
)


def test_sanitize_drive_label_strips_route_hashes_and_paths() -> None:
  assert sanitize_drive_label("rlogs-002f") == "drive_002f"
  assert sanitize_drive_label("drive_0026_wet") == "drive_0026_wet"
  # Ensure 8hex--10hex route hash is stripped if ever passed
  clean = sanitize_drive_label("/data/0000002f--abcdef1234--5")
  assert "abcdef1234" not in clean
  assert clean.startswith("drive_")


def test_can_decoders_bit_exact() -> None:
  # 0x075: b23 = 2050 -> low12 off2000 = +50; b45 = 18500
  d75 = bytes([0x12, 0x00, (2050 >> 8) & 0xFF, 2050 & 0xFF, (18500 >> 8) & 0xFF, 18500 & 0xFF, 0, 0])
  dec = decode_0x075(d75)
  assert dec["ctr"] == 0x12
  assert dec["b23_u16_be"] == 2050
  assert dec["b23_12_off2000"] == 50
  assert dec["b23_top4"] == 0
  assert dec["b45_u16_be"] == 18500

  # 0x240: STEER_TORQUE_SENSOR = +10 (137), SENSOR1 = -5 (123), STEER_TORQUE_MOTOR = -123.4 (-1234 raw15)
  raw15_neg = (-1234) & 0x7FFF
  d240 = bytes([137, 0, 0, 0, 123, (raw15_neg >> 8) & 0x7F, raw15_neg & 0xFF, 0])
  mot, sens, s1 = decode_0x240(d240)
  assert sens == pytest.approx(10.0)
  assert s1 == pytest.approx(-5.0)
  assert mot == pytest.approx(-123.4)

  # Positive motor torque (+456.7)
  raw15_pos = 4567
  d240_p = bytes([127, 0, 0, 0, 128, (raw15_pos >> 8) & 0x7F, raw15_pos & 0xFF, 0])
  mot_p, sens_p, _ = decode_0x240(d240_p)
  assert sens_p == pytest.approx(0.0)
  assert mot_p == pytest.approx(456.7)

  # 0x241: lkas_req=+200 (2248), rate=+10.0 deg/s (32808), lkas_eff=-150 (1898), blocked=True
  req_raw = 2248
  rate_raw = int((10.0 + 8192.0) / 0.25)
  eff_raw = 1898
  d241 = bytes([
    (req_raw >> 8) & 0x0F,
    req_raw & 0xFF,
    (rate_raw >> 8) & 0xFF,
    rate_raw & 0xFF,
    (eff_raw >> 4) & 0xFF,
    (eff_raw & 0x0F) << 4,
    0x04,
    0x00,
  ])
  eff, req, rate, blk = decode_0x241(d241)
  assert eff == pytest.approx(-150.0)
  assert req == pytest.approx(200.0)
  assert rate == pytest.approx(10.0)
  assert blk is True

  # 0x243 / 0x249 12-bit signed request
  req_neg = (-320) + 2048
  assert decode_lkas_req_12(bytes([(req_neg >> 8) & 0x0F, req_neg & 0xFF])) == pytest.approx(-320.0)

  # 0x24A TI_FEEDBACK
  ti_tq, ti_st, ti_rd = decode_0x24a(bytes([127 - 15, 0, 0, 3, 0, 0, 1, 0]))
  assert ti_tq == pytest.approx(-15.0)
  assert ti_st == 3
  assert ti_rd is True

  # 0x078 VEHICLE_ACC_Y = +1.000 m/s^2 -> raw = 5096 = 0x13E8
  raw_y = 5096
  d78 = bytes([0, (raw_y >> 12) & 0x01, (raw_y >> 4) & 0xFF, (raw_y & 0x0F) << 4, 0, 0, 0, 0])
  assert decode_0x078_ay(d78) == pytest.approx(1.0, abs=1e-6)


def test_estimate_lag_ms_recovers_exact_delay() -> None:
  rng = np.random.default_rng(42)
  t = np.arange(0.0, 20.0, 0.01)
  x = np.sin(2.0 * np.pi * 0.4 * t) + 0.5 * np.sin(2.0 * np.pi * 1.1 * t)
  # Shift y so y lags x by +30 ms (3 samples)
  y = np.roll(x, 3) + rng.normal(0.0, 0.01, size=x.size)
  y[:3] = x[0]
  res = estimate_lag_ms(x, y, dt=0.01, max_lag_samples=20)
  assert res["lag_ms"] == pytest.approx(30.0, abs=2.0)
  assert res["r_at_best_lag"] > 0.995


def test_synthetic_fopdt_theta_tau_recovery_across_speed_bins() -> None:
  """Verify FOPDT system-ID recovers ground-truth (theta, tau, gain) across distinct speed regimes."""
  rng = np.random.default_rng(123)
  dt = 0.01
  t = np.arange(0.0, 40.0, dt)

  # Two speed regimes with distinct (theta, tau, gain)
  cases = [
    {"theta_true": 0.14, "tau_true": 0.42, "gain_true": 0.95},
    {"theta_true": 0.22, "tau_true": 0.85, "gain_true": 1.08},
  ]
  for case in cases:
    u_segs, y_segs, m_segs = [], [], []
    d_true = int(round(case["theta_true"] / dt))
    for seg in range(3):
      # Rich multi-sine + step-like curve excitation
      u = (
        0.9 * np.sin(2.0 * np.pi * 0.12 * t + seg)
        + 0.6 * np.sin(2.0 * np.pi * 0.31 * t + 0.7 * seg)
        + 0.4 * np.tanh(3.0 * np.sin(2.0 * np.pi * 0.07 * t))
      )
      y_clean = case["gain_true"] * filter_fopdt(u, d_true, case["tau_true"], dt=dt) + 0.03
      y_noisy = y_clean + rng.normal(0.0, 0.03, size=t.size)
      mask = np.ones(t.size, dtype=bool)
      mask[:200] = False  # mimic partial engagement mask inside segment
      mask[1800:2100] = False
      u_segs.append(u)
      y_segs.append(y_noisy)
      m_segs.append(mask)

    fit = fit_fopdt_dynamics(u_segs, y_segs, m_segs, dt=dt)
    assert fit["theta_s"] == pytest.approx(case["theta_true"], abs=0.015)
    assert fit["tau_s"] == pytest.approx(case["tau_true"], abs=0.03)
    assert fit["gain"] == pytest.approx(case["gain_true"], abs=0.03)
    assert fit["r2"] > 0.99


def test_synthetic_coulomb_fc_recovery_linear_and_plant() -> None:
  """Verify Coulomb deadzone fitting recovers physical F_c and beats pure linear."""
  rng = np.random.default_rng(77)
  n = 6000
  u = rng.uniform(-300.0, 300.0, size=n)
  u = u[np.abs(u) >= 25.0]
  v = rng.uniform(15.0, 30.0, size=u.size)

  # Case 1: Pure Coulomb linear ground truth (F_c = 52 counts, gain = 0.0045 m/s^2/cnt)
  fc_true = 52.0
  g_true = 0.0045
  y_lin = g_true * np.sign(u) * np.maximum(0.0, np.abs(u) - fc_true) + rng.normal(0.0, 0.03, size=u.size)
  res1 = fit_coulomb_deadzone(u, y_lin)
  assert res1["coulomb_linear"]["fc_counts"] == pytest.approx(fc_true, abs=1.5)
  assert res1["coulomb_linear"]["gain_ms2_per_cnt"] == pytest.approx(g_true, rel=0.03)
  assert res1["coulomb_linear"]["rmse_ms2"] < res1["linear"]["rmse_ms2"] * 0.5

  # Case 2: Plant-forward with physical Coulomb offset (F_c = 45 counts, alpha = 1.0)
  u_full = rng.uniform(-520.0, 520.0, size=8000)
  u_full = u_full[np.abs(u_full) >= 30.0]
  v_full = rng.uniform(18.0, 30.0, size=u_full.size)
  fc_plant = 45.0
  u_eff = np.sign(u_full) * np.maximum(0.0, np.abs(u_full) - fc_plant)
  y_plant = plant_forward_vec(u_eff, v_full) + rng.normal(0.0, 0.03, size=u_full.size)

  res2 = fit_coulomb_deadzone(u_full, y_plant, v=v_full)
  assert res2["plant_coulomb"]["fc_counts"] == pytest.approx(fc_plant, abs=1.5)
  assert res2["plant_coulomb"]["alpha"] == pytest.approx(1.0, abs=0.03)
  assert res2["plant_coulomb"]["rmse_ms2"] < res2["plant_scaled"]["rmse_ms2"] * 0.5
  # Low-torque bin shows < 0.55 raw ratio before Coulomb correction and ~1.0 after!
  b_low = res2["torque_bins"]["80_120"]
  b_hi = res2["torque_bins"]["300_400"]
  assert b_low["ratio_raw_y_over_plant"] < 0.60
  assert b_hi["ratio_raw_y_over_plant"] > 0.78
  assert b_low["ratio_after_coulomb"] == pytest.approx(1.0, abs=0.06)


def test_0x075_disambiguation_yaw_vs_sas_and_lat_accel() -> None:
  """Verify 0x075 disambiguator separates chassis yaw rate from SAS across speed & slip regimes."""
  rng = np.random.default_rng(99)
  n = 4000
  # Mix standstill parking (huge SAS, zero yaw), low-speed, high-speed, and wet-slip!
  v = np.concatenate([
    np.full(500, 0.5),       # standstill/crawl
    np.full(1000, 8.0),      # low speed
    np.full(1500, 26.0),     # high speed
    np.full(1000, 20.0),     # wet slip
  ])
  sa = np.concatenate([
    180.0 * np.sin(np.linspace(0, 4 * np.pi, 500)),
    40.0 * np.sin(np.linspace(0, 6 * np.pi, 1000)),
    8.0 * np.sin(np.linspace(0, 8 * np.pi, 1500)),
    25.0 * np.sin(np.linspace(0, 6 * np.pi, 1000)),
  ])
  # Kinematic yaw rate = v * sa / (sr * wheelbase * 57.3), reduced by 55% during wet understeer slip!
  slip_factor = np.ones(n)
  slip_factor[3000:] = 0.45
  yaw_left = slip_factor * (v * np.deg2rad(sa)) / (19.4 * 2.70)
  roll = 0.03 * np.sin(np.linspace(0, 10 * np.pi, n))
  cent_la = v * yaw_left
  spec_la = cent_la + 9.81 * np.sin(roll)

  # True 0x075 b45 = yaw sensor (scale 0.0001724 rad/s per count, zero = 18000)
  b45_raw = 18000.0 + yaw_left / 0.0001724 + rng.normal(0.0, 2.0, size=n)
  # True 0x075 b23 = chassis lateral accel sensor (94 counts per m/s^2, offset -14)
  b23_raw = 94.0 * spec_la - 14.0 + rng.normal(0.0, 1.5, size=n)

  refs = {
    "yaw_imu_dm_left_rads": yaw_left,
    "sas_angle_deg_left": sa,
    "centripetal_v_yaw_left_ms2": cent_la,
    "specific_la_left_ms2": spec_la,
  }
  regimes = {
    "all_moving": v >= 2.0,
    "standstill_crawl": (v < 1.5) & (np.abs(sa) >= 5.0),
    "low_speed": (v >= 3.0) & (v < 13.0),
    "high_speed": v >= 22.0,
    "wet_slip": np.arange(n) >= 3000,
  }

  out_b45 = disambiguate_0x075_signal(b45_raw, refs, regimes)
  assert out_b45["overall_best_ref"] == "yaw_imu_dm_left_rads"
  assert out_b45["by_regime"]["all_moving"]["yaw_imu_dm_left_rads"]["r2"] > 0.999
  assert out_b45["by_regime"]["all_moving"]["sas_angle_deg_left"]["r2"] < 0.90
  assert out_b45["by_regime"]["all_moving"]["yaw_imu_dm_left_rads"]["slope"] == pytest.approx(0.0001724, rel=0.01)
  assert out_b45["by_regime"]["all_moving"]["yaw_imu_dm_left_rads"]["zero_raw"] == pytest.approx(18000.0, abs=10.0)
  # Physical invariance: true yaw slope stays constant across low_speed, high_speed, and wet_slip,
  # whereas spurious SAS slope shifts >2x with speed!
  s_yaw_lo = out_b45["by_regime"]["low_speed"]["yaw_imu_dm_left_rads"]["slope"]
  s_yaw_hi = out_b45["by_regime"]["high_speed"]["yaw_imu_dm_left_rads"]["slope"]
  s_yaw_wet = out_b45["by_regime"]["wet_slip"]["yaw_imu_dm_left_rads"]["slope"]
  assert s_yaw_hi == pytest.approx(s_yaw_lo, rel=0.02)
  assert s_yaw_wet == pytest.approx(s_yaw_lo, rel=0.02)
  s_sa_lo = out_b45["by_regime"]["low_speed"]["sas_angle_deg_left"]["slope"]
  s_sa_hi = out_b45["by_regime"]["high_speed"]["sas_angle_deg_left"]["slope"]
  assert abs(s_sa_lo / s_sa_hi) > 2.5

  out_b23 = disambiguate_0x075_signal(b23_raw, refs, regimes)
  assert out_b23["overall_best_ref"] == "specific_la_left_ms2"
  assert out_b23["by_regime"]["all_moving"]["specific_la_left_ms2"]["r2"] > 0.995
  assert out_b23["by_regime"]["all_moving"]["specific_la_left_ms2"]["r2"] > out_b23["by_regime"]["all_moving"]["centripetal_v_yaw_left_ms2"]["r2"]


def test_ols_regression_recovers_coefficients_and_delta_r2() -> None:
  rng = np.random.default_rng(7)
  n = 1000
  x1 = rng.normal(0.0, 200.0, size=n)
  x2 = rng.normal(0.0, 100.0, size=n)
  x3 = rng.normal(0.0, 5.0, size=n)
  y = 1.2 + 0.5 * x1 + 0.8 * x2 + 0.0 * x3 + rng.normal(0.0, 2.0, size=n)
  res = ols_regression(np.column_stack([x1, x2, x3]), y, ["u_ti", "lkas_eff", "noise_feat"])
  assert res["r2"] > 0.999
  assert res["coefs"]["u_ti"] == pytest.approx(0.5, abs=0.01)
  assert res["coefs"]["lkas_eff"] == pytest.approx(0.8, abs=0.01)
  assert res["drop_one_delta_r2"]["u_ti"] > 0.4
  assert res["drop_one_delta_r2"]["noise_feat"] < 1e-4
