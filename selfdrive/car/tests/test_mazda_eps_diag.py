"""Unit and safety tests for the parked-only read-only Mazda EPS UDS 0x22 diagnostic scanner."""
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.car.mazda import eps_diag as ed
from openpilot.selfdrive.car.mazda import ti_tests as tt

ROOT = Path(__file__).resolve().parents[3]


class FakeParams:
  def __init__(self, initial=None):
    self.store = dict(initial or {})

  def get(self, key, encoding=None):
    val = self.store.get(key)
    if val is not None and encoding and isinstance(val, bytes):
      return val.decode(encoding)
    return val

  def get_bool(self, key):
    v = self.store.get(key, False)
    return v in (True, "1", b"1", 1)

  def put(self, key, value):
    self.store[key] = value

  def put_nonblocking(self, key, value):
    self.store[key] = value

  def put_bool(self, key, value):
    self.store[key] = bool(value)

  def put_bool_nonblocking(self, key, value):
    self.store[key] = bool(value)


def parked_cs(v_ego=0.0, standstill=True):
  return NS(vEgo=v_ego, standstill=standstill)


def sf_pos(did: int, payload: bytes) -> tuple[int, bytes, int]:
  body = bytes((ed.UDS_POSITIVE_READ_DID, (did >> 8) & 0xFF, did & 0xFF)) + payload
  assert len(body) <= 7
  dat = bytes((len(body),)) + body + bytes(7 - len(body))
  return (ed.EPS_RX_ADDR, dat, ed.EPS_BUS)


def sf_neg(nrc: int = 0x31) -> tuple[int, bytes, int]:
  dat = bytes((0x03, ed.UDS_NEGATIVE_RESPONSE, ed.UDS_READ_DID, nrc, 0, 0, 0, 0))
  return (ed.EPS_RX_ADDR, dat, ed.EPS_BUS)


def engine_speed_frame(raw_speed: int) -> tuple[int, bytes, int]:
  dat = bytes((0, 0, (raw_speed >> 8) & 0xFF, raw_speed & 0xFF, 0, 0, 0, 0))
  return (ed.ENGINE_DATA_ADDR, dat, ed.EPS_BUS)


def test_validate_tx_frame_allows_only_readonly_0x22_and_fc_to_0x730_bus0():
  ok_read = (ed.EPS_TX_ADDR, 0, ed.encode_read_did_frame(0x3301), ed.EPS_BUS)
  ok_fc = (ed.EPS_TX_ADDR, 0, ed.encode_flow_control_frame(), ed.EPS_BUS)
  assert ed.validate_tx_frame(ok_read) == ok_read
  assert ed.validate_tx_frame(ok_fc) == ok_fc

  # Wrong address (steering / TI / other ECU)
  for bad_addr in (0x243, 0x249, 0x7DF, 0x7E0, 0x738):
    with pytest.raises(ValueError):
      ed.validate_tx_frame((bad_addr, 0, ed.encode_read_did_frame(0x3301), ed.EPS_BUS))

  # Wrong bus
  with pytest.raises(ValueError):
    ed.validate_tx_frame((ed.EPS_TX_ADDR, 0, ed.encode_read_did_frame(0x3301), 1))

  # Non-read-only UDS services (session 0x10, security 0x27, write 0x2E, IO ctrl 0x2F, routine 0x31)
  for bad_svc in (0x10, 0x11, 0x27, 0x2E, 0x2F, 0x31, 0x3E):
    dat = bytes((0x03, bad_svc, 0x01, 0x02, 0, 0, 0, 0))
    with pytest.raises(ValueError):
      ed.validate_tx_frame((ed.EPS_TX_ADDR, 0, dat, ed.EPS_BUS))


def test_refuses_immediately_if_moving_and_clears_toggle():
  for cs, frames in [
    (parked_cs(v_ego=0.0, standstill=False), []),
    (parked_cs(v_ego=0.2, standstill=True), []),
    (parked_cs(v_ego=0.0, standstill=True), [engine_speed_frame(ed.ENGINE_SPEED_MOVING_RAW + 1)]),
  ]:
    p = FakeParams({ed.PARAM_KEY: True})
    pm = FakeParams()
    d = ed.ParkedEpsDiag(p, pm, probe_dids=(0xF190, 0x3301))
    tx, done = d.step(10.0, cs, frames)
    assert tx == [] and done is True
    assert d.reason == "aborted_moving"
    assert p.get_bool(ed.PARAM_KEY) is False
    summary = json.loads(p.get(ed.SUMMARY_KEY))
    assert summary["status"] == "aborted_moving"


def test_discovery_polling_multiframe_and_change_tracking():
  p = FakeParams({ed.PARAM_KEY: True})
  pm = FakeParams()
  d = ed.ParkedEpsDiag(p, pm, probe_dids=(0xF190, 0x0201, 0x3301, 0x4028),
                       max_duration_s=5.0, did_timeout_s=0.04, poll_interval_s=0.05)
  cs = parked_cs()

  # Tick 0: sends 0xF190 (static ECU ID -> multiframe reply)
  tx, done = d.step(0.00, cs, [engine_speed_frame(0)])
  assert not done and len(tx) == 1 and tx[0][2] == ed.encode_read_did_frame(0xF190)

  # First Frame for 0xF190: total length 11 bytes (3 header + 8 ASCII "CX5EPS01")
  ff_dat = bytes((0x10, 0x0B, 0x62, 0xF1, 0x90)) + b"CX5"
  tx, done = d.step(0.01, cs, [(ed.EPS_RX_ADDR, ff_dat, ed.EPS_BUS)])
  assert not done and len(tx) == 1 and tx[0][2][0] == 0x30  # Flow Control sent

  # Consecutive Frame 1 completes 0xF190 and immediately sends next probe 0x0201
  cf_dat = bytes((0x21,)) + b"EPS01\x00\x00"
  tx, done = d.step(0.02, cs, [(ed.EPS_RX_ADDR, cf_dat, ed.EPS_BUS)])
  assert not done and 0xF190 in d.discovered_dids
  assert len(tx) == 1 and tx[0][2] == ed.encode_read_did_frame(0x0201)

  # 0x0201 returns negative response 0x7F 0x22 0x31 -> advances immediately to 0x3301
  tx, done = d.step(0.03, cs, [sf_neg(0x31)])
  assert not done and 0x0201 not in d.discovered_dids
  assert len(tx) == 1 and tx[0][2] == ed.encode_read_did_frame(0x3301)

  # 0x3301 returns 2-byte live payload (0x00, 0x10) -> advances to 0x4028
  tx, done = d.step(0.04, cs, [sf_pos(0x3301, b"\x00\x10")])
  assert not done and 0x3301 in d.discovered_dids
  assert len(tx) == 1 and tx[0][2] == ed.encode_read_did_frame(0x4028)

  # 0x4028 returns 1-byte voltage (0x8A) -> discovery complete, transitions to Phase 2 polling (live DIDs only, skipping 0xF190!)
  tx, done = d.step(0.05, cs, [sf_pos(0x4028, b"\x8A")])
  assert not done and d.phase == "poll"
  assert len(tx) == 1 and tx[0][2] == ed.encode_read_did_frame(0x3301)

  # Reply to Phase 2 0x3301 with CHANGED byte 1 (driver turned wheel!)
  tx, done = d.step(0.06, cs, [sf_pos(0x3301, b"\x00\x45")])
  assert not done

  # Advance past duration -> finishes cleanly, clears TiEpsDiag, saves summary
  tx, done = d.step(5.05, cs, [])
  assert tx == [] and done is True
  assert d.reason == "done"
  assert p.get_bool(ed.PARAM_KEY) is False

  summary = json.loads(p.get(ed.SUMMARY_KEY))
  assert summary["status"] == "done"
  assert summary["discovered_count"] == 3
  assert summary["live_poll_dids"] == ["0x3301", "0x4028"]  # 0xF190 skipped during live polling
  by_did = {item["did"]: item for item in summary["discovered"]}
  assert by_did["0xF190"]["first_hex"] == b"CX5EPS01".hex()
  assert by_did["0x3301"]["changed_bytes"] == [1]
  assert by_did["0x3301"]["rx_count"] == 2
  assert by_did["0x4028"]["changed_bytes"] == []


def test_aborts_when_user_toggles_off_or_ecu_silent():
  # Toggle turned OFF mid-run
  p = FakeParams({ed.PARAM_KEY: True})
  pm = FakeParams()
  d = ed.ParkedEpsDiag(p, pm, probe_dids=(0xF190, 0x3301), max_duration_s=60.0)
  d.step(0.0, parked_cs(), [])
  p.put_bool(ed.PARAM_KEY, False)
  tx, done = d.step(0.6, parked_cs(), [])
  assert tx == [] and done is True and d.reason == "aborted_toggle_off"

  # Silent ECU aborts early after max_silent_probes
  p2 = FakeParams({ed.PARAM_KEY: True})
  d2 = ed.ParkedEpsDiag(p2, FakeParams(), probe_dids=tuple(range(0xF180, 0xF190)),
                        did_timeout_s=0.02, max_silent_probes=3)
  t = 0.0
  done = False
  while not done and t < 5.0:
    _, done = d2.step(t, parked_cs(), [])
    t += 0.025
  assert done is True and d2.reason == "aborted_no_ecu"
  assert p2.get_bool(ed.PARAM_KEY) is False


def test_ti_tests_accountant_does_not_count_parked_diag_while_driving():
  tests, errors = tt.load_definitions()
  assert errors == []
  p, pm = FakeParams(), FakeParams()
  acc = tt.TestAccountant(tests, p, pm)
  toggles = NS(ti_dither=False, ti_sweep=False, ti_ladder=False, ti_pulses=False, ti_ident_all=False, ti_eps_diag=True)
  for _ in range(100):
    acc.update(toggles, v_ego=25.0, engaged=True, active_keys=set())
  acc.publish(now=5.0, wall=1000.0)
  doc = json.loads(pm.get(tt.PROGRESS_KEY))
  assert "ti_eps_diag" not in doc or doc["ti_eps_diag"] == {}
  assert doc[tt.LIVE_KEY]["status"]["ti_eps_diag"] == tt.REASON_TEXT["parked_reboot"]


def test_eps_diag_summary_param_registered_and_excluded_from_resets():
  cc = (ROOT / "common/params.cc").read_text(encoding="utf-8")
  variables = (ROOT / "frogpilot/common/frogpilot_variables.py").read_text(encoding="utf-8")
  assert re.search(r'\{"%s",\s*PERSISTENT\}' % ed.SUMMARY_KEY, cc)
  excluded = re.search(r'^EXCLUDED_KEYS = \{(.*?)\}', variables, re.S | re.M).group(1)
  assert '"%s"' % ed.SUMMARY_KEY in excluded
