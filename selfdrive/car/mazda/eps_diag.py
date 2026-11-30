"""Parked-only, strictly read-only UDS 0x22 diagnostic scanner for the Gen1 Mazda EPS (0x730 -> 0x738).

Runs ONLY at the start of an onroad session inside card.py BEFORE ControlsReady is set, while pandad holds
the panda in hardware-enforced SAFETY_ELM327 (steering/cruise actuation is physically blocked by panda firmware
and loggerd is already recording raw CAN frames into rlog).

Safety invariants (all enforced in code, unit-tested in test_mazda_eps_diag.py):
  1. Strictly read-only UDS Service 0x22 (ReadDataByIdentifier) and ISO-TP Flow Control (0x30) in reply
     to a 0x62 positive First Frame from 0x738 on bus 0. Never sends session control, security access,
     write, routine, or IO-control services (0x10/0x27/0x2E/0x2F/0x31).
  2. Strictly addressed to EPS_TX_ADDR (0x730) on EPS_BUS (0), 8-byte padded CAN frames.
  3. Hard standstill gate on EVERY tick: checks CarState.standstill, |CarState.vEgo| <= MAX_SPEED_MPS,
     and raw CAN 0x202 ENGINE_DATA speed (same > 10 raw = 0.1 kph rule as safety_mazda.h). Refuses to start
     or aborts immediately if moving.
  4. One-shot: always clears TiEpsDiag back to False when finishing, aborting, or on any exception, so it
     never stays armed across drives.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Iterable

EPS_TX_ADDR = 0x730
EPS_RX_ADDR = 0x738
EPS_BUS = 0
ENGINE_DATA_ADDR = 0x202
ENGINE_SPEED_MOVING_RAW = 10  # 0.10 kph, matches panda/board/safety/safety_mazda.h

UDS_READ_DID = 0x22
UDS_POSITIVE_READ_DID = 0x62
UDS_NEGATIVE_RESPONSE = 0x7F
ISOTP_SF = 0x0
ISOTP_FF = 0x1
ISOTP_CF = 0x2
ISOTP_FC = 0x3

PARAM_KEY = "TiEpsDiag"
SUMMARY_KEY = "TiEpsDiagSummary"
TEST_ID = "ti_eps_diag"
PROGRESS_KEY = "TiTestProgress"
LIVE_KEY = "_live"

MAX_SPEED_MPS = 0.05
MAX_DURATION_S = 90.0
DID_TIMEOUT_S = 0.04
MULTIFRAME_TIMEOUT_S = 0.15
POLL_INTERVAL_S = 0.05
STATUS_PUBLISH_S = 1.0
TOGGLE_POLL_S = 0.5
MAX_CONSECUTIVE_SILENT_PROBES = 40  # if the first 40 probes (0xF180..F19F + 0x0200..0x0207) get zero replies, ECU is unreachable


def build_default_probe_dids() -> tuple[int, ...]:
  """Curated Mazda Gen1 / Ford-derived PSCM (0x730) read-only UDS DID scan list (~560 DIDs).

  Ordered so standard ECU IDs (0xF180-0xF19F) come first to confirm 0x730 responsiveness, followed by the
  live-data DID ranges used by Mazda Skyactiv / Ford PSCM modules (current, temp, voltage, torque, angle).
  """
  ranges = (
    range(0xF180, 0xF1A0),  # 32: UDS ECU identification (alive check + part/SW numbers)
    range(0x0200, 0x0240),  # 64: Ford/Mazda PSCM torque, current, angle, supply voltage
    range(0x1E00, 0x1E40),  # 64: Mazda Skyactiv EPS live sensor / motor / temp block
    range(0x2000, 0x2040),  # 64: PSCM status / temperature / voltage block
    range(0x2200, 0x2250),  # 80: Mazda Skyactiv live data block
    range(0x3300, 0x3340),  # 64: Ford/Mazda PSCM steering angle, torque, motor current, temp
    range(0x4000, 0x4040),  # 64: Supply voltage (e.g. 0x4028) & thermal / power block
    range(0xD100, 0xD140),  # 64: Dynamic status & sensor diagnostics
    range(0xDD00, 0xDD20),  # 32: Standard Ford/Mazda diagnostic parameters
    range(0xDE00, 0xDE20),  # 32: Standard Ford/Mazda module parameters
  )
  out: list[int] = []
  seen: set[int] = set()
  for r in ranges:
    for did in r:
      if did not in seen:
        seen.add(did)
        out.append(did)
  return tuple(out)


DEFAULT_PROBE_DIDS = build_default_probe_dids()


def encode_read_did_frame(did: int) -> bytes:
  """Encode a strictly read-only 8-byte ISO-TP Single Frame for UDS Service 0x22."""
  if not isinstance(did, int) or not (0 <= did <= 0xFFFF):
    raise ValueError(f"invalid DID: {did!r}")
  return bytes((0x03, UDS_READ_DID, (did >> 8) & 0xFF, did & 0xFF, 0x00, 0x00, 0x00, 0x00))


def encode_flow_control_frame(block_size: int = 0, sep_time_ms: int = 10) -> bytes:
  """Encode an 8-byte ISO-TP Flow Control (Clear To Send) frame."""
  return bytes((0x30, block_size & 0xFF, sep_time_ms & 0xFF, 0x00, 0x00, 0x00, 0x00, 0x00))


def validate_tx_frame(msg: tuple[int, int, bytes, int]) -> tuple[int, int, bytes, int]:
  """Hard runtime guard: only allow read-only 0x22 or ISO-TP FC frames to 0x730 on bus 0."""
  addr, _, dat, bus = msg
  if addr != EPS_TX_ADDR or bus != EPS_BUS or len(dat) != 8:
    raise ValueError(f"blocked non-EPS diagnostic TX: addr={hex(addr)} bus={bus} len={len(dat)}")
  is_read_did = dat[0] == 0x03 and dat[1] == UDS_READ_DID
  is_fc = dat[0] == 0x30
  if not (is_read_did or is_fc):
    raise ValueError(f"blocked non-read-only UDS frame: {dat.hex()}")
  return msg


def raw_engine_speed_moving(frames: Iterable[tuple[int, bytes, int]]) -> bool:
  """Check raw CAN 0x202 ENGINE_DATA speed on bus 0 (matches safety_mazda.h: > 10 raw = 0.1 kph)."""
  for addr, dat, bus in frames:
    if bus == EPS_BUS and addr == ENGINE_DATA_ADDR and len(dat) >= 4:
      raw_speed = (dat[2] << 8) | dat[3]
      if raw_speed > ENGINE_SPEED_MOVING_RAW:
        return True
  return False


def unpack_can_packets(can_strs: Iterable[bytes]) -> list[tuple[int, bytes, int]]:
  """Decode raw capnp can packets (from card.py drain_sock_raw) into (address, bytes, src) tuples."""
  out: list[tuple[int, bytes, int]] = []
  if not can_strs:
    return out
  import cereal.messaging as messaging
  for raw in can_strs:
    pkt = messaging.log_from_bytes(raw)
    for c in pkt.can:
      out.append((int(c.address), bytes(c.dat), int(c.src)))
  return out


@dataclass
class DidRecord:
  did: int
  first_payload: bytes
  last_payload: bytes
  rx_count: int = 1
  changed_bytes: set[int] = field(default_factory=set)

  def update(self, payload: bytes) -> None:
    self.rx_count += 1
    n = min(len(self.first_payload), len(payload))
    for i in range(n):
      if payload[i] != self.first_payload[i]:
        self.changed_bytes.add(i)
    if len(payload) != len(self.first_payload):
      for i in range(n, max(len(self.first_payload), len(payload))):
        self.changed_bytes.add(i)
    self.last_payload = payload

  def to_dict(self) -> dict:
    return {
      "did": f"0x{self.did:04X}",
      "length": len(self.last_payload),
      "first_hex": self.first_payload.hex(),
      "last_hex": self.last_payload.hex(),
      "changed_bytes": sorted(self.changed_bytes),
      "rx_count": self.rx_count,
    }


class ParkedEpsDiag:
  """Non-blocking 100 Hz state machine for parked read-only Mazda EPS (0x730) UDS 0x22 logging."""

  def __init__(
    self,
    params,
    params_memory=None,
    *,
    probe_dids: Iterable[int] = DEFAULT_PROBE_DIDS,
    max_duration_s: float = MAX_DURATION_S,
    did_timeout_s: float = DID_TIMEOUT_S,
    poll_interval_s: float = POLL_INTERVAL_S,
    max_silent_probes: int = MAX_CONSECUTIVE_SILENT_PROBES,
  ):
    self._params = params
    self._mem = params_memory
    self._probe_dids = tuple(probe_dids)
    self._max_duration_s = float(max_duration_s)
    self._did_timeout_s = float(did_timeout_s)
    self._poll_interval_s = float(poll_interval_s)
    self._max_silent_probes = int(max_silent_probes)

    self._start_s: float | None = None
    self._last_toggle_check_s: float = 0.0
    self._last_status_s: float = 0.0
    self._phase: str = "discover"  # "discover" -> "poll" -> "done"
    self._probe_idx: int = 0
    self._poll_idx: int = 0
    self._poll_dids: list[int] = []
    self._next_poll_s: float = 0.0

    # Active in-flight DID request state
    self._inflight_did: int | None = None
    self._inflight_sent_s: float = 0.0
    self._rx_expected_len: int = 0
    self._rx_buf: bytearray = bytearray()
    self._rx_next_sn: int = 1
    self._rx_multiframe: bool = False

    # Counters & results
    self._probed_count: int = 0
    self._ecu_any_reply: bool = False
    self._total_replies: int = 0
    self._records: dict[int, DidRecord] = {}
    self._done: bool = False
    self._reason: str = ""
    self._seq: int = 0

  @property
  def done(self) -> bool:
    return self._done

  @property
  def reason(self) -> str:
    return self._reason

  @property
  def phase(self) -> str:
    return self._phase

  @property
  def discovered_dids(self) -> list[int]:
    return sorted(self._records)

  def summary(self, now_s: float | None = None) -> dict:
    elapsed = 0.0 if self._start_s is None else max(0.0, (now_s if now_s is not None else time.monotonic()) - self._start_s)
    return {
      "version": 1,
      "tx_addr": f"0x{EPS_TX_ADDR:03X}",
      "rx_addr": f"0x{EPS_RX_ADDR:03X}",
      "bus": EPS_BUS,
      "status": self._reason or self._phase,
      "elapsed_s": round(elapsed, 2),
      "probed_count": self._probed_count,
      "discovered_count": len(self._records),
      "live_poll_dids": [f"0x{d:04X}" for d in self._poll_dids],
      "total_replies": self._total_replies,
      "discovered": [self._records[d].to_dict() for d in sorted(self._records)],
    }

  def _is_moving(self, cs, frames: list[tuple[int, bytes, int]]) -> bool:
    if cs is not None:
      if not bool(getattr(cs, "standstill", False)):
        return True
      v_ego = float(getattr(cs, "vEgo", 0.0))
      if abs(v_ego) > MAX_SPEED_MPS:
        return True
    return raw_engine_speed_moving(frames)

  def _clear_inflight(self) -> None:
    self._inflight_did = None
    self._rx_expected_len = 0
    self._rx_buf.clear()
    self._rx_next_sn = 1
    self._rx_multiframe = False

  def _record_payload(self, did: int, payload: bytes) -> None:
    self._ecu_any_reply = True
    self._total_replies += 1
    rec = self._records.get(did)
    if rec is None:
      self._records[did] = DidRecord(did=did, first_payload=payload, last_payload=payload)
    else:
      rec.update(payload)

  def _handle_rx(self, frames: list[tuple[int, bytes, int]], now_s: float) -> list[tuple[int, int, bytes, int]]:
    """Process any 0x738 bus-0 ISO-TP replies for the current in-flight DID. Returns optional FC TX frames."""
    tx_out: list[tuple[int, int, bytes, int]] = []
    if self._inflight_did is None:
      return tx_out

    for addr, dat, bus in frames:
      if bus != EPS_BUS or addr != EPS_RX_ADDR or len(dat) < 2:
        continue
      pci = (dat[0] >> 4) & 0x0F

      if pci == ISOTP_SF:
        sf_len = dat[0] & 0x0F
        if sf_len < 1 or 1 + sf_len > len(dat):
          continue
        body = dat[1:1 + sf_len]
        if body[0] == UDS_NEGATIVE_RESPONSE and len(body) >= 3 and body[1] == UDS_READ_DID:
          # Negative response (e.g. 0x31 RequestOutOfRange): ECU is alive, DID unsupported -> advance immediately
          self._ecu_any_reply = True
          self._clear_inflight()
          break
        if body[0] == UDS_POSITIVE_READ_DID and len(body) >= 3:
          rx_did = (body[1] << 8) | body[2]
          if rx_did == self._inflight_did:
            self._record_payload(rx_did, bytes(body[3:]))
            self._clear_inflight()
            break

      elif pci == ISOTP_FF:
        ff_len = ((dat[0] & 0x0F) << 8) | dat[1]
        if ff_len < 4 or len(dat) < 5:
          continue
        body = dat[2:]
        if body[0] == UDS_POSITIVE_READ_DID:
          rx_did = (body[1] << 8) | body[2]
          if rx_did == self._inflight_did:
            self._ecu_any_reply = True
            self._rx_expected_len = ff_len
            self._rx_buf = bytearray(body)
            self._rx_next_sn = 1
            self._rx_multiframe = True
            self._inflight_sent_s = now_s
            tx_out.append(validate_tx_frame((EPS_TX_ADDR, 0, encode_flow_control_frame(), EPS_BUS)))

      elif pci == ISOTP_CF and self._rx_multiframe:
        sn = dat[0] & 0x0F
        if sn != (self._rx_next_sn & 0x0F):
          # Out-of-order consecutive frame: abandon this sample cleanly and advance
          self._clear_inflight()
          break
        self._rx_next_sn = (self._rx_next_sn + 1) & 0x0F
        self._rx_buf.extend(dat[1:])
        self._inflight_sent_s = now_s
        if len(self._rx_buf) >= self._rx_expected_len:
          full = bytes(self._rx_buf[:self._rx_expected_len])
          if len(full) >= 3 and full[0] == UDS_POSITIVE_READ_DID:
            rx_did = (full[1] << 8) | full[2]
            if rx_did == self._inflight_did:
              self._record_payload(rx_did, full[3:])
          self._clear_inflight()
          break

    return tx_out

  def _status_line(self, now_s: float) -> str:
    if self._phase == "discover":
      return f"Scanning EPS DIDs ({self._probed_count}/{len(self._probe_dids)}) - keep parked"
    if self._phase == "poll":
      elapsed = 0 if self._start_s is None else int(now_s - self._start_s)
      rem = max(0, int(self._max_duration_s) - elapsed)
      return f"Recording {len(self._poll_dids)} EPS DIDs ({rem}s left) - turn wheel L/R"
    return f"EPS scan {self._reason}: {len(self._records)} DIDs"

  def _publish_status(self, now_s: float, *, final: bool = False) -> None:
    """Publish live status & progress into TiTestProgress so the Tests screen stays informed."""
    elapsed = 0.0 if self._start_s is None else max(0.0, now_s - self._start_s)
    status = self._status_line(now_s)[:80]
    self._seq += 1
    try:
      raw = self._mem.get(PROGRESS_KEY) if self._mem is not None else None
      if not raw and self._params is not None:
        raw = self._params.get(PROGRESS_KEY)
      doc = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw) if raw else {}
      if not isinstance(doc, dict):
        doc = {}
    except Exception:
      doc = {}

    entry = doc.get(TEST_ID)
    if not isinstance(entry, dict):
      entry = {}
    entry["all"] = round(min(self._max_duration_s, elapsed), 2)
    doc[TEST_ID] = entry

    live = {
      "seq": self._seq,
      "t": round(time.time(), 1),
      "on": [] if final else [TEST_ID],
      "active": [] if final else [TEST_ID],
      "status": {TEST_ID: status},
    }
    doc_mem = dict(doc)
    doc_mem[LIVE_KEY] = live
    try:
      if self._mem is not None:
        self._mem.put_nonblocking(PROGRESS_KEY, json.dumps(doc_mem))
      if final and self._params is not None:
        doc_flash = {k: v for k, v in doc.items() if k != LIVE_KEY}
        self._params.put_nonblocking(PROGRESS_KEY, json.dumps(doc_flash))
    except Exception:
      pass

  def finish(self, reason: str, now_s: float | None = None) -> None:
    """Terminate the scan, ALWAYS clear TiEpsDiag to False, and persist the discovered DID summary."""
    if self._done:
      return
    t = time.monotonic() if now_s is None else now_s
    self._done = True
    self._phase = "done"
    self._reason = reason
    self._clear_inflight()
    try:
      if self._params is not None:
        self._params.put_bool_nonblocking(PARAM_KEY, False)
    except Exception:
      try:
        if self._params is not None:
          self._params.put_bool(PARAM_KEY, False)
      except Exception:
        pass
    try:
      payload = json.dumps(self.summary(t))
      if self._mem is not None:
        self._mem.put_nonblocking(SUMMARY_KEY, payload)
      if self._params is not None:
        self._params.put_nonblocking(SUMMARY_KEY, payload)
    except Exception:
      pass
    self._publish_status(t, final=True)

  def step(
    self,
    now_s: float,
    cs,
    frames: list[tuple[int, bytes, int]],
  ) -> tuple[list[tuple[int, int, bytes, int]], bool]:
    """Run one 10 ms tick of the parked EPS diagnostic scan.

    Returns (can_sends, done). Every frame in can_sends passes validate_tx_frame.
    """
    if self._done:
      return [], True

    if self._start_s is None:
      self._start_s = now_s
      self._last_toggle_check_s = now_s
      self._last_status_s = now_s - STATUS_PUBLISH_S

    # 1. Hard standstill check on EVERY tick
    if self._is_moving(cs, frames):
      self.finish("aborted_moving", now_s)
      return [], True

    # 2. Check duration limit
    if now_s - self._start_s >= self._max_duration_s:
      self.finish("done", now_s)
      return [], True

    # 3. Periodically check if the user turned TiEpsDiag OFF
    if self._params is not None and (now_s - self._last_toggle_check_s) >= TOGGLE_POLL_S:
      self._last_toggle_check_s = now_s
      try:
        if not self._params.get_bool(PARAM_KEY):
          self.finish("aborted_toggle_off", now_s)
          return [], True
      except Exception:
        pass

    # 4. Process incoming 0x738 ISO-TP replies
    tx_msgs = self._handle_rx(frames, now_s)

    # 5. Timeout check on in-flight request
    if self._inflight_did is not None:
      limit = MULTIFRAME_TIMEOUT_S if self._rx_multiframe else self._did_timeout_s
      if (now_s - self._inflight_sent_s) >= limit:
        self._clear_inflight()

    # 6. Schedule next read-only 0x22 request if idle
    if self._inflight_did is None:
      if self._phase == "discover":
        if not self._ecu_any_reply and self._probed_count >= self._max_silent_probes:
          self.finish("aborted_no_ecu", now_s)
          return [], True
        if self._probe_idx < len(self._probe_dids):
          did = self._probe_dids[self._probe_idx]
          self._probe_idx += 1
          self._probed_count += 1
          self._inflight_did = did
          self._inflight_sent_s = now_s
          tx_msgs.append(validate_tx_frame((EPS_TX_ADDR, 0, encode_read_did_frame(did), EPS_BUS)))
        else:
          # Transition to Phase 2: continuously poll all non-static (non-0xF1xx) discovered DIDs
          live = [d for d in sorted(self._records) if not (0xF180 <= d <= 0xF1FF)]
          self._poll_dids = live if live else sorted(self._records)
          if not self._poll_dids:
            self.finish("done_no_dids", now_s)
            return [], True
          self._phase = "poll"
          self._poll_idx = 0
          self._next_poll_s = now_s

      if self._phase == "poll" and self._inflight_did is None and now_s >= self._next_poll_s:
        did = self._poll_dids[self._poll_idx % len(self._poll_dids)]
        self._poll_idx += 1
        self._inflight_did = did
        self._inflight_sent_s = now_s
        self._next_poll_s = now_s + self._poll_interval_s
        tx_msgs.append(validate_tx_frame((EPS_TX_ADDR, 0, encode_read_did_frame(did), EPS_BUS)))

    # 7. Publish 1 Hz live progress to TiTestProgress
    if (now_s - self._last_status_s) >= STATUS_PUBLISH_S:
      self._last_status_s = now_s
      self._publish_status(now_s, final=False)

    return tx_msgs, False
