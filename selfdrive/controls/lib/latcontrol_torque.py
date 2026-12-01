# RUNTIME: runs in controlsd at 100 Hz; gc disabled (see docs/RUNTIME_CONSTRAINTS.md).
# Per call: create no class or closure, keep no container without a bound, nothing that grows with drive time.
import math
import numpy as np
from collections import deque

from cereal import log
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.selfdrive.car.mazda.friction_release import FrictionRelease
from openpilot.selfdrive.car.mazda.lateral_reference import LANE_RELEASE_FLAG, LaneContext, LaneObserver, LaneRelease
from openpilot.selfdrive.car.interfaces import FRICTION_THRESHOLD
from openpilot.selfdrive.controls.lib.drive_helpers import MIN_SPEED, apply_center_deadzone, get_friction
from openpilot.selfdrive.controls.lib.latcontrol import LatControl
from openpilot.selfdrive.controls.lib.pid import PIDController
from openpilot.selfdrive.controls.lib.scalar_np import Interp, clip as _clip, sign as _sign
from openpilot.selfdrive.controls.lib.vehicle_model import ACCELERATION_DUE_TO_GRAVITY

# At higher speeds (25+mph) we can assume:
# Lateral acceleration achieved by a specific car correlates to
# torque applied to the steering rack. It does not correlate to
# wheel slip, or to speed.

# This controller applies torque to achieve desired lateral
# accelerations. To compensate for the low speed effects we
# use a LOW_SPEED_FACTOR in the error. Additionally, there is
# friction in the steering wheel that needs to be overcome to
# move it at all, this is compensated for too.

LOW_SPEED_X = [0, 10, 20, 30]
LOW_SPEED_Y = [15, 13, 10, 5]
# np.interp(v, LOW_SPEED_X, LOW_SPEED_Y) in plain Python (scalar_np: bit for bit numpy's), wrapped back into np.float64 at the call
# sites so everything downstream sees the same type as before
_LOW_SPEED = Interp(LOW_SPEED_X, LOW_SPEED_Y)

MAX_LAT_JERK_UP = 2.5            # m/s^3

# Cars that ship a lateral plant model (CI.lateral_plant) use it instead of a single
# torque-to-lateral-accel gain. Tunables for that path:
FF_SMOOTH_SECONDS = 0.06   # low-pass on the request feeding the feedforward; the model's desired
                           # lateral accel steps at 20 Hz and the feedforward put every step on the wire
FRICTION_DEADZONE = 0.04   # m/s^2 of error below which the friction term is off, so it stops
                           # chattering about noise (measured 250-330 sign flips/min without it)
FRICTION_TORQUE = 0.08     # normalized torque of breakaway help at full error (was 0.10; 0.05 felt slightly sticky
                           # mid-curve with SteerKP=0.55 on 0000035f/360, dialed to 0.08 on 2026-11-30)

# Error-adaptive proportional gain (plant branch). Uses the owner's SteerKP setting as the
# calm floor on straights/gentle bends and ramps linearly up to ADAPTIVE_KP_HI as |error_lsf|
# grows across [ADAPTIVE_KP_ERR_LO, ADAPTIVE_KP_ERR_HI], preserving corner-holding authority
# when SteerKP is lowered for straight-road calm (e.g. 0.50-0.65 -> 0.85).
ADAPTIVE_KP_HI = 0.85      # upper kp reached at ADAPTIVE_KP_ERR_HI
ADAPTIVE_KP_ERR_LO = 0.15  # m/s^2 of |error_lsf| below which kp stays at the base setting
ADAPTIVE_KP_ERR_HI = 0.45  # m/s^2 of |error_lsf| at which kp reaches ADAPTIVE_KP_HI

# Stiction breaker. The rack does not answer a torque command until static friction lets go, and
# measured over 482 stick-then-move events it wanted a median 30 counts more than it was getting
# (p90 91) after sitting still for a median 0.8 s. These fire it only while that is happening.
BREAK_ERR = 0.10           # m/s^2 of error worth unsticking the wheel for
# A stalled rack is not still. Through a real stall the steering rate exceeds 1.0 deg/s on 39 % of
# frames (p75 1.5, p90 3.8) -- it creeps and jitters against stiction rather than stopping dead.
# With the threshold at 1.0 the `stuck` flag had a median run length of TWO frames and only 1 % of
# its runs (52 of 4243) survived the 0.20 s debounce, so the breaker fired at 34 episodes/hr
# against a 317/hr design point and the saturation modulation ran 0.1 s in an entire drive.
#
# Raising the threshold to 2.0 lifts coverage of genuine saturated stalls from 5.8 % to 29.8 % of
# their duration, at a straight-road firing rate of 0.08 % against 0.02 % before -- still, in
# practice, nothing. A leaky counter tolerating 20 % non-stuck frames reaches 42.8 % but triples
# the straight-road rate to 0.27 %; that trade is available if 30 % proves too little, but ripple
# on a straight is what the driver actually feels, so it is not taken by default.
#
# FREE moves with STICK to keep the hysteresis: equal thresholds would chatter the boost on and off.
BREAK_STICK_RATE = 2.0     # deg/s: below this the wheel counts as not moving
BREAK_FREE_RATE = 4.0      # deg/s: above this it is moving and the boost lets go
BREAK_DEBOUNCE = 0.20      # s the condition must hold -- the wheel passes through zero rate on every
                           # direction reversal, and that is not the same thing as being stuck
# Escalating breaker: the target starts near 90 counts and grows toward the existing 180-count
# maximum while the low-rate/error conditions persist. Onset uses the smaller ramp rate;
# withdrawal keeps the previous full ramp rate. This is a bounded command-shaping policy,
# not a demonstrated physical release percentile. Historical release estimates depended on
# TI-contaminated contact classifications, and internal boost variation can clip away before
# transmission. Judge effectiveness from actual outgoing commands and rider-marked motion.
BREAK_STAGE1 = 0.15        # normalized, ~90 counts: initial target
BREAK_MAX = 0.30           # normalized, ~180 counts: unchanged maximum target
BREAK_RAMP = 0.25          # s to reach stage 1, so it is never a step onto the wheel
BREAK_ESCALATE = 1.5       # s of CONTINUED stuck to grow from stage 1 to the ceiling

# Damping ("Damp Steering Swings"). The scallop's engine is stick-slip with ZERO loop damping:
# frame-level traces of two corners on route 0000027e show breakaway overshoot of 0.4-0.45 m/s^2
# past the ask, a command reversal of +600 to -567 counts in 1.1 s on release, and post-corner
# ringing carried entirely by the P term (p swings 1.7 while the integrator swings 0.06-0.21 --
# the integrator is exonerated). The PID has always had the damping input plumbed
# (error_rate = -measurement_rate, filtered at ~2 Hz) with k_d = 0. This turns it on.
#
# Sized by replay on 0000027e: at KD = 0.06 the D term's ring-window rms is 0.071 m/s^2 (24 % of
# P's 0.302) with peaks of 0.175 opposing the ~0.4 overshoot; on straight road it contributes
# ~0.018 rms (~6 counts) on only 10 % of frames because of the rate deadzone, and exactly zero at
# rest. The deadzone is the friction-comp lesson re-applied: a bare gate turns sensor dither into
# rim texture on precisely the roads whose calm is the plant branch's best quality.
# In a stall the wheel rate is zero, so the D term never fights the breaker.
DAMP_KD = 0.06             # la per (m/s^3) of measurement rate
DAMP_RATE_DEADZONE = 0.3   # m/s^3: below this the damping contributes exactly nothing
DAMP_FLAG = 2048           # added to plantState while the toggle is on (for the A/B split)

# Optional smoothing of the finished command ("Smooth Steering Output"). Measured on straight
# road above 60 km/h, the command carries 33 counts RMS above 0.5 Hz -- a third of its total
# variation -- which the rack turns into 0.45 deg of wheel motion and 0.061 m/s^2 of car motion.
# The plan it is following has only 0.6 % of its power up there, so this is the controller's own
# content, not something the road asked for. Whether removing it feels better or just vague is a
# question for the driver, hence the toggle.
OUT_FILTER_TAU = 0.25      # s
OUT_FILTER_FLAG = 8        # added to plantState while active, so a drive can be split on it

# NOTE (2026-11-22): the 0x75 field named STEER_TORQUE / columnTorque is NOT column torque. It is the car's own
# lateral acceleration sensor, about 96-103 counts per m/s^2 (so 202 counts is roughly 2.1 m/s^2), and it includes road
# banking. Checked on recorded drives: parked, it does not move with driver torque; moving, it follows speed x yaw
# rate. The names and the thresholds below are kept as tuned; read "column torque" / "column load" as lateral
# acceleration. No motor-current or unsaturated torque signal has been found on the bus.
# Breakaway prediction, from the unsaturated column torque on 0x75. Across 23 recorded stalls
# (demand over 3.0 m/s^2, command at the clip, wheel stopped for at least 0.30 s) this separates
# the ones that free themselves from the ones that do not, with no overlap: 123-202 counts broke
# free and went on to make the corner, 203-337 stayed locked. Wheel angle does not separate them.
# The margin below 202 is deliberate -- being wrong in the "predict it will recover" direction
# suppresses a warning the driver wanted, so only claim recovery well inside the boundary.
BREAKAWAY_TORQUE = 202.0   # counts of column torque at which the rack stops answering
BREAKAWAY_MARGIN = 25.0    # counts of headroom before claiming the wheel will move

# plantState bits 16, 128 and 256 are RETIRED, never to be reused: stall modulation (bit 16 --
# armed for months, never once triggered in 5 h of corner-heavy logs), the demand cap (bit 128 --
# its sustained sub-ceiling command tripped the interceptor's 0x11 watchdog mid-corner, route
# 00000277), and the lookahead feedforward (bit 256 -- wandered on the road in both its constant
# and demand-gated forms, because it swaps the FF source onto the near-field model plan, which
# mirrors the car's own motion). Old rlogs carry these bits, so their meaning is frozen; the
# decision docs in Stash hold the full evidence and the only terms on which each could return.

# Friction compensation ("Compensate Steering Friction"). The steady map has no friction term,
# and the rack eats a measured, stable slice of every command before anything moves: identified
# on 1.05M stall-excluded quasi-steady state-3 frames across four plant routes (warm, cold, wet),
# the implied command-domain friction is route-stable (47/45/45/48 counts median), direction-
# symmetric (47 left / 50 right), speed-flat (40-50 across 45-120 km/h), and load-dependent --
# ~36 counts at light command rising to ~75-80 at heavy, u_fric ~= 30 + 0.09*|u|. Two other
# instruments independently produce the same number: the breaker study's "median 30 counts more
# than it was getting" (p75 63-91), and the integrator's standing +/-0.08 la trim (~ comp times
# the local slope), which is the loop today paying for this term reactively on every curve.
#
# Applied on the COMMAND after the plant inverse, in the demand's direction, smoothly gated
# through zero so straights stay untouched, and tapered out approaching the clip so it can never
# re-pin the command the demand cap keeps breathing. Deliberately NOT inside the plant model:
# forward(), la_max and the NNFF gain-correction reference stay pure measured maps.
FRIC_COMP_BASE = 30.0      # counts, the Coulomb part
FRIC_COMP_LOAD = 0.09      # counts per count of command, the load-dependent part
FRIC_COMP_MAX = 85.0       # cap near the identified p75; beyond is breaker/stall territory
# The zero gate works on a LOW-PASSED demand with a deadzone, not the instantaneous one: straight
# road carries +-0.1 m/s^2 of demand dither, and a bare tanh gate would turn that into 15-30
# counts of direction-flipping torque at the rim (measured on route 276's straights) -- on
# exactly the roads whose calm is the plant branch's best quality. Filtered and deadzoned, a
# dithering straight reads ~0 while sustained cornering passes the gate within half a second;
# the reactive relay and breaker still own the transients the filter delays.
FRIC_COMP_GATE_TAU = 0.5   # s, low-pass on the demand feeding the gate
FRIC_COMP_LA_DEAD = 0.08   # m/s^2 of filtered demand below which the compensation is exactly zero
FRIC_COMP_LA_SOFT = 0.15   # m/s^2, tanh softness above the deadzone (full by ~0.4 sustained)
FRIC_COMP_KEEPOUT = 0.95   # of u_max: the compensation contributes nothing above this -- near
                           # the ceiling, friction is the breaker's problem, and headroom there
                           # belongs to feedback
FRIC_COMP_MIN_AUTHORITY = 0.5  # m/s^2: below this the actuator set is absent or mid-change and
                               # the inverse already commands almost nothing
FRIC_COMP_FLAG = 512       # added to plantState while the compensation is actually contributing

# Committed setpoint ("Hold the Corner Line"). Measured on routes 0000027a/00000276: in the
# corner-oscillation band (0.4-3 s) the model plan is not an independent target -- it TRAILS the
# car's own motion by 0.1-0.3 s and keeps only ~half its promises at 1 s (self-commitment
# r~0.47). The scallop cycle needs that: rack sticks -> error grows -> breakaway overshoot ->
# the plan eases IN SYMPATHY with the car's swing -> command unloads -> rack re-sticks. This
# filter attacks exactly the sympathetic-release step: the reference the controller tracks (and
# the feedforward it holds) may DEEPEN at the plan's own pace but RELEASES slowly, so one
# overshoot cannot talk the controller out of the corner.
#
# The obvious alternative -- a symmetric low-pass on the reference -- was replayed over the same
# corners and falsified before it reached the car: the mirror and the road overlap in frequency,
# so tau 0.3-0.6 s bought only 3-13 % oscillation-band rejection while adding 250-910 ms to
# every corner entry. The ratchet replays at 70-100 ms median entry cost.
COMMIT_TAU_DEEPEN = 0.10   # s: toward a deeper ask (or any sign conflict) the reference is fast
COMMIT_TAU_RELEASE = 0.60  # s: easing off is slow -- the commitment
# Two hard guards, both from the replay's tail: without them the worst exit overhang was 4.2-4.5 s
# (the ratchet holding an old direction through an S-transition); with them, max 120-160 ms and
# p90 <= 128 ms over 92 corner exits on three routes, while the in-corner commitment stays
# ~+0.045 m/s^2.
COMMIT_MAX_EXTRA = 0.5     # m/s^2 the committed reference may exceed the live ask by, at most
                           #   (the sign-conflict fast path is the other guard, in the filter)
COMMIT_GATE_TAU = 0.5      # s low-pass on |request| feeding the gate, as the friction comp does
COMMIT_GATE_ON = 1.0       # m/s^2 where the commitment starts blending in
COMMIT_GATE_FULL = 1.8     # fully committed here -- real corners, never straights
COMMIT_BLEND_RAMP = 0.5    # s, so the gate's motion and the mid-drive toggle never step
COMMIT_FLAG = 1024         # added to plantState while the commitment is blended in


def ab_weight(frogpilot_toggles, attr):
  """The A/B alternation's blend weight toward "on" for one boolean toggle (selfdrive/car/mazda/ti_ab.py), or None when
  no blend is in force for it: then the controller reads the plain toggle exactly as it always did."""
  weights = getattr(frogpilot_toggles, "ab_weights", None)
  return None if weights is None else weights.get(attr)


class CommitFilter:
  """The asymmetric ratchet: fast toward a deeper (or opposite-signed) ask, slow easing off,
  never more than COMMIT_MAX_EXTRA beyond the live ask. Pure, so it can be replayed and tested."""

  def __init__(self, dt):
    self.a_deepen = 1.0 - math.exp(-dt / COMMIT_TAU_DEEPEN)
    self.a_release = 1.0 - math.exp(-dt / COMMIT_TAU_RELEASE)
    self.x = 0.0

  def update(self, v):
    fast = (v * self.x) < 0.0 or abs(v) > abs(self.x)
    self.x += (self.a_deepen if fast else self.a_release) * (v - self.x)
    lim = abs(v) + COMMIT_MAX_EXTRA
    self.x = float(_clip(self.x, -lim, lim))
    return self.x

def _usable_table(xp, fp):
  """scalar_np.Interp's domain: at least two strictly increasing breakpoints, as many values (else np.interp is kept)."""
  n = len(xp)
  return n >= 2 and n == len(fp) and all(xp[i] < xp[i + 1] for i in range(n - 1))


class PlantPID(PIDController):
  """The TI plant branch's PID: PIDController with its scalar np.interp gains and np.clip limits in plain Python (scalar_np, bit for bit
  numpy 1.26's values; wrapped back into np.float64 so every result has the type it had). Cost (core 4, 2026-11-26): six np.interp and
  two np.clip on one number per cycle were ~190 us of the comma's 10 ms cycle (measured on a little core). A gain table is turned into
  an Interp (one breakpoint: its value) once per change of its values (controlsd assigns a new list every cycle with the same values); any
  other table outside Interp's domain keeps np.interp. Checked against PIDController in selfdrive/controls/lib/tests/test_plant_pid_scalar.py."""

  def __init__(self, *a, **k):
    self._gain_fns = [None, None, None]                 # per gain: [breakpoints, values, Interp or None]
    super().__init__(*a, **k)

  def _gain(self, slot, table):
    xp, fp = table[0], table[1]
    if not (type(xp) in (list, tuple) and type(fp) in (list, tuple)):
      return np.interp(self.speed, xp, fp)            # an array table: as PIDController (never on this car)
    c = self._gain_fns[slot]
    if c is None or not (c[0] == xp and c[1] == fp):  # compared by value, no allocation (a new list with the same values: no change)
      if len(xp) == 1 and len(fp) == 1:
        fn = np.float64(fp[0])                        # np.interp on one breakpoint: that value for every x, NaN included
      else:
        fn = Interp(xp, fp) if _usable_table(xp, fp) else None
      c = self._gain_fns[slot] = [type(xp)(xp), type(fp)(fp), fn]
    fn = c[2]
    if fn is None:
      return np.interp(self.speed, xp, fp)
    return fn if type(fn) is np.float64 else np.float64(fn(self.speed))

  @property
  def k_p(self):
    return self._gain(0, self._k_p)

  @property
  def k_i(self):
    return self._gain(1, self._k_i)

  @property
  def k_d(self):
    return self._gain(2, self._k_d)

  def update(self, error, error_rate=0.0, speed=0.0, feedforward=0., freeze_integrator=False, kp_override=None):
    # PIDController.update with np.clip -> np.float64(scalar_np.clip): the same steps in the same order
    self.speed = speed
    kp = self.k_p if kp_override is None else np.float64(kp_override)
    self.p = kp * float(error)
    self.d = self.k_d * error_rate
    self.f = self.k_f * feedforward

    i_candidate = self.i if freeze_integrator else self.i + self.k_i * self.i_dt * error
    u = self.p + i_candidate + self.d + self.f
    u_sat = np.float64(_clip(u, self.neg_limit, self.pos_limit))

    if u == u_sat:
      self.i = i_candidate
    else:
      if u > self.pos_limit and error < 0:
        self.i = i_candidate
      elif u < self.neg_limit and error > 0:
        self.i = i_candidate

    control = self.p + self.i + self.d + self.f
    self.control = np.float64(_clip(control, self.neg_limit, self.pos_limit))
    return self.control


class LatControlTorque(LatControl):
  def __init__(self, CP, CI, dt):
    super().__init__(CP, CI, dt)
    self.torque_params = CP.lateralTuning.torque
    self.torque_from_lateral_accel = CI.torque_from_lateral_accel()
    self.lateral_accel_from_torque = CI.lateral_accel_from_torque()
    # The plant lookup happens before the PID so the damping gain can be plant-branch-only: the
    # stock path keeps k_d = 0 and its error_rate input stays inert, exactly as upstream.
    self.plant = getattr(CI, "lateral_plant", None)
    self.pid = (PlantPID if self.plant is not None else PIDController)(self.torque_params.kp, self.torque_params.ki,
                                                                       k_d=(DAMP_KD if self.plant is not None else 0.), rate=1/self.dt)
    self.update_limits()
    self.steering_angle_deadzone_deg = self.torque_params.steeringAngleDeadzoneDeg
    self.LATACCEL_REQUEST_BUFFER_NUM_FRAMES = int(1 / self.dt)
    self.requested_lateral_accel_buffer = deque([0.] * self.LATACCEL_REQUEST_BUFFER_NUM_FRAMES , maxlen=self.LATACCEL_REQUEST_BUFFER_NUM_FRAMES)
    self.previous_measurement = 0.0
    self._plant_measurement_initialized = False
    self.measurement_rate_filter = FirstOrderFilter(0.0, 1 / (2 * np.pi * (MAX_LAT_JERK_UP - 0.5)), self.dt)

    # self.plant was looked up above (see the PID construction); a car whose torque -> lateral
    # acceleration relationship is worth inverting properly (more than one actuator, or
    # non-linear) hands us a model of it via CarInterfaceBase.lateral_plant.
    self.ff_filter = FirstOrderFilter(0.0, FF_SMOOTH_SECONDS, self.dt)
    self.fric_gate_filter = FirstOrderFilter(0.0, FRIC_COMP_GATE_TAU, self.dt)
    # Committed reference: one ratchet for the feedforward source, one for the delayed setpoint
    # (the same signal at two delays -- sharing one instance would double-step its state), plus
    # the gate and the blend. All kept warm while inactive so engaging mid-corner is continuous.
    self.commit_ff_filter = CommitFilter(self.dt)
    self.commit_sp_filter = CommitFilter(self.dt)
    self.commit_gate_filter = FirstOrderFilter(0.0, COMMIT_GATE_TAU, self.dt)
    self.commit_blend = 0.0
    self.lane_release = LaneRelease()
    self.friction_release = FrictionRelease()
    self.lane_observer = LaneObserver()
    self._release_context = LaneContext()
    self._model_context_now_ns = 0
    self._camera_context_now_ns = 0
    self.friction_torque = FRICTION_TORQUE
    self.break_frames = 0        # how long the wheel has been stuck with an error worth acting on
    self.break_boost = 0.0       # counts, ramped, signed in the command's frame
    self.out_filter = FirstOrderFilter(0.0, OUT_FILTER_TAU, self.dt)
    self.out_filter_on = 0.0     # blend weight, ramped, so both directions are continuous

  def _check_saturation(self, saturated, CS, steer_limited_by_safety, curvature_limited, expected_to_recover=False):
    # LatControl._check_saturation with np.clip -> np.float64(scalar_np.clip) (cost, 2026-11-26: ~38 us a cycle on the comma);
    # the same values and type (test_plant_pid_scalar.py)
    if (saturated or curvature_limited) and CS.vEgo > self.sat_check_min_speed and not steer_limited_by_safety and not CS.steeringPressed and not expected_to_recover:
      self.sat_time += self.dt
    else:
      self.sat_time -= self.dt
    self.sat_time = np.float64(_clip(self.sat_time, 0.0, self.sat_limit))
    return self.sat_time > (self.sat_limit - 1e-3)

  def update_live_torque_params(self, latAccelFactor, latAccelOffset, friction):
    if self.plant is not None:
      # The plant model carries the shape, so the learned single gain and friction do not apply to
      # it -- a straight line fitted through a curved, clipped, state-dependent plant drifts with
      # whatever roads were driven last. The offset is a different quantity (the lateral accel the
      # car has at zero torque, from device roll misalignment) and is well identified, so keep it.
      self.torque_params.latAccelOffset = float(np.clip(latAccelOffset, -0.6, 0.6))
      return
    self.torque_params.latAccelFactor = latAccelFactor
    self.torque_params.latAccelOffset = latAccelOffset
    self.torque_params.friction = friction
    self.update_limits()

  def reset(self):
    super().reset()
    self.lane_release.reset()
    self.break_frames = 0
    self.break_boost = 0.0
    self.out_filter.x = 0.0
    self.out_filter_on = 0.0
    if self.plant is not None:
      self.plant.reset()

  def update_limits(self):
    self.pid.set_limits(self.lateral_accel_from_torque(self.steer_max, self.torque_params),
                        self.lateral_accel_from_torque(-self.steer_max, self.torque_params))

  def update_model_context(self, model, model_mono, valid, now_ns, camera_now_ns=None):
    if self.plant is not None:
      self._model_context_now_ns = now_ns
      self._camera_context_now_ns = now_ns if camera_now_ns is None else camera_now_ns
      self._release_context = self.lane_observer.update(model, model_mono, valid, now_ns, self._camera_context_now_ns)

  def _plant_state(self, active, CS, fp_car_state, frogpilot_toggles):
    """Tell the plant model which actuators are live. Unknown state (the car state message is
    stale) is treated as 'everything is working', which under-commands rather than over-steers."""
    ti_max = getattr(frogpilot_toggles, "ti_steer_max", None)
    if ti_max is not None and abs(ti_max - self.plant.ti_steer_max) > 0.5:
      self.plant.set_ti_steer_max(ti_max)
    if fp_car_state is None:
      return self.plant.update_state(CS.vEgo, False, 0.0, True, active=active)
    return self.plant.update_state(CS.vEgo, fp_car_state.lkasBlocked, fp_car_state.lkasEffective,
                                   fp_car_state.tiActive, active=active)

  def _update_with_plant(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature,
                         curvature_limited, lat_delay, frogpilot_toggles, fp_car_state):
    pid_log = log.ControlsState.LateralTorqueState.new_message()
    pid_log.version = 2
    # cost (core 4, 2026-11-26): each capnp field read is ~6 us on the comma; the inputs are read once per cycle into locals
    # (the same values: nothing writes them during the cycle)
    v_ego = CS.vEgo
    steering_rate_deg = CS.steeringRateDeg
    steering_pressed = CS.steeringPressed
    roll = params.roll

    # The request is filtered and buffered even while we are not steering, so that engaging mid-corner
    # starts from the truth rather than from a second-old buffer (controlsd feeds the current
    # curvature while latActive is false).
    future_lateral_accel = self.ff_filter.update(desired_curvature * v_ego ** 2)
    self.requested_lateral_accel_buffer.append(future_lateral_accel)
    roll_compensation = roll * ACCELERATION_DUE_TO_GRAVITY

    # Committed reference, see COMMIT_TAU_DEEPEN above. Both ratchets, the gate and the blend run
    # while inactive too (same rationale as the request filter above: engaging mid-corner must
    # start from the truth). The setpoint is read here rather than below for the same reason.
    delay_frames = int(_clip(lat_delay / self.dt, 1, self.LATACCEL_REQUEST_BUFFER_NUM_FRAMES))
    setpoint = self.requested_lateral_accel_buffer[-delay_frames]
    commit_ff = self.commit_ff_filter.update(future_lateral_accel)
    commit_sp = self.commit_sp_filter.update(setpoint)
    commit_on = bool(getattr(frogpilot_toggles, "lat_commit_setpoint", False))
    commit_gate = float(_clip((self.commit_gate_filter.update(abs(future_lateral_accel)) - COMMIT_GATE_ON) /
                                (COMMIT_GATE_FULL - COMMIT_GATE_ON), 0.0, 1.0))
    commit_step = self.dt / COMMIT_BLEND_RAMP
    self.commit_blend += float(_clip((commit_gate if commit_on else 0.0) - self.commit_blend,
                                       -commit_step, commit_step))
    ff_lat_accel = future_lateral_accel + self.commit_blend * (commit_ff - future_lateral_accel)
    tracked_setpoint = setpoint + self.commit_blend * (commit_sp - setpoint)

    diag = pid_log.init('mazdaDiagnostics')
    diag.version = 1
    diag.frictionReleaseVersion = 1
    diag.rawRequest = float(desired_curvature * v_ego ** 2)
    diag.filteredRequest = float(future_lateral_accel)
    diag.delayedRequest = float(setpoint)
    diag.committedFeedforward = float(ff_lat_accel)
    diag.committedSetpoint = float(tracked_setpoint)
    diag.commitBlend = float(self.commit_blend)
    diag.commitFilterFeedforward = float(commit_ff)
    diag.commitFilterSetpoint = float(commit_sp)
    diag.commitGate = float(self.commit_gate_filter.x)
    diag.delayFrames = delay_frames
    diag.fpStateUsed = fp_car_state is not None
    diag.curvatureLimited = bool(curvature_limited)
    diag.settings = sum(int(bool(getattr(frogpilot_toggles, name, False))) << bit for bit, name in enumerate(
      ('lat_commit_setpoint', 'lat_damping', 'lat_friction_comp', 'lat_output_filter', 'lat_no_friction_relay')))
    context = self._release_context
    diag.laneValid = context.valid
    diag.laneReason = context.reason
    diag.cameraAge = context.age
    diag.modelContextNow = self._model_context_now_ns
    diag.cameraContextNow = self._camera_context_now_ns
    diag.laneOffset = context.offset
    diag.laneHeading10 = context.heading10
    diag.laneHeading20 = context.heading20
    diag.laneCurvature10 = context.curvature10
    diag.laneCurvature20 = context.curvature20

    plant_state = self._plant_state(active, CS, fp_car_state, frogpilot_toggles)
    pid_log.plantState = int(plant_state)

    # Keep the damping observer warm during disengagement. Otherwise the first
    # active update divides all intervening vehicle motion by one control tick.
    measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), v_ego, roll)
    measurement = measured_curvature * v_ego ** 2
    rate = (measurement - self.previous_measurement) / self.dt if self._plant_measurement_initialized else 0.0
    measurement_rate = self.measurement_rate_filter.update(rate)
    self.previous_measurement = measurement
    self._plant_measurement_initialized = True

    if not active:
      self.lane_release.reset()
      self.friction_release.reset()
      self.plant.u_prev = 0.0
      self.plant.update_online_alpha(0.0, v_ego, measurement, roll_compensation, 0.0, roll,
                                     steering_rate_deg, steering_pressed, steer_limited_by_safety, active=False)
      self.break_frames = 0
      self.break_boost = 0.0
      pid_log.active = False
      return 0.0, 0.0, pid_log

    # Withdraw only retained commitment when the lane and both request horizons
    # support unwinding. The PID continues to integrate the resulting tracking error.
    ff_lat_accel, tracked_setpoint = self.lane_release.update(
      future_lateral_accel, setpoint, ff_lat_accel, tracked_setpoint, measurement, commit_on, self.dt,
      self._release_context, v_ego, steering_rate_deg, desired_curvature * v_ego ** 2)

    # Wind the integrator against the authority this car actually has in its current state -- at
    # low speed, or with the stock LKAS path blocked, that is a fraction of what it has on the
    # highway, and winding past it only delays the recovery.
    la_max = self.plant.la_max(v_ego)
    self.pid.set_limits(la_max, -la_max)

    # The error tracks the delay-aligned request (the one the car has had time to answer, as
    # upstream does) -- committed in corners, raw otherwise; both computed above.
    lat_accel_offset = self.torque_params.latAccelOffset
    error = tracked_setpoint - measurement
    low_speed_factor = (np.float64(_LOW_SPEED(v_ego)) / max(v_ego, MIN_SPEED)) ** 2
    error_lsf = error + low_speed_factor / self.torque_params.kp * error

    # Feedforward is the demand at the tire, in lateral accel; the model turns it into counts
    # below. latAccelOffset is what the car does at zero torque (device roll misalignment).
    ff = ff_lat_accel - roll_compensation - lat_accel_offset

    # Damping, see DAMP_KD above. Deadzoned so rest is exactly untouched; gated by the toggle so
    # the A/B is clean. With the toggle off the error_rate input is zero and the D term is inert,
    # bit-identical to the pre-damping controller.
    damp_w = ab_weight(frogpilot_toggles, "lat_damping")
    damp_on = bool(getattr(frogpilot_toggles, "lat_damping", False)) if damp_w is None else damp_w > 0.0
    damp_rate = apply_center_deadzone(measurement_rate, DAMP_RATE_DEADZONE) if damp_on else 0.0
    if damp_w is not None:
      damp_rate *= damp_w            # A/B blend: the term fades in or out instead of stepping

    freeze_integrator = steer_limited_by_safety or steering_pressed or v_ego < 5
    integral_before = self.pid.i
    base_kp = float(self.pid.k_p)
    if base_kp < ADAPTIVE_KP_HI:
      err_abs = abs(float(error_lsf))
      if err_abs <= ADAPTIVE_KP_ERR_LO:
        eff_kp = base_kp
      elif err_abs >= ADAPTIVE_KP_ERR_HI:
        eff_kp = ADAPTIVE_KP_HI
      else:
        eff_kp = base_kp + ((err_abs - ADAPTIVE_KP_ERR_LO) / (ADAPTIVE_KP_ERR_HI - ADAPTIVE_KP_ERR_LO)) * (ADAPTIVE_KP_HI - base_kp)
    else:
      eff_kp = base_kp
    output_lataccel = self.pid.update(error_lsf,
                                      -damp_rate,
                                      feedforward=ff,
                                      speed=v_ego,
                                      freeze_integrator=freeze_integrator,
                                      kp_override=eff_kp)

    u_max = self.plant.ti_steer_max
    command = self.plant.inverse(output_lataccel, v_ego)
    inverse_command = command

    # Friction compensation, see FRIC_COMP_BASE above. Proactive (demand-direction), unlike the
    # error-direction relay below; with the feedforward no longer arriving short, the relay and
    # the integrator both have less to make up.
    gate_la = self.fric_gate_filter.update(output_lataccel)
    fric_comp = 0.0
    fric_w = ab_weight(frogpilot_toggles, "lat_friction_comp")
    fric_on = bool(getattr(frogpilot_toggles, "lat_friction_comp", False)) if fric_w is None else fric_w > 0.0
    if fric_on and la_max > FRIC_COMP_MIN_AUTHORITY:
      comp_mag = min(FRIC_COMP_BASE + FRIC_COMP_LOAD * abs(command), FRIC_COMP_MAX)
      comp_mag = min(comp_mag, max(0.0, FRIC_COMP_KEEPOUT * u_max - abs(command)))
      over = max(abs(gate_la) - FRIC_COMP_LA_DEAD, 0.0)
      fric_comp = comp_mag * math.tanh(over / FRIC_COMP_LA_SOFT) * (1.0 if gate_la >= 0 else -1.0)
      fric_comp = self.friction_release.update(
        fric_comp, future_lateral_accel, desired_curvature * v_ego ** 2, measurement,
        self.lane_release.permitted, self.lane_release.elapsed[0], steering_rate_deg, self.dt)
      if fric_w is not None:
        fric_comp *= fric_w              # A/B blend
      command = float(_clip(command + fric_comp, -u_max, u_max))
    else:
      self.friction_release.reset()

    # Breakaway friction, in torque space: what it compensates is stiction in the rack, which is a
    # torque, and in lateral-accel space the same relay becomes hundreds of counts wherever the
    # plant is soft. The dead-zone keeps it from chattering on measurement noise. With no actuator
    # in play there is nothing to break away, so send nothing rather than a standing offset that
    # would step onto the wheel the moment an actuator comes back.
    friction_torque = 0.0
    relay_w = ab_weight(frogpilot_toggles, "lat_no_friction_relay")      # weight of "relay off"
    relay_off = bool(getattr(frogpilot_toggles, "lat_no_friction_relay", False)) if relay_w is None else relay_w >= 1.0
    if la_max > 0.0 and not relay_off:
      friction_torque = self.friction_torque * u_max * float(_clip(
        apply_center_deadzone(error, FRICTION_DEADZONE) / FRICTION_THRESHOLD, -1.0, 1.0))
      if relay_w is not None:
        friction_torque *= 1.0 - relay_w  # A/B blend
    command = float(_clip(command + friction_torque, -u_max, u_max))

    # Preserve the empirical high-column-load stand-down threshold. Column load does not by itself
    # identify tire grip or prove that another steering shape cannot recover. In the cited route
    # 00000283 plateau, changing internal boost was clipped away from the constant outgoing command.
    col_trq = abs(float(getattr(fp_car_state, "columnTorque", 0.0) or 0.0))
    # (will_recover, the lateral-acceleration "rack will recover" test, no longer mutes Take Control: removed, PROPOSAL)
    at_authority_latch = col_trq >= BREAKAWAY_TORQUE

    # The breaker needs sustained tracking error, low wheel rate and no pressed/limiting gate.
    # The TI-derived pressed flag is a controller input, not independent evidence of hand contact.
    # Holding/feedforward torque can oppose tracking error legitimately: a new tighter reference
    # reaches feedforward before the delayed target. Suppress additional breakaway help only when
    # its command direction opposes BOTH effective references. Existing boost still withdraws at
    # the bounded rate below; the guard neither reverses it nor changes the holding command.
    wheel_rate = abs(float(steering_rate_deg))
    stuck = (abs(error) > BREAK_ERR and wheel_rate < BREAK_STICK_RATE
             and not steering_pressed and not steer_limited_by_safety
             and (command * error >= 0.0 or command * (ff_lat_accel - measurement) >= 0.0)
             and not at_authority_latch)
    self.break_frames = self.break_frames + 1 if stuck else 0
    engaged_long_enough = self.break_frames * self.dt >= BREAK_DEBOUNCE
    if engaged_long_enough and wheel_rate < BREAK_FREE_RATE:
      direction = _sign(command) if command != 0.0 else _sign(error)
      # Grow the target only while the low-rate/error conditions remain satisfied.
      stuck_s = self.break_frames * self.dt - BREAK_DEBOUNCE
      escalation = float(_clip(stuck_s / BREAK_ESCALATE, 0.0, 1.0))
      target = (BREAK_STAGE1 + (BREAK_MAX - BREAK_STAGE1) * escalation) * u_max * float(direction)
    else:
      target = 0.0
    # Grow at the stage-1 rate (gentle onset); withdraw at the old full rate, so a kick that
    # worked -- or a closing eligibility gate -- sheds the whole boost in <= 0.25 s as before.
    step_up = BREAK_STAGE1 * u_max * self.dt / BREAK_RAMP
    step_down = BREAK_MAX * u_max * self.dt / BREAK_RAMP
    delta = target - self.break_boost
    toward_zero = abs(target) < abs(self.break_boost) or (target * self.break_boost) < 0
    step = step_down if toward_zero else step_up
    self.break_boost += float(_clip(delta, -step, step))
    command = float(_clip(command + self.break_boost, -u_max, u_max))

    # (PROPOSAL: the "will recover" mute of the saturation report is removed;
    # a clip at the limit counts like any other.)

    # Optional output smoothing. The filter tracks the command even while it is switched off, so
    # turning it on mid-corner continues from where the command already is instead of stepping
    # down to a stale value. It cannot raise anything: the clip below and the rate limiter and
    # the interceptor's own bounds all still apply.
    smooth = bool(getattr(frogpilot_toggles, "lat_output_filter", False))
    command_before_smoothing = command
    filtered = self.out_filter.update(command)
    # Blend rather than switch. Enabling is continuous either way because the filter tracks the
    # command while it is off, but DISABLING would hand back the raw command in one frame -- a step
    # the size of whatever ripple was being removed. Ramping the blend makes both directions
    # continuous, which is the point of a control meant to be flipped while moving.
    self.out_filter_on += float(_clip((1.0 if smooth else 0.0) - self.out_filter_on,
                                        -self.dt / OUT_FILTER_TAU, self.dt / OUT_FILTER_TAU))
    command = float(_clip(command + self.out_filter_on * (filtered - command), -u_max, u_max))

    output_torque = command / u_max
    self.plant.u_prev = -command   # wire convention: actuators.steer is positive left
    self.plant.update_online_alpha(-command, v_ego, measurement, roll_compensation, lat_accel_offset, roll,
                                   steering_rate_deg, steering_pressed, steer_limited_by_safety, active=True)

    if self.out_filter_on > 0.5:
      pid_log.plantState = int(plant_state) + OUT_FILTER_FLAG   # so a drive can be split on it
    if abs(fric_comp) > 1.0:
      pid_log.plantState = int(pid_log.plantState) + FRIC_COMP_FLAG
    if self.commit_blend > 0.5:
      pid_log.plantState = int(pid_log.plantState) + COMMIT_FLAG
    if damp_on:
      pid_log.plantState = int(pid_log.plantState) + DAMP_FLAG
    if max(self.lane_release.removed) > 1e-9:
      pid_log.plantState = int(pid_log.plantState) + LANE_RELEASE_FLAG
    pid_log.active = True
    pid_log.error = float(error_lsf)
    pid_log.p = float(self.pid.p)
    pid_log.i = float(self.pid.i)
    pid_log.d = float(self.pid.d)
    pid_log.f = float(self.pid.f)
    pid_log.output = float(-output_torque)
    pid_log.actualLateralAccel = float(measurement)
    pid_log.desiredLateralAccel = float(setpoint)
    pid_log.frictionTorque = float((friction_torque + self.break_boost) / u_max)
    diag.effectiveFeedforward = float(ff_lat_accel)
    diag.effectiveSetpoint = float(tracked_setpoint)
    diag.removedFeedforward = self.lane_release.removed[0]
    diag.removedSetpoint = self.lane_release.removed[1]
    diag.dwellFeedforward = self.lane_release.elapsed[0]
    diag.dwellSetpoint = self.lane_release.elapsed[1]
    diag.motionPermitted = bool(self.lane_release.motion_permitted)
    diag.positionPermitted = bool(self.lane_release.position_permitted)
    diag.measurement = float(measurement)
    diag.measurementRate = float(measurement_rate)
    diag.integralBefore = float(integral_before)
    diag.integralAfter = float(self.pid.i)
    diag.freezeReasons = int(bool(steer_limited_by_safety)) | (int(steering_pressed) << 1) | (int(v_ego < 5) << 2)
    diag.pidOutput = float(output_lataccel)
    diag.plantLimit = float(la_max)
    diag.inverseCommand = float(inverse_command)
    diag.frictionGate = float(gate_la)
    diag.frictionCompensation = float(fric_comp)
    diag.frictionWithdrawal = float(self.friction_release.removed)
    diag.frictionReleaseCompleted = bool(self.friction_release.completed)
    diag.frictionReleaseDirection = int(self.friction_release.direction)
    diag.frictionRelay = float(friction_torque)
    diag.breakerBoost = float(self.break_boost)
    diag.breakerTarget = float(target)
    diag.breakerFrames = self.break_frames
    diag.breakerEligible = bool(stuck)
    diag.columnLatch = bool(at_authority_latch)
    diag.commandBeforeSmoothing = float(command_before_smoothing)
    diag.outputFilter = float(filtered)
    diag.outputFilterBlend = float(self.out_filter_on)
    diag.command = float(command)
    diag.tiMax = float(u_max)
    diag.kp = float(eff_kp)
    diag.ki = float(self.pid.k_i)
    diag.kd = float(self.pid.k_d)
    diag.accelOffset = float(lat_accel_offset)
    diag.stockTorqueModel = float(self.plant.e_used)
    diag.error = float(error_lsf)
    diag.feedforward = float(ff)
    # The rack is loaded well below where it stops answering, so it is going to move: sitting at the
    # clip here is not a loss of control and does not deserve a warning. 0 means the car did not
    # publish a reading, which falls through to the old behaviour.
    pid_log.saturated = bool(self._check_saturation(abs(command) >= u_max - 1.0, CS, steer_limited_by_safety,
                                                    curvature_limited, expected_to_recover=False))
    # PROPOSAL (for the owner's decision, 2026-11-23 drive): the "will recover" mute is no longer applied to the Take Control
    # warning. `will_recover` reads the 0x075 field the port calls column torque, which is the car's LATERAL ACCELERATION (~100 counts
    # per m/s^2), so the warning was muted below about 1.77 m/s^2, exactly where this car runs wide. (will_recover is no longer used for the warning.)

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log

  def update(self, active, CS, VM, params, steer_limited_by_safety, desired_curvature, curvature_limited, lat_delay, llk, model_data, frogpilot_toggles, fp_car_state=None):
    if self.plant is not None:
      return self._update_with_plant(active, CS, VM, params, steer_limited_by_safety, desired_curvature,
                                     curvature_limited, lat_delay, frogpilot_toggles, fp_car_state)

    pid_log = log.ControlsState.LateralTorqueState.new_message()
    if not active:
      output_torque = 0.0
      pid_log.active = False
    else:
      measured_curvature = -VM.calc_curvature(math.radians(CS.steeringAngleDeg - params.angleOffsetDeg), CS.vEgo, params.roll)
      roll_compensation = params.roll * ACCELERATION_DUE_TO_GRAVITY
      curvature_deadzone = abs(VM.calc_curvature(math.radians(self.steering_angle_deadzone_deg), CS.vEgo, 0.0))
      lateral_accel_deadzone = curvature_deadzone * CS.vEgo ** 2

      delay_frames = int(_clip(lat_delay / self.dt, 1, self.LATACCEL_REQUEST_BUFFER_NUM_FRAMES))
      expected_lateral_accel = self.requested_lateral_accel_buffer[-delay_frames]
      # TODO factor out lateral jerk from error to later replace it with delay independent alternative
      future_desired_lateral_accel = desired_curvature * CS.vEgo ** 2
      self.requested_lateral_accel_buffer.append(future_desired_lateral_accel)
      gravity_adjusted_future_lateral_accel = future_desired_lateral_accel - roll_compensation
      desired_lateral_jerk = (future_desired_lateral_accel - expected_lateral_accel) / lat_delay

      measurement = measured_curvature * CS.vEgo ** 2
      measurement_rate = self.measurement_rate_filter.update((measurement - self.previous_measurement) / self.dt)
      self.previous_measurement = measurement

      low_speed_factor = (np.float64(_LOW_SPEED(CS.vEgo)) / max(CS.vEgo, MIN_SPEED)) ** 2
      setpoint = lat_delay * desired_lateral_jerk + expected_lateral_accel
      error = setpoint - measurement
      error_lsf = error + low_speed_factor / self.torque_params.kp * error

      # do error correction in lateral acceleration space, convert at end to handle non-linear torque responses correctly
      pid_log.error = float(error_lsf)
      ff = gravity_adjusted_future_lateral_accel
      # latAccelOffset corrects roll compensation bias from device roll misalignment relative to car roll
      ff -= self.torque_params.latAccelOffset
      # TODO jerk is weighted by lat_delay for legacy reasons, but should be made independent of it
      ff += get_friction(error, lateral_accel_deadzone, FRICTION_THRESHOLD, self.torque_params)

      freeze_integrator = steer_limited_by_safety or CS.steeringPressed or CS.vEgo < 5
      output_lataccel = self.pid.update(pid_log.error,
                                       -measurement_rate,
                                        feedforward=ff,
                                        speed=CS.vEgo,
                                        freeze_integrator=freeze_integrator)
      output_torque = self.torque_from_lateral_accel(output_lataccel, self.torque_params)

      pid_log.active = True
      pid_log.p = float(self.pid.p)
      pid_log.i = float(self.pid.i)
      pid_log.d = float(self.pid.d)
      pid_log.f = float(self.pid.f)
      pid_log.output = float(-output_torque)  # TODO: log lat accel?
      pid_log.actualLateralAccel = float(measurement)
      pid_log.desiredLateralAccel = float(setpoint)
      pid_log.saturated = bool(self._check_saturation(self.steer_max - abs(output_torque) < 1e-3, CS, steer_limited_by_safety, curvature_limited))

    # TODO left is positive in this convention
    return -output_torque, 0.0, pid_log
