#!/usr/bin/env python3
"""SHC09 hover + torque disturbance + two body-Y force pulses.

The script holds a fixed NED position reference and heading, starts the Gazebo
time-window torque disturbance, and switches SIM_GZ_DIST_FBY on/off at fixed
simulation-time offsets.  It subscribes to the Gazebo clock and to the
disturbance wrench topic published by TorqueDisturbancePlugin so the pulse
schedule and the actually applied force/torque are recorded against simulation
time.

Pulse timetable, relative to the first applied torque sample:
    t = 10.0 .. 12.5 s   FBY = +amplitude
    t = 20.0 .. 22.5 s   FBY = +amplitude

The force frame is selected independently from the torque frame.  The torque is
always applied in the PX4 body FRD frame; ``--force-frame`` selects the runtime
frame for the constant force.  Experiment 1 uses ``world_enu`` so the force is a
fixed Gazebo world +Y push (PX4 NED +X), while roll/pitch torque stays body FRD.
"""

import argparse
import glob
import json
import math
import os
import re
import time

from pymavlink import mavutil

import gz.transport13 as gz_transport
from gz.msgs10.clock_pb2 import Clock
from gz.msgs10.float_v_pb2 import Float_V
from gz.msgs10.wrench_pb2 import Wrench

PULSE_START_1 = 10.0
PULSE_START_2 = 20.0
PULSE_LEN = 2.5
OBSERVE_END = 30.0

# PX4 parameter types (MAV_PARAM_TYPE_INT32 / REAL32).
PARAM_TYPES = {
    'CA_AIRFRAME': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
    'CA_SV_CS_COUNT': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
    'CA_METHOD': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
    'MC_INDI_RATE_EN': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
    'MPC_INDI_ACC_EN': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
    'SIM_GZ_DIST_EN': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
    'SIM_GZ_DIST_MODE': mavutil.mavlink.MAV_PARAM_TYPE_INT32,
}


def param_type(name):
    return PARAM_TYPES.get(name, mavutil.mavlink.MAV_PARAM_TYPE_REAL32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--group', choices=['A', 'B', 'C', 'D'], required=True)
    p.add_argument('--force', type=float, required=True, help='force pulse amplitude [N]')
    p.add_argument('--force-frame', choices=['body_frd', 'world_enu', 'world_ned'],
                   default='world_enu',
                   help='runtime frame for the constant force (torque stays body FRD)')
    p.add_argument('--torque', type=float, default=None,
                   help='roll and pitch torque sine amplitude [Nm] (same on both axes)')
    p.add_argument('--rate-indi-p', type=float, nargs=3, metavar=('ROLL', 'PITCH', 'YAW'),
                   help='override the three rate INDI proportional gains [1/s]')
    p.add_argument('--step-xy', type=float, nargs=3, metavar=('X', 'Y', 'DURATION'),
                   default=None,
                   help='optional small position step before the disturbance window')
    p.add_argument('--step-yaw', type=float, nargs=2, metavar=('DEG', 'DURATION'),
                   default=None,
                   help='optional small heading step before the disturbance window')
    p.add_argument('--pid-gains', type=float, nargs=9,
                   metavar=('R_P', 'R_I', 'R_D', 'P_P', 'P_I', 'P_D', 'Y_P', 'Y_I', 'Y_D'),
                   default=None,
                   help='override the PX4 rate PID gains (roll/pitch/yaw P,I,D)')
    p.add_argument('--candidate-a', action='store_true',
                   help='write the DF4 A-candidate attitude/position/velocity gains explicitly')
    p.add_argument('--feedback-profile', choices=['none', 'df4'], default='none',
                   help='optional DF4 feedback filter/delay profile (SHC09 batch override)')
    p.add_argument('--out', required=True)
    p.add_argument('--px4-fifo', required=True,
                   help='PX4 shell FIFO used for parameter changes')
    p.add_argument('--model', default='SHC09_0')
    p.add_argument('--world', default='default')
    p.add_argument('--hover-z', type=float, default=-10.0)
    p.add_argument('--lead', type=float, default=5.0,
                   help='seconds between enabling the window and torque start')
    p.add_argument('--window', type=float, default=30.0,
                   help='torque disturbance window length [s]')
    p.add_argument('--torque-roll', type=float, default=0.1)
    p.add_argument('--torque-pitch', type=float, default=0.1)
    p.add_argument('--torque-freq-roll', type=float, default=0.2)
    p.add_argument('--torque-freq-pitch', type=float, default=0.4)
    p.add_argument('--torque-bias-roll', type=float, default=0.0)
    p.add_argument('--torque-bias-pitch', type=float, default=0.0)
    p.add_argument('--settle', type=float, default=5.0,
                   help='extra hover time before the disturbance window [s]')
    args = p.parse_args()
    if args.rate_indi_p is not None and any(
            not math.isfinite(gain) or gain <= 0 for gain in args.rate_indi_p):
        p.error('--rate-indi-p requires three positive finite gains')
    if args.pid_gains is not None and any(
            not math.isfinite(gain) or gain < 0 for gain in args.pid_gains):
        p.error('--pid-gains requires nine non-negative finite gains')
    return args


class GzRecorder:
    def __init__(self, world, model):
        self.node = gz_transport.Node()
        self.latest_clock = None
        self.wrench = []
        self.wrench_started = None
        self.node.subscribe(Clock, f'/world/{world}/clock', self._clock_cb)
        self.node.subscribe(Wrench, f'/model/{model}/disturbance_wrench', self._wrench_cb)
        self.bias_pub = self.node.advertise(f'/model/{model}/servo_bias', Float_V)

    def _clock_cb(self, msg):
        self.latest_clock = msg.sim.sec + msg.sim.nsec * 1e-9

    def _wrench_cb(self, msg):
        now = self.latest_clock
        rec = {
            'sim_time_s': now,
            'force_x_enu': msg.force.x,
            'force_y_enu': msg.force.y,
            'force_z_enu': msg.force.z,
            'torque_x_enu': msg.torque.x,
            'torque_y_enu': msg.torque.y,
            'torque_z_enu': msg.torque.z,
            'header_sec': msg.header.stamp.sec,
            'header_nsec': msg.header.stamp.nsec,
        }
        if self.wrench_started is None:
            self.wrench_started = now
        self.wrench.append(rec)

    def publish_zero_bias(self):
        msg = Float_V()
        msg.data.extend([0.0] * 6)
        for _ in range(3):
            self.bias_pub.publish(msg)
            time.sleep(0.05)

    def write_wrench(self, path):
        keys = ['sim_time_s', 'force_x_enu', 'force_y_enu', 'force_z_enu',
                'torque_x_enu', 'torque_y_enu', 'torque_z_enu',
                'header_sec', 'header_nsec']
        with open(path, 'w') as f:
            f.write(','.join(keys) + '\n')
            for r in self.wrench:
                f.write(','.join(f'{r[k]:.9f}' if k != 'header_sec' and k != 'header_nsec'
                                 else str(r[k]) for k in keys) + '\n')


def find_gz_reference(launch_stamp, glob_pattern):
    """Read the plugin simulation time reference from the newest gz console log."""
    candidates = []
    for path in glob.glob(os.path.expanduser(glob_pattern)):
        try:
            if os.path.getmtime(path) < launch_stamp - 2.0:
                continue
            with open(path, 'r', errors='replace') as f:
                text = f.read()
        except OSError:
            continue
        matches = re.findall(r'Simulation time reference:\s*([0-9.]+)\s*s', text)
        if matches:
            candidates.append((os.path.getmtime(path), path, float(matches[-1]), text))
    if not candidates:
        return None, None
    candidates.sort()
    _, path, ref, _ = candidates[-1]
    return ref, path


def main():
    args = parse_args()
    # Formal sweep uses one amplitude for both roll and pitch.
    if args.torque is not None:
        args.torque_roll = args.torque
        args.torque_pitch = args.torque
    group_config = {
        'A': {'MC_INDI_RATE_EN': 0, 'MPC_INDI_ACC_EN': 0, 'CA_METHOD': 3},
        'B': {'MC_INDI_RATE_EN': 1, 'MPC_INDI_ACC_EN': 0, 'CA_METHOD': 3},
        'C': {'MC_INDI_RATE_EN': 1, 'MPC_INDI_ACC_EN': 1, 'CA_METHOD': 3},
        'D': {'MC_INDI_RATE_EN': 1, 'MPC_INDI_ACC_EN': 1, 'CA_METHOD': 6},
    }[args.group]
    os.makedirs(args.out, exist_ok=True)
    launch_stamp = float(os.environ.get('PX4_HOVER_LAUNCH_STAMP', time.time() - 120.0))

    events = {
        'group': args.group,
        'group_config': group_config,
        'force_amplitude_N': args.force,
        'force_frame': args.force_frame,
        'pulse_start_1_s': PULSE_START_1,
        'pulse_start_2_s': PULSE_START_2,
        'pulse_length_s': PULSE_LEN,
        'observe_end_s': OBSERVE_END,
        'hover_z_m': args.hover_z,
        'torque': {
            'roll_amplitude_Nm': args.torque_roll,
            'pitch_amplitude_Nm': args.torque_pitch,
            'roll_frequency_Hz': args.torque_freq_roll,
            'pitch_frequency_Hz': args.torque_freq_pitch,
            'roll_bias_Nm': args.torque_bias_roll,
            'pitch_bias_Nm': args.torque_bias_pitch,
        },
    }

    recorder = GzRecorder(args.world, args.model)
    recorder.publish_zero_bias()

    conn = mavutil.mavlink_connection('udpin:0.0.0.0:14540')
    conn.wait_heartbeat(timeout=90)
    print('heartbeat', conn.target_system, conn.target_component, flush=True)
    # PX4 SITL heartbeats may report component 0; commands and offboard mode
    # must be addressed to the autopilot component 1.
    conn.target_system = 1
    conn.target_component = 1
    time.sleep(2.0)

    # Fresh attitude stream for the heading reference.
    conn.mav.command_long_send(conn.target_system, conn.target_component,
                               mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                               mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 50000,
                               0, 0, 0, 0, 0, 0)
    att = None
    t0 = time.time()
    while time.time() - t0 < 5.0:
        m = conn.recv_match(type='ATTITUDE', blocking=True, timeout=0.5)
        if m is not None:
            att = m
            break
    yaw_ref = att.yaw if att is not None else 0.0
    print('initial yaw ref deg', math.degrees(yaw_ref), flush=True)
    events['yaw0_deg'] = math.degrees(yaw_ref)

    last_boot_ms = [0]
    start_wall = time.time()
    ref_xy = [0.0, 0.0]
    ref_yaw = [yaw_ref]

    def send_sp(yaw=None):
        if yaw is None:
            yaw = ref_yaw[0]
        boot_ms = last_boot_ms[0] if last_boot_ms[0] else int((time.time() - start_wall) * 1000)
        conn.mav.set_position_target_local_ned_send(
            boot_ms, conn.target_system, conn.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            8 | 16 | 32 | 64 | 128 | 256 | 2048,
            ref_xy[0], ref_xy[1], args.hover_z, 0, 0, 0, 0, 0, 0, yaw, 0)

    def pump(seconds, yaw=None):
        t_end = time.time() + seconds
        while time.time() < t_end:
            send_sp(yaw)
            m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
            if m is not None:
                last_boot_ms[0] = m.time_boot_ms
            conn.recv_match(blocking=False)
            time.sleep(1.0 / 30.0)

    # Parameters are changed through the PX4 shell FIFO. This is the same path
    # the previous SHC09 experiments used and avoids the SITL onboard MAVLink
    # link's parameter-protocol quirks. The FIFO is opened non-blocking so a
    # dead PX4 process can never hang the flight script.
    def px4_cmd(command, delay=0.05):
        data = (command + '\n').encode()
        try:
            fd = os.open(args.px4_fifo, os.O_WRONLY | os.O_NONBLOCK)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
        except OSError as exc:
            print('WARN: px4 fifo write failed:', exc, flush=True)
        time.sleep(delay)
        return {'command': command, 'wall_s': time.time() - start_wall}

    def set_param(name, value, value_is_int=False, delay=0.05):
        if value_is_int:
            text = str(int(value))
        else:
            text = f'{float(value):.9g}'
        return px4_cmd(f'param set {name} {text}', delay)

    def set_param_fast(name, value, value_is_int=False):
        return set_param(name, value, value_is_int, delay=0.0)

    # Fixed group / airframe parameters.
    common = [
        ('CA_AIRFRAME', 16, True),
        ('CA_SV_CS_COUNT', 6, True),
        ('CA_METHOD', group_config['CA_METHOD'], True),
        ('CA_SV_CS_LIM', 1.0, False),
        ('MC_INDI_RATE_EN', group_config['MC_INDI_RATE_EN'], True),
        ('MPC_INDI_ACC_EN', group_config['MPC_INDI_ACC_EN'], True),
        # Frozen baseline rate PID (repo SHC09 airframe defaults).
        ('MC_ROLLRATE_P', 0.4, False), ('MC_ROLLRATE_I', 0.2, False), ('MC_ROLLRATE_D', 0.003, False),
        ('MC_PITCHRATE_P', 0.4, False), ('MC_PITCHRATE_I', 0.2, False), ('MC_PITCHRATE_D', 0.003, False),
        ('MC_YAWRATE_P', 0.2, False), ('MC_YAWRATE_I', 0.1, False), ('MC_YAWRATE_D', 0.0, False),
        ('MC_ROLLRATE_K', 1.0, False), ('MC_PITCHRATE_K', 1.0, False), ('MC_YAWRATE_K', 1.0, False),
        # Rate-INDI P matched to the frozen PID, current J and torque scale.
        ('MC_INDI_R_P', 7.686, False), ('MC_INDI_P_P', 7.721, False), ('MC_INDI_Y_P', 20.358, False),
        ('MC_J_X', 0.0438, False),
        ('MC_J_Y', 0.0436, False),
        ('MC_J_Z', 0.005006, False),
        ('SIM_GZ_DIST_EN', 0, True),
        ('SIM_GZ_DIST_MODE', 0, True),
        ('SIM_GZ_DIST_FFRM', {'body_frd': 0, 'world_enu': 1, 'world_ned': 2}[args.force_frame], True),
        ('SIM_GZ_DIST_AX', args.torque_roll, False),
        ('SIM_GZ_DIST_AY', args.torque_pitch, False),
        ('SIM_GZ_DIST_FX', args.torque_freq_roll, False),
        ('SIM_GZ_DIST_FY', args.torque_freq_pitch, False),
        ('SIM_GZ_DIST_BX', args.torque_bias_roll, False),
        ('SIM_GZ_DIST_BY', args.torque_bias_pitch, False),
        ('SIM_GZ_DIST_FAX', 0.0, False),
        ('SIM_GZ_DIST_FAY', 0.0, False),
        ('SIM_GZ_DIST_FAZ', 0.0, False),
        ('SIM_GZ_DIST_FFX', 0.0, False),
        ('SIM_GZ_DIST_FFY', 0.0, False),
        ('SIM_GZ_DIST_FFZ', 0.0, False),
        ('SIM_GZ_DIST_FBX', 0.0, False),
        ('SIM_GZ_DIST_FBY', 0.0, False),
        ('SIM_GZ_DIST_FBZ', 0.0, False),
    ]
    if args.rate_indi_p is not None:
        common.extend((name, value, False) for name, value in zip(
            ('MC_INDI_R_P', 'MC_INDI_P_P', 'MC_INDI_Y_P'), args.rate_indi_p))
    if args.pid_gains is not None:
        pid_names = ('MC_ROLLRATE_P', 'MC_ROLLRATE_I', 'MC_ROLLRATE_D',
                     'MC_PITCHRATE_P', 'MC_PITCHRATE_I', 'MC_PITCHRATE_D',
                     'MC_YAWRATE_P', 'MC_YAWRATE_I', 'MC_YAWRATE_D')
        common.extend((name, value, False) for name, value in zip(pid_names, args.pid_gains))
        events['pid_gains'] = dict(zip(pid_names, args.pid_gains))
    if args.candidate_a:
        candidate = [
            # DF4 A candidate: rate PID
            ('MC_ROLLRATE_P', 0.42, False), ('MC_ROLLRATE_I', 0.32, False),
            ('MC_ROLLRATE_D', 0.0, False),
            ('MC_PITCHRATE_P', 0.42, False), ('MC_PITCHRATE_I', 0.32, False),
            ('MC_PITCHRATE_D', 0.0, False),
            ('MC_YAWRATE_P', 0.17, False), ('MC_YAWRATE_I', 0.11, False),
            ('MC_YAWRATE_D', 0.0, False),
            ('MC_ROLLRATE_K', 1.0, False), ('MC_PITCHRATE_K', 1.0, False),
            ('MC_YAWRATE_K', 1.0, False),
            # attitude
            ('MC_ROLL_P', 3.0, False), ('MC_PITCH_P', 3.0, False),
            ('MC_YAW_P', 2.5, False),
            ('MC_ATT_ERR_MODE', 0, True), ('MC_YAW_WEIGHT', 0.4, False),
            # position / velocity
            ('MPC_XY_P', 0.95, False), ('MPC_Z_P', 1.0, False),
            ('MPC_XY_VEL_P_ACC', 1.8, False), ('MPC_XY_VEL_I_ACC', 0.4, False),
            ('MPC_XY_VEL_D_ACC', 0.2, False),
            ('MPC_Z_VEL_P_ACC', 4.0, False), ('MPC_Z_VEL_I_ACC', 2.0, False),
            ('MPC_Z_VEL_D_ACC', 0.0, False),
            ('MPC_VEL_LP', 0.0, False), ('MPC_VELD_LP', 8.0, False),
            # airframe constants
            ('MPC_MASS', 2.1, False), ('MPC_THR_HOVER', 0.4865, False),
            ('MC_J_X', 0.0438, False), ('MC_J_Y', 0.0436, False),
            ('MC_J_Z', 0.005006, False),
        ]
        common.extend(candidate)
        events['candidate_a'] = True
        events['candidate_params'] = {name: value for name, value, _ in candidate}
    if args.feedback_profile == 'df4':
        feedback = [
            # DF4 Gazebo feedback chain: filters and feedback delays.
            ('CA_FORCE_CUTOFF', 8.0, False),
            ('MPC_INDI_A_LP', 8.0, False),
            ('CA_TORQ_CUTOFF', 16.0, False),
            ('IMU_GYRO_CUTOFF', 100.0, False),
            ('IMU_DGYRO_CUTOFF', 16.0, False),
            ('MC_INDI_T_DLY', 0.006, False),
            ('MPC_INDI_F_DLY', 0.035, False),
            ('MPC_INDI_A_SRC', 1, True),
            ('MPC_INDI_F_SRC', 1, True),
        ]
        common.extend(feedback)
        events['feedback_profile'] = 'df4'
        events['feedback_params'] = {name: value for name, value, _ in feedback}
    for name, value, is_int in common:
        set_param(name, value, is_int)
    events['params'] = {name: value for name, value, _ in common}
    print('parameters set', flush=True)

    # Pre-stream setpoints, then arm and switch to Offboard.
    pump(2.0)
    for _ in range(10):
        conn.mav.command_long_send(conn.target_system, conn.target_component,
                                   mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                                   1, 0, 0, 0, 0, 0, 0)
        pump(0.5)
        if conn.motors_armed():
            break
    print('armed', conn.motors_armed(), flush=True)
    if not conn.motors_armed():
        print('ERROR: vehicle did not arm', flush=True)
        events['error'] = 'arm failed'
        recorder.write_wrench(os.path.join(args.out, 'wrench.csv'))
        json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
        return 1
    conn.set_mode('OFFBOARD')

    t_end = time.time() + 25
    while time.time() < t_end and conn.flightmode != 'OFFBOARD':
        send_sp()
        conn.recv_match(blocking=False)
        time.sleep(1.0 / 30.0)
    print('offboard', conn.flightmode, flush=True)
    events['offboard_time_wall'] = time.time() - start_wall
    if conn.flightmode != 'OFFBOARD':
        print('ERROR: could not enter Offboard', flush=True)
        events['error'] = 'offboard failed'
        recorder.write_wrench(os.path.join(args.out, 'wrench.csv'))
        json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
        return 1

    # Climb and wait for a stable hover.
    stable_since = None
    deadline = time.time() + 60
    z_last = None
    while time.time() < deadline:
        send_sp()
        m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
        if m is not None:
            last_boot_ms[0] = m.time_boot_ms
            z_last = m.z
            if abs(m.z - args.hover_z) < 0.4 and abs(m.vz) < 0.2:
                if stable_since is None:
                    stable_since = time.time()
                elif time.time() - stable_since > 4.0:
                    break
            else:
                stable_since = None
        time.sleep(1.0 / 30.0)
    print('hover z', z_last, 'stable', stable_since is not None, flush=True)
    events['hover_z_actual_m'] = z_last
    events['hover_boot_ms'] = last_boot_ms[0]
    events['hover_time_wall'] = time.time() - start_wall
    if stable_since is None:
        print('ERROR: hover did not stabilise', flush=True)
        events['error'] = 'hover failed'
        recorder.write_wrench(os.path.join(args.out, 'wrench.csv'))
        json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
        return 1

    # Optional small position-step response before the disturbance window.
    if args.step_xy is not None:
        step_x, step_y, step_dur = args.step_xy
        events['step_xy'] = {
            'x_m': step_x, 'y_m': step_y, 'duration_s': step_dur,
            'start_boot_ms': last_boot_ms[0],
            'start_wall_s': time.time() - start_wall,
        }
        ref_xy[0], ref_xy[1] = step_x, step_y
        pump(step_dur)
        events['step_xy']['return_boot_ms'] = last_boot_ms[0]
        events['step_xy']['return_wall_s'] = time.time() - start_wall
        ref_xy[0], ref_xy[1] = 0.0, 0.0
        pump(step_dur)
        events['step_xy']['end_boot_ms'] = last_boot_ms[0]
        events['step_xy']['end_wall_s'] = time.time() - start_wall
        print('position step done', events['step_xy'], flush=True)

    # Optional small heading-step response before the disturbance window.
    if args.step_yaw is not None:
        step_deg, step_dur = args.step_yaw
        events['step_yaw'] = {
            'deg': step_deg, 'duration_s': step_dur,
            'start_boot_ms': last_boot_ms[0],
            'start_wall_s': time.time() - start_wall,
        }
        ref_yaw[0] = yaw_ref + math.radians(step_deg)
        pump(step_dur)
        events['step_yaw']['return_boot_ms'] = last_boot_ms[0]
        events['step_yaw']['return_wall_s'] = time.time() - start_wall
        ref_yaw[0] = yaw_ref
        pump(step_dur)
        events['step_yaw']['end_boot_ms'] = last_boot_ms[0]
        events['step_yaw']['end_wall_s'] = time.time() - start_wall
        print('heading step done', events['step_yaw'], flush=True)

    # Extra settle before starting the torque.
    pump(args.settle)
    print('settled; gz clock =', recorder.latest_clock, flush=True)

    gz_ref, gz_log = find_gz_reference(launch_stamp, '~/.gz/sim/log/*/server_console.log')
    events['gz_simulation_reference_s'] = gz_ref
    events['gz_console_log'] = gz_log
    if gz_ref is None:
        print('ERROR: could not find gz simulation time reference', flush=True)
        events['error'] = 'missing gz reference'
        json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
        return 1
    if recorder.latest_clock is None:
        print('ERROR: no gz clock received', flush=True)
        events['error'] = 'missing gz clock'
        json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
        return 1

    now_gz = recorder.latest_clock
    plugin_now = now_gz - gz_ref
    t0_plugin = plugin_now + args.lead
    t1_plugin = t0_plugin + args.window
    events['window_start_plugin_s'] = t0_plugin
    events['window_end_plugin_s'] = t1_plugin
    events['window_start_expected_gz_s'] = gz_ref + t0_plugin

    set_param('SIM_GZ_DIST_T0', t0_plugin)
    set_param('SIM_GZ_DIST_T1', t1_plugin)
    set_param('SIM_GZ_DIST_FBY', 0.0)
    set_param('SIM_GZ_DIST_EN', 1, True)
    events['disturbance_enable_gz_s'] = recorder.latest_clock
    print(f'disturbance armed: plugin window [{t0_plugin:.3f}, {t1_plugin:.3f}] s, '
          f'expected torque start gz {gz_ref + t0_plugin:.3f} s', flush=True)

    # Wait for the first wrench sample; that sample marks the torque start.
    # Refresh the PX4 boot timestamp while waiting: the old code reused a value
    # from before the lead/settle period, which made torque_start_boot_ms lag
    # the actual disturbance start by ~5.5 s.
    t_end = time.time() + args.lead + 10.0
    while recorder.wrench_started is None and time.time() < t_end:
        send_sp()
        m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
        if m is not None:
            last_boot_ms[0] = m.time_boot_ms
        conn.recv_match(blocking=False)
        time.sleep(1.0 / 100.0)
    if recorder.wrench_started is None:
        print('ERROR: disturbance did not start', flush=True)
        events['error'] = 'disturbance did not start'
        set_param('SIM_GZ_DIST_EN', 0, True)
        json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
        recorder.write_wrench(os.path.join(args.out, 'wrench.csv'))
        return 1

    # Take one more fresh position sample so the recorded boot timestamp is at
    # the disturbance start, not one settle period earlier.
    m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=True, timeout=0.2)
    if m is not None:
        last_boot_ms[0] = m.time_boot_ms
    t_start = recorder.wrench_started
    first_wrench = recorder.wrench[0]
    header_s = first_wrench['header_sec'] + first_wrench['header_nsec'] * 1e-9
    events['torque_start_gz_s'] = t_start
    events['torque_start_header_s'] = header_s
    events['torque_start_boot_ms'] = last_boot_ms[0]
    events['torque_start_boot_offset_s'] = last_boot_ms[0] / 1000.0 - header_s
    print(f'torque start gz {t_start:.3f} s, header {header_s:.3f} s, '
          f'boot {last_boot_ms[0] / 1000.0:.3f} s', flush=True)

    schedule = [
        (PULSE_START_1, args.force, 'pulse1_on'),
        (PULSE_START_1 + PULSE_LEN, 0.0, 'pulse1_off'),
        (PULSE_START_2, args.force, 'pulse2_on'),
        (PULSE_START_2 + PULSE_LEN, 0.0, 'pulse2_off'),
    ]
    events['schedule'] = [{'t_rel_s': t, 'fby_N': v, 'label': label}
                          for t, v, label in schedule]
    events['commands'] = []
    next_idx = 0

    while True:
        now_gz = recorder.latest_clock
        if now_gz is None:
            now_gz = t_start
        t_rel = now_gz - t_start
        send_sp()
        m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
        if m is not None:
            last_boot_ms[0] = m.time_boot_ms
        conn.recv_match(blocking=False)

        while next_idx < len(schedule) and t_rel >= schedule[next_idx][0]:
            t_cmd, value, label = schedule[next_idx]
            set_param_fast('SIM_GZ_DIST_FBY', value)
            events['commands'].append({
                'label': label,
                't_rel_s': t_cmd,
                'command_gz_s': now_gz,
                'command_boot_ms': last_boot_ms[0],
                'fby_N': value,
            })
            print(f'{label}: FBY={value:g} N at gz {now_gz:.3f} s (t_rel {t_rel:.3f} s)',
                  flush=True)
            next_idx += 1

        if t_rel >= OBSERVE_END:
            break
        time.sleep(0.005)

    set_param('SIM_GZ_DIST_FBY', 0.0)
    set_param('SIM_GZ_DIST_EN', 0, True)
    events['disturbance_disable_gz_s'] = recorder.latest_clock
    print('disturbance disabled', flush=True)

    # Land.
    conn.mav.command_long_send(conn.target_system, conn.target_component,
                               mavutil.mavlink.MAV_CMD_NAV_LAND, 0,
                               0, 0, 0, 0, 0, 0, 0)
    t_end = time.time() + 40
    last_z = None
    while time.time() < t_end:
        m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
        if m is not None:
            last_z = m.z
            if m.z > -0.45:
                break
        time.sleep(0.1)
    # Process any pending heartbeat so done_mode reflects the post-landing
    # nav state instead of the stale Offboard string.
    conn.recv_match(type='HEARTBEAT', blocking=False)
    landed = last_z is not None and last_z > -0.45
    print(f'done mode {conn.flightmode}, final z {last_z}, landed {landed}', flush=True)
    events['done_mode'] = conn.flightmode
    events['landed'] = bool(landed)
    events['final_z_m'] = float(last_z) if last_z is not None else None

    recorder.write_wrench(os.path.join(args.out, 'wrench.csv'))
    json.dump(events, open(os.path.join(args.out, 'events.json'), 'w'), indent=2)
    print('wrench samples', len(recorder.wrench), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
