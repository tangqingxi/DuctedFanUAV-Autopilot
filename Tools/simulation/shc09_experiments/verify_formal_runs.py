#!/usr/bin/env python3
"""Verify the archived formal SHC09 experiment-1 runs.

Checks, for every run:
  * the group configuration and the actual gyro/acceleration INDI switches,
  * the unified DF4 common parameters,
  * the effective inner-loop proportional gain on both sides
        PID  : MC_*RATE_K * MC_*RATE_P
        INDI : torque_setpoint_scale * MC_J_* * MC_INDI_*_P
  * the runtime force frame and the three ENU force components and pulse edges,
  * the roll/pitch torque amplitude and frequency,
  * the required ULog topics and log coverage around the actual 30 s window,
  * the SHC09 torque allocation instance (multi_id 1), PCA rho/fallback,
  * servo commands and actual angles.

Writes verification.csv/json under the data root, a per-run
``parameter_check.json`` next to each ULog, and a cross-group
``torque_scale_check.json`` comparing INV (C) and PCA (D) normalization.
"""

import argparse
import csv
import json
import math
import os

import numpy as np
from pyulog import ULog

import run_times

EXPECTED_GROUP = {
    'A': {'MC_INDI_RATE_EN': 0, 'MPC_INDI_ACC_EN': 0, 'CA_METHOD': 3},
    'B': {'MC_INDI_RATE_EN': 1, 'MPC_INDI_ACC_EN': 0, 'CA_METHOD': 3},
    'C': {'MC_INDI_RATE_EN': 1, 'MPC_INDI_ACC_EN': 1, 'CA_METHOD': 3},
    'D': {'MC_INDI_RATE_EN': 1, 'MPC_INDI_ACC_EN': 1, 'CA_METHOD': 6},
}
GROUP_KEYS = ['MC_INDI_RATE_EN', 'MPC_INDI_ACC_EN', 'CA_METHOD']

# Unified DF4 reference SHC09 configuration applied to all four groups.
COMMON_EXPECTED = {
    'CA_AIRFRAME': 16,
    'CA_SV_CS_COUNT': 6,
    'CA_SV_CS_LIM': 1.0,
    'MC_ROLL_P': 3.0,
    'MC_PITCH_P': 3.0,
    'MC_YAW_P': 2.5,
    'MC_ATT_ERR_MODE': 0,
    'MC_YAW_WEIGHT': 0.4,
    'MPC_XY_P': 0.95,
    'MPC_Z_P': 1.0,
    'MPC_XY_VEL_P_ACC': 1.8,
    'MPC_XY_VEL_I_ACC': 0.4,
    'MPC_XY_VEL_D_ACC': 0.2,
    'MPC_Z_VEL_P_ACC': 4.0,
    'MPC_Z_VEL_I_ACC': 2.0,
    'MPC_Z_VEL_D_ACC': 0.0,
    'MPC_VEL_LP': 0.0,
    'MPC_VELD_LP': 8.0,
    'MPC_MASS': 2.1,
    'MPC_THR_HOVER': 0.4865,
    'MC_J_X': 0.0438,
    'MC_J_Y': 0.0436,
    'MC_J_Z': 0.005006,
    'MC_ROLLRATE_K': 1.0,
    'MC_PITCHRATE_K': 1.0,
    'MC_YAWRATE_K': 1.0,
    'MC_ROLLRATE_P': 0.42,
    'MC_ROLLRATE_I': 0.32,
    'MC_ROLLRATE_D': 0.0,
    'MC_PITCHRATE_P': 0.42,
    'MC_PITCHRATE_I': 0.32,
    'MC_PITCHRATE_D': 0.0,
    'MC_YAWRATE_P': 0.17,
    'MC_YAWRATE_I': 0.11,
    'MC_YAWRATE_D': 0.0,
    'MC_INDI_R_P': 8.070,
    'MC_INDI_P_P': 8.107,
    'MC_INDI_Y_P': 17.305,
    'SIM_GZ_DIST_FFRM': 1,       # world ENU
    'SIM_GZ_DIST_BX': 0.0,
    'SIM_GZ_DIST_BY': 0.0,
    'SIM_GZ_DIST_FAX': 0.0,
    'SIM_GZ_DIST_FAY': 0.0,
    'SIM_GZ_DIST_FAZ': 0.0,
    'SIM_GZ_DIST_FFX': 0.0,
    'SIM_GZ_DIST_FFY': 0.0,
    'SIM_GZ_DIST_FFZ': 0.0,
    'SIM_GZ_DIST_FBX': 0.0,
    'SIM_GZ_DIST_FBZ': 0.0,
}

# (label, rate K, rate P, INDI P, inertia) per body axis.
GAIN_AXES = [
    ('roll', 'MC_ROLLRATE_K', 'MC_ROLLRATE_P', 'MC_INDI_R_P', 'MC_J_X', 'MC_ROLLRATE_I'),
    ('pitch', 'MC_PITCHRATE_K', 'MC_PITCHRATE_P', 'MC_INDI_P_P', 'MC_J_Y', 'MC_PITCHRATE_I'),
    ('yaw', 'MC_YAWRATE_K', 'MC_YAWRATE_P', 'MC_INDI_Y_P', 'MC_J_Z', 'MC_YAWRATE_I'),
]
PID_EFFECTIVE_TARGET = [0.42, 0.42, 0.17]

REQUIRED_TOPICS = [
    'trajectory_setpoint',
    'vehicle_local_position_setpoint',
    'vehicle_local_position',
    'vehicle_local_position_groundtruth',
    'vehicle_attitude',
    'vehicle_attitude_setpoint',
    'vehicle_attitude_groundtruth',
    'vehicle_angular_velocity',
    'vehicle_rates_setpoint',
    'vehicle_acceleration',
    'rate_ctrl_status',
    'acceleration_indi_status',
    'vehicle_thrust_setpoint',
    'allocation_value',
    'actuator_servos',
    'actuator_motors',
]
REQUIRED_MULTI_TOPICS = [
    ('vehicle_torque_setpoint', 1),
    ('control_allocator_status', 1),
    ('control_allocator_diagnostics', 1),
]


def final_param(ulog, key):
    value = ulog.initial_parameters.get(key)
    for _, k, v in ulog.changed_parameters:
        if k == key:
            value = v
    return value


def near(a, b, tol):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def dataset(ulog, name, multi_id=0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == multi_id:
            return d
    return None


def check_topics(ulog):
    topics = {}
    missing = []
    for name in REQUIRED_TOPICS:
        d = dataset(ulog, name)
        if d is None or len(d.data.get('timestamp', [])) == 0:
            missing.append(name)
            continue
        dt = np.diff(np.asarray(d.data['timestamp'], dtype=float)) / 1e6
        topics[name] = {
            'samples': int(len(d.data['timestamp'])),
            'rate_hz': float(1.0 / np.median(dt)) if len(dt) else None,
        }
    for name, mid in REQUIRED_MULTI_TOPICS:
        d = dataset(ulog, name, mid)
        if d is None or len(d.data.get('timestamp', [])) == 0:
            missing.append(f'{name}[{mid}]')
            continue
        dt = np.diff(np.asarray(d.data['timestamp'], dtype=float)) / 1e6
        topics[f'{name}[{mid}]'] = {
            'samples': int(len(d.data['timestamp'])),
            'rate_hz': float(1.0 / np.median(dt)) if len(dt) else None,
        }
    return topics, missing


def effective_gains(ulog, metrics):
    actual = {}
    for label, k_key, p_key, indi_key, j_key, i_key in GAIN_AXES:
        actual[label] = {
            'rate_k': final_param(ulog, k_key),
            'rate_p': final_param(ulog, p_key),
            'rate_i': final_param(ulog, i_key),
            'indi_p': final_param(ulog, indi_key),
            'inertia': final_param(ulog, j_key),
        }
    scale = (metrics.get('allocator', {})
             .get('torque_setpoint_scale', {})
             .get('mean'))
    out = {'axes': actual, 'pid_effective': [], 'indi_effective': [],
           'difference': [], 'relative_difference': [],
           'target_pid': PID_EFFECTIVE_TARGET, 'torque_scale_mean': scale}
    for idx, (label, k_key, p_key, indi_key, j_key, _) in enumerate(GAIN_AXES):
        a = actual[label]
        pid = None
        indi = None
        if a['rate_k'] is not None and a['rate_p'] is not None:
            pid = float(a['rate_k']) * float(a['rate_p'])
        if (scale is not None and a['indi_p'] is not None
                and a['inertia'] is not None):
            indi = float(scale[idx]) * float(a['inertia']) * float(a['indi_p'])
        out['pid_effective'].append(pid)
        out['indi_effective'].append(indi)
        if pid is not None and indi is not None:
            out['difference'].append(indi - pid)
            out['relative_difference'].append((indi - pid) / pid if pid else None)
        else:
            out['difference'].append(None)
            out['relative_difference'].append(None)
    out['pid_matches_target'] = all(
        near(v, t, 1e-4) for v, t in zip(out['pid_effective'], PID_EFFECTIVE_TARGET))
    out['indi_matches_pid'] = all(
        d is not None and abs(d) / max(abs(p), 1e-9) <= 0.01
        for d, p in zip(out['difference'], out['pid_effective']))
    return out


def check_wrench(metrics, expected_force, expected_torque, expected_freqs):
    aw = metrics.get('applied_wrench', {})
    pulses = aw.get('force_pulses', [])
    issues = []
    force = {
        'expected_amplitude_N': expected_force,
        'detected_pulses': len([p for p in pulses if p.get('detected')]),
        'pulses': [],
        'between_max_N': aw.get('force_between_pulses_max_N'),
        'after_max_N': aw.get('force_after_second_pulse_max_N'),
        'before_max_N': aw.get('force_before_first_pulse_max_N'),
        'off_pulse_max_N': aw.get('force_off_pulse_max_N'),
    }
    if force['detected_pulses'] != 2:
        issues.append('force: missing pulse')
    for i, p in enumerate(pulses):
        item = {
            'detected': bool(p.get('detected')),
            't_on_s': p.get('t_on_s'),
            't_off_s': p.get('t_off_s'),
            'duration_s': p.get('duration_s'),
            'edge_error_on_s': p.get('edge_error_on_s'),
            'edge_error_off_s': p.get('edge_error_off_s'),
            'mean_force_N': p.get('mean_force_N'),
            'enu_mean_N': p.get('force_enu_mean_N'),
            'enu_error_N': p.get('force_enu_error_N'),
        }
        force['pulses'].append(item)
        if not p.get('detected'):
            continue
        if expected_force is not None and not near(p.get('mean_force_N'), expected_force, 0.02):
            issues.append(f'force: pulse{i + 1} amplitude')
        if not near(p.get('duration_s'), run_times.PULSE_LEN, 0.12):
            issues.append(f'force: pulse{i + 1} duration')
        if abs(p.get('edge_error_on_s') or 0.0) > 0.12:
            issues.append(f'force: pulse{i + 1} on edge')
        if abs(p.get('edge_error_off_s') or 0.0) > 0.12:
            issues.append(f'force: pulse{i + 1} off edge')
        enu = p.get('force_enu_mean_N') or [None, None, None]
        if (expected_force is not None and
                (not near(enu[0], 0.0, 0.02) or
                 not near(enu[1], expected_force, 0.02) or
                 not near(enu[2], 0.0, 0.02))):
            issues.append(f'force: pulse{i + 1} ENU components')
    if force['between_max_N'] is not None and force['between_max_N'] > 0.02:
        issues.append('force: between pulses')
    if force['after_max_N'] is not None and force['after_max_N'] > 0.02:
        issues.append('force: after pulses')
    if force['before_max_N'] is not None and force['before_max_N'] > 0.02:
        issues.append('force: before first pulse')
    if force['off_pulse_max_N'] is not None and force['off_pulse_max_N'] > 0.02:
        issues.append('force: off-pulse interval')

    torque = {'expected_amplitude_Nm': expected_torque,
              'expected_frequency_Hz': expected_freqs,
              'fits': aw.get('torque_sine_fit', {}),
              'body_axes': aw.get('torque_body_frd_max_abs_Nm')}
    fits = torque['fits']
    roll_amp = (fits.get('roll') or {}).get('amplitude')
    pitch_amp = (fits.get('pitch') or {}).get('amplitude')
    yaw_amp = (fits.get('yaw') or {}).get('amplitude')
    if expected_torque is not None:
        if not near(roll_amp, expected_torque, 0.03):
            issues.append('torque: roll amplitude')
        if not near(pitch_amp, expected_torque, 0.03):
            issues.append('torque: pitch amplitude')
        if roll_amp is not None and pitch_amp is not None:
            if abs(roll_amp - pitch_amp) / expected_torque > 0.03:
                issues.append('torque: roll/pitch amplitude mismatch')
    if yaw_amp is not None and yaw_amp > 0.02:
        issues.append('torque: yaw nonzero')
    if (fits.get('roll') or {}).get('correlation') is None or \
            fits['roll']['correlation'] < 0.98:
        issues.append('torque: roll waveform')
    if (fits.get('pitch') or {}).get('correlation') is None or \
            fits['pitch']['correlation'] < 0.98:
        issues.append('torque: pitch waveform')
    for key, expected_freq in (('roll', expected_freqs[0] if expected_freqs else None),
                               ('pitch', expected_freqs[1] if expected_freqs else None)):
        est = (fits.get(f'{key}_frequency_estimate') or {}).get('frequency_Hz')
        torque[f'{key}_frequency_estimate_Hz'] = est
        if expected_freq is not None and (est is None or abs(est - expected_freq) > 0.01):
            issues.append(f'torque: {key} frequency')
    return {'force': force, 'torque': torque, 'issues': issues}


def analyse_run(run_dir):
    case = os.path.basename(run_dir)
    params_path = os.path.join(run_dir, 'params.json')
    metrics_path = os.path.join(run_dir, 'metrics.json')
    events_path = os.path.join(run_dir, 'events.json')
    if os.path.isfile(params_path):
        try:
            case = json.load(open(params_path)).get('case', case)
        except Exception:
            pass
    ulog_path = os.path.join(run_dir, case + '.ulg')
    if not os.path.isfile(ulog_path):
        ulogs = [f for f in os.listdir(run_dir) if f.endswith('.ulg')]
        if ulogs:
            ulog_path = os.path.join(run_dir, ulogs[0])
    row = {
        'case': case, 'level': None, 'group': None, 'run': None,
        'status': 'technical_failure', 'reason': '',
        'level_param_ok': False, 'group_param_ok': False, 'common_param_ok': False,
        'force_amp_ok': False, 'torque_ok': False, 'topics_ok': False,
        'coverage_ok': False, 'gain_ok': False, 'allocator_ok': False,
        'torque_scale': '', 'pid_effective': '', 'indi_effective': '',
        'gain_rel_diff': '', 'torque_max_Nm': None, 'torque_corr': None,
        'force1_N': None, 'force2_N': None, 'force_enu1': '', 'force_enu2': '',
        'force_edges_ok': None,
        'inner_indi_active': None, 'outer_indi_active': None, 'outer_indi_valid': None,
        'allocator_methods': '', 'torque_instance_method': None,
        'fallback_fraction': None, 'rho_min': None,
        'pca_scaled_fraction': None, 'pca_valid_samples': None,
        'servo_max_deg': None, 'servo_sat_fraction': None,
        'pos_rms_m': None, 'pos_peak_m': None, 'horizontal_rms_m': None,
        'horizontal_peak_m': None, 'alt_max_err_m': None,
        'yaw_max_dev_deg': None, 'att_peak_deg': None,
        'done_mode': None, 'landed_ulog': None, 'final_z_m': None,
        'data_span_s': None, 'pre_start_s': None,
        'torque_start_boot_s': None, 'boot_offset_s': None,
    }
    for path in (params_path, metrics_path, events_path, ulog_path):
        if not os.path.isfile(path):
            row['reason'] = 'missing ' + os.path.basename(path)
            return row
    try:
        params = json.load(open(params_path))
        metrics = json.load(open(metrics_path))
        events = json.load(open(events_path))
        ulog = ULog(ulog_path)
    except Exception as exc:
        row['reason'] = 'read error: ' + repr(exc)
        return row

    level = params.get('level_Nm')
    group = params.get('group')
    run = params.get('run')
    row.update(level=level, group=group, run=run)
    check = {'case': case, 'level_Nm': level, 'group': group, 'run': run}
    if group not in EXPECTED_GROUP:
        row['reason'] = 'bad group in params'
        return row
    expected = EXPECTED_GROUP[group]
    force_expected = params.get('force_amplitude_N', events.get('force_amplitude_N'))
    check['force_amplitude_N'] = force_expected

    # Effective parameters (the runner sets them after boot; use the last change).
    got_group = {k: final_param(ulog, k) for k in GROUP_KEYS}
    group_ok = all(near(got_group[k], expected[k], 1e-6) for k in GROUP_KEYS)
    torque_params = {k: final_param(ulog, k) for k in ('SIM_GZ_DIST_AX', 'SIM_GZ_DIST_AY')}
    level_ok = all(near(torque_params[k], level, 0.002) for k in torque_params)
    common_actual = {k: final_param(ulog, k) for k in COMMON_EXPECTED}
    common_bad = {k: {'expected': v, 'actual': common_actual[k]}
                  for k, v in COMMON_EXPECTED.items()
                  if not near(common_actual[k], v, 1e-4)}
    row['group_param_ok'] = bool(group_ok)
    row['level_param_ok'] = bool(level_ok)
    row['common_param_ok'] = not common_bad
    check.update({
        'actual_group': got_group,
        'expected_group': expected,
        'actual_torque_amplitude_Nm': torque_params,
        'common_parameters': common_actual,
        'common_parameters_bad': common_bad,
    })
    if not group_ok:
        row['reason'] = f'group params {got_group} != {expected}'
        return row
    if not level_ok:
        row['reason'] = f'torque params {torque_params} != {level}'
        return row
    if common_bad:
        row['reason'] = 'common params: ' + ', '.join(common_bad)
        return row
    if events.get('force_frame') != 'world_enu':
        row['reason'] = f'force frame {events.get("force_frame")} != world_enu'
        return row

    # Topic coverage and the actual window.
    topics, missing = check_topics(ulog)
    row['topics_ok'] = not missing
    check['topics'] = topics
    check['missing_topics'] = missing
    if missing:
        row['reason'] = 'missing topics: ' + ', '.join(missing)
        return row

    t0 = metrics.get('torque_start_boot_s')
    row['torque_start_boot_s'] = t0
    row['boot_offset_s'] = metrics.get('alignment', {}).get('boot_offset_s')
    pos = dataset(ulog, 'vehicle_local_position')
    t_pos = run_times.data_time(pos.data, t0)
    row['pre_start_s'] = float(-np.min(t_pos))
    row['data_span_s'] = float(np.max(t_pos))
    coverage_ok = (np.min(t_pos) <= -5.0) and (np.max(t_pos) >= 29.5)
    row['coverage_ok'] = bool(coverage_ok)
    check['coverage'] = {'pre_start_s': row['pre_start_s'],
                         'data_span_s': row['data_span_s'],
                         'ok': bool(coverage_ok)}
    if not coverage_ok:
        row['reason'] = 'log does not cover the hover + 30 s window'
        return row

    # Landing is taken from the ULog (land detector and final altitude), not
    # from the MAVLink flightmode string, which can remain stale because the
    # landing loop only parses LOCAL_POSITION_NED.
    land = dataset(ulog, 'vehicle_land_detected')
    landed_ulog = None
    if land is not None and len(land.data.get('landed', [])):
        landed_ulog = bool(np.asarray(land.data['landed'])[-1])
    final_z = float(np.asarray(pos.data['z'])[-1])
    landing_ok = bool(landed_ulog) or final_z > -0.45
    row['landed_ulog'] = landed_ulog
    row['final_z_m'] = final_z
    check['landing'] = {'landed_ulog': landed_ulog, 'final_z_m': final_z,
                        'mavlink_flightmode': events.get('done_mode'),
                        'ok': landing_ok}

    # Effective inner-loop gains.
    gains = effective_gains(ulog, metrics)
    row['torque_scale'] = json.dumps(gains['torque_scale_mean'])
    row['pid_effective'] = json.dumps(gains['pid_effective'])
    row['indi_effective'] = json.dumps(gains['indi_effective'])
    row['gain_rel_diff'] = json.dumps(gains['relative_difference'])
    gain_ok = bool(gains['pid_matches_target'] and gains['indi_matches_pid'])
    row['gain_ok'] = gain_ok
    check['effective_gains'] = gains
    if not gains['pid_matches_target']:
        row['reason'] = f'PID effective P {gains["pid_effective"]} != {PID_EFFECTIVE_TARGET}'
        return row
    if not gains['indi_matches_pid']:
        row['reason'] = f'INDI effective P {gains["indi_effective"]} != PID'
        return row

    # Actuator force / torque verification from wrench.csv.
    wrench_check = check_wrench(
        metrics, force_expected, level,
        [events.get('torque', {}).get('roll_frequency_Hz'),
         events.get('torque', {}).get('pitch_frequency_Hz')])
    row['force_amp_ok'] = not any(s.startswith('force') for s in wrench_check['issues'])
    row['torque_ok'] = not any(s.startswith('torque') for s in wrench_check['issues'])
    row['force_edges_ok'] = not any(
        ('edge' in s or 'duration' in s) for s in wrench_check['issues'])
    check['wrench'] = wrench_check
    pulses = wrench_check['force']['pulses']
    if len(pulses) > 0:
        row['force1_N'] = pulses[0].get('mean_force_N')
        row['force_enu1'] = json.dumps(pulses[0].get('enu_mean_N'))
    if len(pulses) > 1:
        row['force2_N'] = pulses[1].get('mean_force_N')
        row['force_enu2'] = json.dumps(pulses[1].get('enu_mean_N'))
    row['torque_max_Nm'] = metrics.get('applied_wrench', {}).get('torque_magnitude_max_Nm')
    row['torque_corr'] = metrics.get('applied_wrench', {}).get('torque_magnitude_corr')
    if wrench_check['issues']:
        row['reason'] = 'wrench: ' + ', '.join(wrench_check['issues'])
        return row

    # Active-loop checks.
    ai = metrics.get('acceleration_indi', {})
    ri = metrics.get('rate_indi', {})
    row['outer_indi_active'] = ai.get('active_fraction_0_30s')
    row['outer_indi_valid'] = ai.get('feedback_valid_fraction_0_30s')
    row['inner_indi_active'] = ri.get('active_fraction_0_30s')
    if group in ('A', 'B'):
        if row['outer_indi_active'] is None or row['outer_indi_active'] > 0.01:
            row['reason'] = 'outer-loop INDI unexpectedly active'
            return row
    else:
        if row['outer_indi_active'] is None or row['outer_indi_active'] < 0.99:
            row['reason'] = 'outer-loop INDI not active'
            return row
        if row['outer_indi_valid'] is None or row['outer_indi_valid'] < 0.99:
            row['reason'] = 'outer-loop INDI feedback not valid'
            return row
    if group == 'A':
        if row['inner_indi_active'] is None or row['inner_indi_active'] > 0.01:
            row['reason'] = 'inner-loop INDI unexpectedly active'
            return row
    else:
        if row['inner_indi_active'] is None or row['inner_indi_active'] < 0.99:
            row['reason'] = 'inner-loop INDI not active'
            return row

    # Allocation: torque instance is multi_id 1 for CA_AIRFRAME 16.
    alloc = metrics.get('allocator', {})
    row['allocator_methods'] = json.dumps(alloc.get('status_methods', {}))
    torque_inst = alloc.get('torque_instance') or {}
    row['torque_instance_method'] = torque_inst.get('allocation_method')
    row['fallback_fraction'] = torque_inst.get('fallback_fraction_0_30s')
    row['rho_min'] = torque_inst.get('solver_rho_min_valid')
    row['pca_scaled_fraction'] = torque_inst.get('valid_scaled_fraction')
    row['pca_valid_samples'] = torque_inst.get('valid_samples_0_30s')
    methods = set(int(v) for v in alloc.get('status_methods', {}).values())
    status_methods = alloc.get('status_methods', {})
    force_matrix_method = (int(status_methods['0'])
                           if '0' in status_methods else None)
    allocator_ok = (torque_inst.get('allocation_method') == expected['CA_METHOD']
                    and force_matrix_method == 3)
    # Instance 0 is the force/vertical matrix; it is INV for this airframe.
    row['allocator_ok'] = bool(allocator_ok)
    check['allocator'] = {
        'status_methods': alloc.get('status_methods'),
        'torque_instance': torque_inst,
        'torque_setpoint_scale': alloc.get('torque_setpoint_scale'),
        'ok': bool(allocator_ok),
    }
    if not allocator_ok:
        row['reason'] = f'allocator method {methods}/{row["torque_instance_method"]} != {expected["CA_METHOD"]}'
        return row
    if group == 'D':
        if torque_inst.get('valid_samples_0_30s', 0) <= 0:
            row['reason'] = 'no valid PCA samples'
            return row
    else:
        if (torque_inst.get('fallback_fraction_0_30s') or 0.0) > 0.0:
            row['reason'] = 'INV torque instance reported fallback'
            return row

    sv = metrics.get('servos', {})
    row['servo_max_deg'] = sv.get('joint_actual_max_abs_deg')
    row['servo_sat_fraction'] = sv.get('raw_cmd_saturated_fraction')
    pe = metrics.get('position_error_0_30s', {})
    at = metrics.get('attitude_0_30s', {})
    row['pos_rms_m'] = pe.get('rms_m')
    row['pos_peak_m'] = pe.get('peak_m')
    row['horizontal_rms_m'] = pe.get('horizontal_rms_m')
    row['horizontal_peak_m'] = pe.get('horizontal_peak_m')
    row['alt_max_err_m'] = pe.get('altitude_max_abs_error_m')
    row['yaw_max_dev_deg'] = at.get('yaw_max_abs_dev_deg')
    row['att_peak_deg'] = max(at.get('roll_peak_abs_deg') or 0.0,
                              at.get('pitch_peak_abs_deg') or 0.0)
    row['done_mode'] = events.get('done_mode')
    check['position'] = pe
    check['attitude'] = at
    check['servos'] = sv

    if events.get('error'):
        row['reason'] = 'event error: ' + str(events.get('error'))
        check['status'] = 'technical_failure'
        write_check(run_dir, check)
        return row
    if not landing_ok:
        row['status'] = 'unstable'
        row['reason'] = 'vehicle did not land'
        check['status'] = row['status']
        check['reason'] = row['reason']
        write_check(run_dir, check)
        return row
    if row['data_span_s'] is not None and row['data_span_s'] < 28.0:
        row['status'] = 'unstable'
        row['reason'] = 'log ended before 28 s after torque start'
        check['status'] = row['status']
        check['reason'] = row['reason']
        write_check(run_dir, check)
        return row

    # A completed 30 s run keeps its full metrics even when it is degraded.
    # Record the degradation instead of discarding the window.
    notes = []
    if row['servo_sat_fraction'] and row['servo_sat_fraction'] > 0:
        notes.append('servo saturation observed')
    if (row['att_peak_deg'] or 0.0) > 60.0:
        notes.append('attitude peak > 60 deg')
    if (row['pos_peak_m'] or 0.0) > 5.0:
        notes.append('position error peak > 5 m')
    if (row['yaw_max_dev_deg'] or 0.0) > 60.0:
        notes.append('heading deviation > 60 deg')
    row['status'] = 'valid'
    row['reason'] = '; '.join(notes)
    check['status'] = row['status']
    check['reason'] = row['reason']
    check['degraded_flags'] = notes
    write_check(run_dir, check)
    return row


def write_check(run_dir, check):
    try:
        with open(os.path.join(run_dir, 'parameter_check.json'), 'w') as f:
            json.dump(check, f, indent=2)
    except OSError:
        pass


def torque_scale_check(rows):
    """Compare INV (C) and PCA (D) torque normalization scales per level."""
    out = {}
    for level in sorted(set(r['level'] for r in rows if r['level'] is not None)):
        by_group = {}
        for r in rows:
            if r['level'] != level or r['status'] != 'valid':
                continue
            try:
                scale = json.loads(r['torque_scale']) if r['torque_scale'] else None
            except Exception:
                scale = None
            if scale:
                by_group[r['group']] = scale
        if 'C' in by_group and 'D' in by_group:
            diff = [abs(a - b) for a, b in zip(by_group['C'], by_group['D'])]
            out[f'M{int(round(level * 100)):03d}'] = {
                'inv_C': by_group['C'], 'pca_D': by_group['D'],
                'max_abs_diff': max(diff), 'consistent': max(diff) <= 1e-3,
            }
        else:
            out[f'M{int(round(level * 100)):03d}'] = {
                'inv_C': by_group.get('C'), 'pca_D': by_group.get('D'),
                'consistent': None,
            }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    args = p.parse_args()

    rows = []
    for tag in sorted(os.listdir(args.data_root)):
        level_dir = os.path.join(args.data_root, tag)
        if not tag.startswith('M') or not os.path.isdir(level_dir):
            continue
        for group in 'ABCD':
            group_dir = os.path.join(level_dir, group)
            if not os.path.isdir(group_dir):
                continue
            for run in sorted(os.listdir(group_dir)):
                run_dir = os.path.join(group_dir, run)
                if os.path.isdir(run_dir):
                    rows.append(analyse_run(run_dir))

    out_csv = os.path.join(args.data_root, 'verification.csv')
    if rows:
        with open(out_csv, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    json.dump(rows, open(os.path.join(args.data_root, 'verification.json'), 'w'), indent=2)
    scales = torque_scale_check(rows)
    json.dump(scales, open(os.path.join(args.data_root, 'torque_scale_check.json'), 'w'),
              indent=2)

    counts = {'valid': 0, 'unstable': 0, 'technical_failure': 0}
    for r in rows:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    print('runs:', len(rows), counts)
    for r in rows:
        if r['status'] != 'valid':
            print(r['status'], r['case'], '-', r['reason'])
    print('torque scale check:', json.dumps(scales, indent=2))
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
