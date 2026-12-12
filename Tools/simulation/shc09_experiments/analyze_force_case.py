#!/usr/bin/env python3
"""Analyse one SHC09 hover + torque + force-pulse case.

Outputs ``metrics.json``, ``trajectory.csv`` and ``overview.png`` in the run
directory.  Every time axis is relative to the *actual* torque start taken from
the Gazebo wrench log (see :mod:`run_times`), not to the stale
``torque_start_boot_ms`` recorded by older flight scripts.
"""

import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pyulog import ULog

import run_times

PULSES = run_times.NOMINAL_PULSES


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--force', type=float, required=True)
    p.add_argument('--group', choices=['A', 'B', 'C', 'D'], required=True)
    p.add_argument('--title', default='')
    return p.parse_args()


def dataset(ulog, name, multi_id=0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == multi_id:
            return d
    return None


def quat_to_body_y(q):
    """Return body +Y unit vector in NED for quaternion arrays q=[w,x,y,z]."""
    w, x, y, z = q
    return np.stack([
        2.0 * (x * y - w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - w * x),
    ], axis=-1)


def nearest_indices(t_src, t_dst):
    idx = np.searchsorted(t_src, t_dst)
    idx = np.clip(idx, 1, len(t_src) - 1)
    left = t_src[idx - 1]
    right = t_src[idx]
    return np.where(np.abs(t_dst - left) <= np.abs(t_dst - right), idx - 1, idx)


def _band(values):
    return {
        'mean': float(np.mean(values)), 'std': float(np.std(values)),
        'p2p5': float(np.percentile(values, 2.5)),
        'p97p5': float(np.percentile(values, 97.5)),
        'min': float(np.min(values)), 'max': float(np.max(values)),
    }


def run_metrics(t, v_along, d_along, bg_mask, bg_late_mask, pulse_start, pulse_end):
    # Full pre-pulse torque-only window (task definition: t = 0 .. 10 s).
    bg_full = _band(v_along[bg_mask])
    d_bg_full = _band(d_along[bg_mask])
    # The last 5 s before the pulse: the immediately preceding periodic
    # background used for the response ratio and recovery band.
    bg_late = _band(v_along[bg_late_mask])
    d_bg_late = _band(d_along[bg_late_mask])

    # Peak response inside the pulse window.
    k = np.where((t >= pulse_start) & (t <= pulse_end))[0]
    peak_v_signed = float(v_along[k][np.argmax(np.abs(v_along[k]))])
    peak_v_abs = float(np.max(np.abs(v_along[k])))
    max_d_abs = float(np.max(np.abs(d_along[k])))
    peak_v_rel = float(peak_v_abs / max(bg_full['std'], 1e-6))

    # Recovery: both velocity and displacement back inside the pre-pulse
    # torque-only background band (t = 0 .. 10 s) for at least 0.5 s. Start at
    # release. The band is deliberately the full clean torque-only phase: the
    # interval just before pulse 2 still contains the recovery from pulse 1.
    rec_v = None
    rec_d = None
    after = np.where(t >= pulse_end)[0]
    for j, idx in enumerate(after):
        if rec_v is None and bg_full['p2p5'] <= v_along[idx] <= bg_full['p97p5']:
            jj = after[j:]
            jj = jj[t[jj] <= t[idx] + 0.5]
            if len(jj) and np.all((v_along[jj] >= bg_full['p2p5']) &
                                  (v_along[jj] <= bg_full['p97p5'])):
                rec_v = float(t[idx] - pulse_end)
        if rec_d is None and d_bg_full['p2p5'] <= d_along[idx] <= d_bg_full['p97p5']:
            jj = after[j:]
            jj = jj[t[jj] <= t[idx] + 0.5]
            if len(jj) and np.all((d_along[jj] >= d_bg_full['p2p5']) &
                                  (d_along[jj] <= d_bg_full['p97p5'])):
                rec_d = float(t[idx] - pulse_end)
        if rec_v is not None and rec_d is not None:
            break

    return {
        'background_full_0_10s': {
            'v_along_mean_mps': bg_full['mean'], 'v_along_std_mps': bg_full['std'],
            'v_along_p2p5_mps': bg_full['p2p5'], 'v_along_p97p5_mps': bg_full['p97p5'],
            'd_along_mean_m': d_bg_full['mean'], 'd_along_std_m': d_bg_full['std'],
            'd_along_p2p5_m': d_bg_full['p2p5'], 'd_along_p97p5_m': d_bg_full['p97p5'],
        },
        'background_last_5s': {
            'v_along_mean_mps': bg_late['mean'], 'v_along_std_mps': bg_late['std'],
            'v_along_p2p5_mps': bg_late['p2p5'], 'v_along_p97p5_mps': bg_late['p97p5'],
            'v_along_min_mps': bg_late['min'], 'v_along_max_mps': bg_late['max'],
            'd_along_mean_m': d_bg_late['mean'], 'd_along_std_m': d_bg_late['std'],
            'd_along_p2p5_m': d_bg_late['p2p5'], 'd_along_p97p5_m': d_bg_late['p97p5'],
            'd_along_min_m': d_bg_late['min'], 'd_along_max_m': d_bg_late['max'],
        },
        'pulse': {
            'peak_v_along_signed_mps': peak_v_signed,
            'peak_abs_v_along_mps': peak_v_abs,
            'peak_v_along_over_bg_std': peak_v_rel,
            'peak_v_along_minus_bg_p97p5_mps': peak_v_abs - bg_full['p97p5'],
            'max_abs_d_along_m': max_d_abs,
            'max_abs_d_along_minus_bg_p97p5_m': max_d_abs - d_bg_full['p97p5'],
            'recovery_v_along_s': rec_v,
            'recovery_d_along_s': rec_d,
        },
    }


def position_metrics(t_pos, p_ned):
    err_ned = p_ned - np.array([0.0, 0.0, -10.0])
    err_norm = np.linalg.norm(err_ned, axis=1)
    m30 = (t_pos >= 0.0) & (t_pos <= 30.0)
    return {
        'samples': int(m30.sum()),
        'rms_m': float(np.sqrt(np.mean(err_norm[m30] ** 2))),
        'peak_m': float(np.max(err_norm[m30])),
        'x_rms_m': float(np.sqrt(np.mean(err_ned[m30, 0] ** 2))),
        'y_rms_m': float(np.sqrt(np.mean(err_ned[m30, 1] ** 2))),
        'z_rms_m': float(np.sqrt(np.mean(err_ned[m30, 2] ** 2))),
        'horizontal_rms_m': float(np.sqrt(np.mean(np.sum(err_ned[m30, :2] ** 2, axis=1)))),
        'horizontal_peak_m': float(np.max(np.linalg.norm(err_ned[m30, :2], axis=1))),
        'altitude_max_abs_error_m': float(np.max(np.abs(err_ned[m30, 2]))),
        'position_min_m': float(np.min(p_ned[m30, 2])),
        'position_max_m': float(np.max(p_ned[m30, 2])),
        'end_30s_m': float(err_norm[m30][-1]) if m30.any() else None,
    }


def servo_metrics(run, t0_gz_s):
    """Servo command / target / actual metrics from the Gazebo servo log."""
    out = {}
    servo_path = os.path.join(run, 'servo.csv')
    if not os.path.exists(servo_path) or os.path.getsize(servo_path) == 0:
        return out
    servo = np.genfromtxt(servo_path, delimiter=',', names=True)
    if servo.ndim == 0:
        servo = servo.reshape(1)
    ts = np.asarray(servo['sim_time_s'], dtype=float) - t0_gz_s
    m = (ts >= 0.0) & (ts <= 30.0)
    if not m.any():
        return out
    raw_cols = [f'raw_{i}_deg' for i in range(1, 7)]
    cmd_cols = [f'cmd_{i}_deg' for i in range(1, 7)]
    act_cols = [f'actual_{i}_deg' for i in range(1, 7)]
    bias_cols = [f'bias_{i}_deg' for i in range(1, 7)]
    raw = np.array([servo[c][m] for c in raw_cols])
    cmd = np.array([servo[c][m] for c in cmd_cols])
    act = np.array([servo[c][m] for c in act_cols])
    bias = np.array([servo[c][m] for c in bias_cols])
    saturated = np.abs(raw) > 39.5
    any_sat = np.any(saturated, axis=0)
    out = {
        'raw_cmd_max_abs_deg': float(np.max(np.abs(raw))),
        'joint_target_max_abs_deg': float(np.max(np.abs(cmd))),
        'joint_actual_max_abs_deg': float(np.max(np.abs(act))),
        'bias_max_abs_deg': float(np.max(np.abs(bias))),
        'raw_cmd_p99_abs_deg': float(np.percentile(np.abs(raw), 99)),
        'joint_actual_p99_abs_deg': float(np.percentile(np.abs(act), 99)),
        'raw_cmd_saturated_samples': int(np.sum(saturated)),
        'raw_cmd_saturated_fraction': float(np.mean(any_sat)),
        'joint_actual_saturated_samples': int(np.sum(np.abs(act) > 39.5)),
        'raw_cmd_saturation_by_servo': [int(v) for v in np.sum(saturated, axis=1)],
        'raw_cmd_max_by_servo_deg': [float(v) for v in np.max(np.abs(raw), axis=1)],
        'joint_actual_max_by_servo_deg': [float(v) for v in np.max(np.abs(act), axis=1)],
        'samples': int(m.sum()),
        'sample_rate_hz': float(1.0 / np.median(np.diff(ts[m]))) if m.sum() > 1 else None,
    }
    return out


def allocator_metrics(ulog, t0_boot_s):
    status_by_id = {d.multi_id: d for d in ulog.data_list
                    if d.name == 'control_allocator_status'}
    diag_by_id = {d.multi_id: d for d in ulog.data_list
                  if d.name == 'control_allocator_diagnostics'}
    allocator = {'instances': [], 'status_methods': {}}

    for mid, d in sorted(diag_by_id.items()):
        data = d.data
        t_d = run_times.data_time(data, t0_boot_s)
        m = (t_d >= 0.0) & (t_d <= 30.0)
        if not m.any():
            continue
        method = None
        if mid in status_by_id:
            vals = np.asarray(status_by_id[mid].data['allocation_method'])
            if len(vals):
                method = int(vals[0])
        fallback = np.asarray(data['fallback']).astype(bool)
        rho = np.asarray(data['solver_rho'], dtype=float)
        sstatus = np.asarray(data['solver_status'])
        serr = np.asarray(data['solver_err'])
        m_pulse = np.zeros_like(m)
        for s, e in PULSES:
            m_pulse |= (t_d >= s) & (t_d <= e)
        # Valid PCA samples: solver reported success and no fallback. rho is
        # the first-stage scaling factor in (0, 1].
        valid = (sstatus == 1) & (~fallback) & (rho > 0.0) & (rho <= 1.0 + 1e-6)
        valid &= m
        scaled = valid & (rho < 0.999)
        inst = {
            'multi_id': mid,
            'allocation_method': method,
            'samples_0_30s': int(m.sum()),
            'fallback_samples_0_30s': int(fallback[m].sum()),
            'fallback_fraction_0_30s': float(fallback[m].mean()),
            'fallback_samples_pulses': int(fallback[m_pulse].sum()),
            'solver_rho_min': float(np.min(rho[m])),
            'solver_rho_min_valid': float(np.min(rho[valid])) if valid.any() else None,
            'solver_rho_min_pulses': float(np.min(rho[m & m_pulse])) if (m & m_pulse).any() else None,
            'scaled_samples_0_30s': int(np.sum((rho[m] > 0) & (rho[m] < 1))),
            'valid_samples_0_30s': int(valid.sum()),
            'valid_scaled_samples_0_30s': int(scaled.sum()),
            'valid_scaled_fraction': float(scaled.sum() / max(valid.sum(), 1)),
            'valid_rho_mean': float(np.mean(rho[valid])) if valid.any() else None,
            'solver_status_values': sorted(int(v) for v in set(sstatus[m])),
            'solver_err_values': sorted(int(v) for v in set(serr[m])),
            'solver_status_counts': {str(int(k)): int(v)
                                     for k, v in zip(*np.unique(sstatus[m], return_counts=True))},
            'solver_err_counts': {str(int(k)): int(v)
                                  for k, v in zip(*np.unique(serr[m], return_counts=True))},
        }
        allocator['instances'].append(inst)

    allocator['status_methods'] = {
        str(mid): int(np.asarray(d.data['allocation_method'])[0])
        for mid, d in sorted(status_by_id.items())
        if len(d.data['allocation_method'])
    }

    # The torque matrix is allocation instance 1 for CA_AIRFRAME 16/17.
    torque_inst = next((i for i in allocator['instances'] if i['multi_id'] == 1), None)
    allocator['torque_instance'] = torque_inst
    if torque_inst is not None:
        allocator['torque_instance_method'] = torque_inst['allocation_method']
        allocator['pca'] = {
            'enabled': torque_inst['allocation_method'] == 6,
            'valid_rho_min': torque_inst['solver_rho_min_valid'],
            'valid_scaled_samples': torque_inst['valid_scaled_samples_0_30s'],
            'valid_scaled_fraction': torque_inst['valid_scaled_fraction'],
            'fallback_fraction': torque_inst['fallback_fraction_0_30s'],
            'fallback_samples': torque_inst['fallback_samples_0_30s'],
            'valid_samples': torque_inst['valid_samples_0_30s'],
        }

    # Torque normalization scale (physical torque -> normalized torque).
    av = dataset(ulog, 'allocation_value')
    if av is not None:
        data = av.data
        t_a = run_times.data_time(data, t0_boot_s)
        m = (t_a >= 0.0) & (t_a <= 30.0)
        scale = np.stack([np.asarray(data[f'torque_setpoint_scale[{i}]'], dtype=float)[m]
                          for i in range(3)], axis=-1)
        if len(scale):
            allocator['torque_setpoint_scale'] = {
                'mean': [float(v) for v in np.mean(scale, axis=0)],
                'std': [float(v) for v in np.std(scale, axis=0)],
                'min': [float(v) for v in np.min(scale, axis=0)],
                'max': [float(v) for v in np.max(scale, axis=0)],
                'samples': int(len(scale)),
                'constant': bool(np.all(np.std(scale, axis=0) <= 1e-6)),
            }
    return allocator


def wrench_metrics(run, ev, ulog, t0_boot_s, alignment):
    wrench = alignment['wrench']
    header = alignment['header_s']
    out = {
        'samples': 0 if wrench is None else int(len(wrench)),
        'sample_dt_max_s': None,
        'force_pulses': [],
        'torque_magnitude_min_Nm': None,
        'torque_magnitude_max_Nm': None,
        'torque_magnitude_corr': None,
        'torque_magnitude_rms_error_Nm': None,
    }
    if wrench is None or len(wrench) == 0:
        return out

    t = header - header[0]
    force = np.stack([wrench['force_x_enu'], wrench['force_y_enu'],
                      wrench['force_z_enu']], axis=-1).astype(float)
    torque_world = np.stack([wrench['torque_x_enu'], wrench['torque_y_enu'],
                             wrench['torque_z_enu']], axis=-1).astype(float)
    fmag = np.linalg.norm(force, axis=1)
    tmag = np.linalg.norm(torque_world, axis=1)

    force_amp = ev.get('force_amplitude_N')
    out['force_pulses'] = run_times.detect_force_pulses(
        wrench, header, force_amp if force_amp is not None else 0.0)
    between = (t > 13.5) & (t < 19.0)
    post = (t > 23.5)
    before = (t >= 0.0) & (t < 9.5)
    off_pulse = ((t >= 0.0) & (t <= 30.0) &
                 ~(((t >= 9.9) & (t <= 12.6)) | ((t >= 19.9) & (t <= 22.6))))
    out.update({
        'sample_dt_max_s': float(np.max(np.diff(t))) if len(t) > 1 else None,
        'force_before_first_pulse_max_N': float(np.max(fmag[before])) if before.any() else None,
        'force_between_pulses_max_N': float(np.max(fmag[between])) if between.any() else None,
        'force_after_second_pulse_max_N': float(np.max(fmag[post])) if post.any() else None,
        'force_off_pulse_max_N': float(np.max(fmag[off_pulse])) if off_pulse.any() else None,
        'torque_magnitude_min_Nm': float(np.min(tmag)),
        'torque_magnitude_max_Nm': float(np.max(tmag)),
        'torque_max_step_Nm': float(np.max(np.abs(np.diff(tmag)))) if len(t) > 1 else None,
        'force_enu_mean_N': [float(v) for v in np.mean(force, axis=0)],
        'force_enu_max_abs_N': [float(v) for v in np.max(np.abs(force), axis=0)],
    })

    # Per-pulse ENU force components: the batch expects (0, +amp, 0) N.
    for i, pulse in enumerate(out['force_pulses']):
        if not pulse.get('detected'):
            continue
        m = (t >= pulse['t_on_s']) & (t <= pulse['t_off_s'])
        mean_enu = np.mean(force[m], axis=0)
        expected = np.array([0.0, float(force_amp or 0.0), 0.0])
        pulse['force_enu_mean_N'] = [float(v) for v in mean_enu]
        pulse['force_enu_min_N'] = [float(v) for v in np.min(force[m], axis=0)]
        pulse['force_enu_max_N'] = [float(v) for v in np.max(force[m], axis=0)]
        pulse['force_enu_error_N'] = float(np.linalg.norm(mean_enu - expected))
        pulse['force_enu_expected_N'] = [float(v) for v in expected]

    # Body-frame torque and force. The plugin applies them in PX4 body FRD and
    # publishes the rotated world-ENU wrench, so rotating back with the logged
    # attitude recovers the commanded body signals.
    att = dataset(ulog, 'vehicle_attitude')
    if att is not None:
        torque_frd, force_frd = run_times._body_frame_wrench(
            wrench, header + (t0_boot_s - header[0]), att.data)
        out['force_body_frd_mean_N'] = [float(v) for v in np.mean(force_frd, axis=0)]
        out['torque_body_frd_mean_Nm'] = [float(v) for v in np.mean(torque_frd, axis=0)]
        out['torque_body_frd_rms_Nm'] = [float(v) for v in np.sqrt(np.mean(torque_frd ** 2, axis=0))]
        out['torque_body_frd_max_abs_Nm'] = [float(v) for v in np.max(np.abs(torque_frd), axis=0)]
        tp = ev.get('torque', {})
        window = (t >= 0.0) & (t <= 30.0)
        if tp and window.any():
            fits = {}
            for axis, key, freq_key in (
                    (0, 'roll', 'roll_frequency_Hz'),
                    (1, 'pitch', 'pitch_frequency_Hz')):
                fits[key] = run_times.sine_fit(t[window], torque_frd[window, axis],
                                               tp.get(freq_key, 0.0))
            fits['yaw'] = run_times.sine_fit(t[window], torque_frd[window, 2], 0.0)
            fits['roll_frequency_estimate'] = run_times.estimate_frequency(
                t[window], torque_frd[window, 0], 0.10, 0.35)
            fits['pitch_frequency_estimate'] = run_times.estimate_frequency(
                t[window], torque_frd[window, 1], 0.25, 0.55)
            out['torque_sine_fit'] = fits
            # Expected magnitude for the legacy correlation check.
            exp = np.sqrt((tp['roll_amplitude_Nm'] *
                           np.sin(2 * np.pi * tp['roll_frequency_Hz'] * t)) ** 2 +
                          (tp['pitch_amplitude_Nm'] *
                           np.sin(2 * np.pi * tp['pitch_frequency_Hz'] * t)) ** 2)
            plateau = (t > 1.0) & (t < 29.0)
            err = tmag[plateau] - exp[plateau]
            out['torque_magnitude_rms_error_Nm'] = float(np.sqrt(np.mean(err ** 2)))
            out['torque_magnitude_corr'] = float(np.corrcoef(tmag[plateau], exp[plateau])[0, 1])

        # Body-frame force components are informational only: the batch force
        # is fixed in world ENU, so its body direction changes with attitude.
        for i, pulse in enumerate(out['force_pulses']):
            if not pulse.get('detected'):
                continue
            m = (t >= pulse['t_on_s']) & (t <= pulse['t_off_s'])
            pulse['force_body_frd_mean_N'] = [float(v) for v in np.mean(force_frd[m], axis=0)]
    return out


def main():
    args = parse_args()
    run = args.run
    ulogs = glob.glob(os.path.join(run, '*.ulg'))
    if not ulogs:
        raise SystemExit('no ULog in ' + run)
    ulog = ULog(ulogs[0])
    ev = run_times.load_events(run)
    align = run_times.alignment(run, ev)
    if align['t0_boot_s'] is None:
        raise SystemExit('no wrench log for ' + run)
    t0_boot_s = align['t0_boot_s']
    t0_gz_s = align['t0_gz_s']

    pos = dataset(ulog, 'vehicle_local_position')
    att = dataset(ulog, 'vehicle_attitude')
    indi = dataset(ulog, 'acceleration_indi_status')
    rate_status = dataset(ulog, 'rate_ctrl_status')

    t_pos = run_times.data_time(pos.data, t0_boot_s)
    p_ned = np.stack([pos.data['x'], pos.data['y'], pos.data['z']], axis=-1)
    v_ned = np.stack([pos.data['vx'], pos.data['vy'], pos.data['vz']], axis=-1)

    t_att = run_times.data_time(att.data, t0_boot_s)
    q = np.stack([att.data[f'q[{i}]'] for i in range(4)])
    y_body = quat_to_body_y(q)

    idx = nearest_indices(t_att, t_pos)
    # Body-to-NED rotation matrix, shape (n, 3, 3).
    R = np.stack([
        np.stack([1 - 2 * (q[2] ** 2 + q[3] ** 2), 2 * (q[1] * q[2] - q[0] * q[3]), 2 * (q[1] * q[3] + q[0] * q[2])], axis=-1),
        np.stack([2 * (q[1] * q[2] + q[0] * q[3]), 1 - 2 * (q[1] ** 2 + q[3] ** 2), 2 * (q[2] * q[3] - q[0] * q[1])], axis=-1),
        np.stack([2 * (q[1] * q[3] - q[0] * q[2]), 2 * (q[2] * q[3] + q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2)], axis=-1),
    ], axis=-2)
    # v_body = R^T v_ned, with R sampled at the position timestamps.
    R = R[idx]
    v_body = np.einsum('nji,nj->ni', R, v_ned)

    # The runtime force is a fixed world-ENU +Y push in this batch. ENU +Y is
    # PX4 NED +X, so the along-force response is the NED x position / vx.
    v_along = v_ned[:, 0]
    metrics = {
        'run': os.path.basename(run), 'group': args.group,
        'force_amplitude_N': args.force,
        'force_frame': ev.get('force_frame'),
        'force_axis_ned': 'x',
        'alignment': {
            'torque_start_gz_s': align['t0_gz_s'],
            'torque_start_header_s': align['t0_header_s'],
            'torque_start_boot_s': t0_boot_s,
            'boot_offset_s': align['boot_offset_s'],
            'boot_offset_spread_s': align['boot_offset_spread_s'],
            'boot_offset_anchors': align['boot_offset_anchors'],
        },
        'torque_start_boot_s': t0_boot_s,
        'torque_start_gz_s': t0_gz_s,
        'torque_params': ev.get('torque', {}),
        'pulses': [],
    }
    for pstart, pend in PULSES:
        k = np.argmin(np.abs(t_pos - pstart))
        d_along_ref = p_ned[:, 0] - 0.0
        d_along_onset = p_ned[:, 0] - p_ned[k, 0]
        m_bg = (t_pos >= 0.0) & (t_pos < 10.0)
        m_bg_late = (t_pos >= max(0.0, pstart - 5.0)) & (t_pos < pstart)
        m_p = (t_pos >= pstart) & (t_pos <= pend)
        mm = run_metrics(t_pos, v_along, d_along_onset, m_bg, m_bg_late, pstart, pend)
        mm['pulse']['axis'] = 'NED x (world ENU +Y force)'
        mm['pulse']['max_abs_d_along_from_reference_m'] = float(np.max(np.abs(d_along_ref[m_p])))
        mm['pulse']['max_horizontal_error_m'] = float(
            np.max(np.linalg.norm(p_ned[m_p, :2], axis=1)))
        mm['pulse']['max_horizontal_displacement_from_onset_m'] = float(
            np.max(np.linalg.norm(p_ned[m_p, :2] - p_ned[k, :2], axis=1)))
        mm['pulse']['max_ned_x_error_m'] = float(np.max(np.abs(p_ned[m_p, 0])))
        mm['pulse']['max_ned_y_error_m'] = float(np.max(np.abs(p_ned[m_p, 1])))
        mm['pulse']['direction_ned'] = [1.0, 0.0, 0.0]
        mm['pulse']['t_start_s'] = pstart
        mm['pulse']['t_end_s'] = pend
        metrics['pulses'].append(mm)

    # Whole-window position / attitude metrics (t = 0 .. 30 s).
    metrics['position_error_0_30s'] = position_metrics(t_pos, p_ned)

    gt_pos = dataset(ulog, 'vehicle_local_position_groundtruth')
    if gt_pos is not None:
        t_gt = run_times.data_time(gt_pos.data, t0_boot_s)
        p_gt = np.stack([gt_pos.data['x'], gt_pos.data['y'],
                         gt_pos.data['z']], axis=-1)
        metrics['groundtruth_position_error_0_30s'] = position_metrics(t_gt, p_gt)

    # Attitude / rate RMS during each pulse and the whole window.
    roll = np.arctan2(2 * (q[0] * q[1] + q[2] * q[3]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
    pitch = np.arcsin(np.clip(2 * (q[0] * q[2] - q[3] * q[1]), -1, 1))
    yaw = np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    m_att30 = (t_att >= 0.0) & (t_att <= 30.0)
    yaw0_idx = np.where((t_att >= 0.0) & (t_att <= 1.0))[0]
    yaw0 = float(yaw[yaw0_idx[0]]) if len(yaw0_idx) else 0.0
    yaw_dev = np.degrees(np.arctan2(np.sin(yaw - yaw0), np.cos(yaw - yaw0)))
    metrics['attitude_0_30s'] = {
        'roll_rms_deg': float(np.degrees(np.sqrt(np.mean(roll[m_att30] ** 2)))),
        'pitch_rms_deg': float(np.degrees(np.sqrt(np.mean(pitch[m_att30] ** 2)))),
        'roll_peak_abs_deg': float(np.degrees(np.max(np.abs(roll[m_att30])))),
        'pitch_peak_abs_deg': float(np.degrees(np.max(np.abs(pitch[m_att30])))),
        'yaw0_deg': float(np.degrees(yaw0)),
        'yaw_max_abs_dev_deg': float(np.max(np.abs(yaw_dev[m_att30]))),
        'yaw_range_deg': float(np.degrees(yaw[m_att30].max() - yaw[m_att30].min())),
    }
    for i, (pstart, pend) in enumerate(PULSES):
        m = (t_att >= pstart) & (t_att <= pend)
        metrics['pulses'][i]['attitude'] = {
            'roll_rms_deg': float(np.degrees(np.sqrt(np.mean(roll[m] ** 2)))),
            'pitch_rms_deg': float(np.degrees(np.sqrt(np.mean(pitch[m] ** 2)))),
            'roll_peak_abs_deg': float(np.degrees(np.max(np.abs(roll[m])))),
            'pitch_peak_abs_deg': float(np.degrees(np.max(np.abs(pitch[m])))),
        }

    # acceleration INDI status.
    if indi is not None:
        t_i = run_times.data_time(indi.data, t0_boot_s)
        active = np.array(indi.data['acc_indi_active']).astype(bool)
        valid = np.array(indi.data['feedback_valid']).astype(bool)
        trans = np.array(indi.data['controller_transition_active']).astype(bool)
        src = np.array(indi.data['acceleration_source'])
        m = (t_i >= 0.0) & (t_i <= 30.0)
        recoveries = [(12.5, 20.0), (22.5, 30.0)]
        metrics['acceleration_indi'] = {
            'source': int(src[m][0]) if m.any() else None,
            'active_fraction_0_30s': float(active[m].mean()) if m.any() else None,
            'feedback_valid_fraction_0_30s': float(valid[m].mean()) if m.any() else None,
            'transition_active_fraction_0_30s': float(trans[m].mean()) if m.any() else None,
            'active_fraction_each_pulse': [
                float(active[(t_i >= s) & (t_i <= e)].mean()) for s, e in PULSES
            ],
            'feedback_valid_fraction_each_pulse': [
                float(valid[(t_i >= s) & (t_i <= e)].mean()) for s, e in PULSES
            ],
            'active_fraction_each_recovery': [
                float(active[(t_i >= s) & (t_i <= e)].mean()) for s, e in recoveries
            ],
            'feedback_valid_fraction_each_recovery': [
                float(valid[(t_i >= s) & (t_i <= e)].mean()) for s, e in recoveries
            ],
            'transition_active_fraction_each_recovery': [
                float(trans[(t_i >= s) & (t_i <= e)].mean()) for s, e in recoveries
            ],
        }

    # Inner-loop INDI activation.
    if rate_status is not None and 'rate_indi_active' in rate_status.data:
        t_r = run_times.data_time(rate_status.data, t0_boot_s)
        active = np.asarray(rate_status.data['rate_indi_active']).astype(bool)
        m = (t_r >= 0.0) & (t_r <= 30.0)
        metrics['rate_indi'] = {
            'active_fraction_0_30s': float(active[m].mean()) if m.any() else None,
            'active_fraction_each_pulse': [
                float(active[(t_r >= s) & (t_r <= e)].mean()) for s, e in PULSES
            ],
        }

    metrics['allocator'] = allocator_metrics(ulog, t0_boot_s)
    metrics['servos'] = servo_metrics(run, t0_gz_s)
    metrics['applied_wrench'] = wrench_metrics(run, ev, ulog, t0_boot_s, align)

    # Trajectory export for MATLAB. The along-force columns use PX4 NED x/vx
    # because the batch force is a fixed world-ENU +Y push.
    with open(os.path.join(run, 'trajectory.csv'), 'w') as f:
        f.write('t_rel_s,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps,v_along_force_mps,'
                'v_along_body_y_mps,d_along_pulse1_m,d_along_pulse2_m,'
                'roll_deg,pitch_deg\n')
        d1 = p_ned[:, 0] - p_ned[np.argmin(np.abs(t_pos - PULSES[0][0])), 0]
        d2 = p_ned[:, 0] - p_ned[np.argmin(np.abs(t_pos - PULSES[1][0])), 0]
        for j in range(len(t_pos)):
            f.write(f'{t_pos[j]:.6f},{p_ned[j,0]:.6f},{p_ned[j,1]:.6f},{p_ned[j,2]:.6f},'
                    f'{v_ned[j,0]:.6f},{v_ned[j,1]:.6f},{v_ned[j,2]:.6f},'
                    f'{v_ned[j,0]:.6f},{v_body[j,1]:.6f},{d1[j]:.6f},{d2[j]:.6f},'
                    f'{np.degrees(roll[idx[j]]):.4f},{np.degrees(pitch[idx[j]]):.4f}\n')

    json.dump(metrics, open(os.path.join(run, 'metrics.json'), 'w'), indent=2)

    # Overview plot.
    fig, axs = plt.subplots(5, 1, figsize=(14, 16), sharex=False)
    colors = ['tab:orange', 'tab:green']
    ax = axs[0]
    ax.plot(p_ned[:, 0], p_ned[:, 1], color='0.6', lw=1.0, label='XY trajectory')
    for (s, e), c in zip(PULSES, colors):
        m = (t_pos >= s) & (t_pos <= e)
        ax.plot(p_ned[m, 0], p_ned[m, 1], color=c, lw=1.8, label=f'pulse {s:.0f}-{e:.0f} s')
    ax.scatter([0], [0], marker='x', color='k', s=50, label='reference [0,0]')
    ax.set_ylabel('NED y [m]'); ax.set_xlabel('NED x [m]'); ax.axis('equal')
    ax.legend(loc='best', fontsize=8); ax.grid(alpha=0.3)
    ax.set_title(args.title or f'{metrics["run"]}: group {args.group}, FBY={args.force} N')

    for ax, key, ylab in [(axs[1], 'v_along_force_mps', 'NED vx [m/s] (along ENU +Y force)'),
                          (axs[2], 'd_along_pulse1_m', 'NED x displacement [m]')]:
        if key == 'v_along_force_mps':
            y = v_ned[:, 0]
        else:
            y = d1
        ax.plot(t_pos, y, color='tab:blue', lw=1.0)
        for (s, e), c in zip(PULSES, colors):
            ax.axvspan(s, e, color=c, alpha=0.18)
            bg = metrics['pulses'][PULSES.index((s, e))]['background_full_0_10s']
            ax.axhline(bg['v_along_p2p5_mps'] if key == 'v_along_force_mps' else bg['d_along_p2p5_m'],
                       color='0.5', ls='--', lw=0.8)
            ax.axhline(bg['v_along_p97p5_mps'] if key == 'v_along_force_mps' else bg['d_along_p97p5_m'],
                       color='0.5', ls='--', lw=0.8)
        ax.set_ylabel(ylab); ax.grid(alpha=0.3)

    ax = axs[3]
    ax.plot(t_att, np.degrees(roll), label='roll')
    ax.plot(t_att, np.degrees(pitch), label='pitch')
    for s, e in PULSES:
        ax.axvspan(s, e, color='tab:orange', alpha=0.12)
    ax.set_ylabel('attitude [deg]'); ax.legend(loc='best', fontsize=8); ax.grid(alpha=0.3)

    ax = axs[4]
    tw = align['header_s'] - align['t0_header_s']
    fmag = np.sqrt(align['wrench']['force_x_enu'] ** 2 +
                   align['wrench']['force_y_enu'] ** 2 +
                   align['wrench']['force_z_enu'] ** 2)
    tmag = np.sqrt(align['wrench']['torque_x_enu'] ** 2 +
                   align['wrench']['torque_y_enu'] ** 2 +
                   align['wrench']['torque_z_enu'] ** 2)
    ax.plot(tw, fmag, label='|F| actual')
    ax.plot(tw, tmag, label='|tau| actual')
    tp = ev.get('torque', {})
    if tp:
        ax.plot(tw, np.sqrt((tp['roll_amplitude_Nm'] * np.sin(2 * np.pi * tp['roll_frequency_Hz'] * tw)) ** 2 +
                            (tp['pitch_amplitude_Nm'] * np.sin(2 * np.pi * tp['pitch_frequency_Hz'] * tw)) ** 2),
                '--', color='k', lw=0.8, label='|tau| expected')
    for s, e in PULSES:
        ax.axvspan(s, e, color='tab:orange', alpha=0.12)
    ax.set_ylabel('force [N] / torque [Nm]'); ax.legend(loc='best', fontsize=8); ax.grid(alpha=0.3)
    ax.set_xlabel('time since torque start [s]')

    for ax in axs[1:]:
        ax.set_xlim(-1, 30)
        ax.axvline(10.0, color='k', ls=':', lw=0.8)
        ax.axvline(12.5, color='k', ls=':', lw=0.8)
        ax.axvline(20.0, color='k', ls=':', lw=0.8)
        ax.axvline(22.5, color='k', ls=':', lw=0.8)
    fig.tight_layout()
    fig.savefig(os.path.join(run, 'overview.png'), dpi=140)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
