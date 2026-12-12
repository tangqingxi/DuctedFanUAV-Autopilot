#!/usr/bin/env python3
"""Ground-truth analysis for the SHC09 outer-loop INDI force-amplitude check.

The primary metrics use Gazebo ``vehicle_local_position_groundtruth``.  PX4's
estimated ``vehicle_local_position`` is reported separately and labelled.

Pulse windows are taken from the actual Gazebo wrench force edges, not from the
nominal schedule, so the ULog samples are aligned to the force actually applied.
"""

import argparse
import glob
import json
import os

import numpy as np
from pyulog import ULog

import run_times
import verify_formal_runs as vfr

PULSES = run_times.NOMINAL_PULSES


def dataset(ulog, name, multi_id=0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == multi_id:
            return d
    return None


def window_metrics(t, x, y, vx, start, end, x_onset=None):
    m = (t >= start) & (t <= end)
    if not m.any():
        return None
    xx = x[m]
    yy = y[m]
    vv = vx[m]
    out = {
        'samples': int(m.sum()),
        't_start_s': float(start),
        't_end_s': float(end),
        'along_pos_rms_m': float(np.sqrt(np.mean(xx ** 2))),
        'along_pos_peak_abs_m': float(np.max(np.abs(xx))),
        'along_pos_mean_m': float(np.mean(xx)),
        'along_vel_rms_mps': float(np.sqrt(np.mean(vv ** 2))),
        'along_vel_peak_abs_mps': float(np.max(np.abs(vv))),
        'horizontal_pos_rms_m': float(np.sqrt(np.mean(xx ** 2 + yy ** 2))),
        'horizontal_pos_peak_m': float(np.max(np.sqrt(xx ** 2 + yy ** 2))),
    }
    if x_onset is not None:
        rel = xx - x_onset
        out['along_pos_from_onset_rms_m'] = float(np.sqrt(np.mean(rel ** 2)))
        out['along_pos_from_onset_peak_abs_m'] = float(np.max(np.abs(rel)))
    return out


def groundtruth_metrics(d, t0, windows, source='vehicle_local_position_groundtruth'):
    data = d.data
    t = data['timestamp'] / 1e6 - t0
    x = np.asarray(data['x'], dtype=float)
    y = np.asarray(data['y'], dtype=float)
    vx = np.asarray(data['vx'], dtype=float)
    out = {'pulses': [], 'source': source}
    for i, (start, end) in enumerate(windows):
        m = t >= start
        onset = float(x[m][0]) if m.any() else 0.0
        out['pulses'].append(window_metrics(t, x, y, vx, start, end, onset))
    # Combined pulse windows: concatenate the two disjoint windows.
    if len(windows) >= 2:
        m = ((t >= windows[0][0]) & (t <= windows[0][1])) | \
            ((t >= windows[1][0]) & (t <= windows[1][1]))
        if m.any():
            xx = x[m]
            yy = y[m]
            vv = vx[m]
            onset1 = float(x[t >= windows[0][0]][0])
            onset2 = float(x[t >= windows[1][0]][0])
            rel = np.concatenate([x[(t >= windows[0][0]) & (t <= windows[0][1])] - onset1,
                                  x[(t >= windows[1][0]) & (t <= windows[1][1])] - onset2])
            out['combined'] = {
                'samples': int(m.sum()),
                'along_pos_rms_m': float(np.sqrt(np.mean(xx ** 2))),
                'along_pos_peak_abs_m': float(np.max(np.abs(xx))),
                'along_pos_mean_m': float(np.mean(xx)),
                'along_vel_rms_mps': float(np.sqrt(np.mean(vv ** 2))),
                'along_vel_peak_abs_mps': float(np.max(np.abs(vv))),
                'horizontal_pos_rms_m': float(np.sqrt(np.mean(xx ** 2 + yy ** 2))),
                'horizontal_pos_peak_m': float(np.max(np.sqrt(xx ** 2 + yy ** 2))),
                'along_pos_from_onset_rms_m': float(np.sqrt(np.mean(rel ** 2))),
                'along_pos_from_onset_peak_abs_m': float(np.max(np.abs(rel))),
            }
    m30 = (t >= 0.0) & (t <= 30.0)
    if m30.any():
        out['window_30s'] = {
            'samples': int(m30.sum()),
            'horizontal_pos_rms_m': float(
                np.sqrt(np.mean(x[m30] ** 2 + y[m30] ** 2))),
            'horizontal_pos_peak_m': float(
                np.max(np.sqrt(x[m30] ** 2 + y[m30] ** 2))),
            'along_pos_rms_m': float(np.sqrt(np.mean(x[m30] ** 2))),
            'along_pos_peak_abs_m': float(np.max(np.abs(x[m30]))),
        }
    return out


def servo_metrics(run_dir, t0_gz):
    path = os.path.join(run_dir, 'servo.csv')
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return {}
    s = np.genfromtxt(path, delimiter=',', names=True)
    if s.ndim == 0:
        s = s.reshape(1)
    t = np.asarray(s['sim_time_s'], dtype=float) - t0_gz
    m = (t >= 0.0) & (t <= 30.0)
    if not m.any():
        return {}
    raw = np.array([s[f'raw_{i}_deg'][m] for i in range(1, 7)])
    act = np.array([s[f'actual_{i}_deg'][m] for i in range(1, 7)])
    sat = np.abs(raw) > 39.5
    return {
        'samples': int(m.sum()),
        'raw_cmd_peak_abs_deg': float(np.max(np.abs(raw))),
        'actual_peak_abs_deg': float(np.max(np.abs(act))),
        'raw_cmd_sat_samples': int(np.sum(sat)),
        'raw_cmd_sat_fraction': float(np.mean(np.any(sat, axis=0))),
    }


def wrench_metrics(run_dir, ulog, align, ev, force_amp, torque_amp, freqs):
    wrench = align['wrench']
    header = align['header_s']
    out = {}
    if wrench is None or len(wrench) == 0:
        return {'issues': ['missing wrench']}
    t = header - header[0]
    force = np.stack([wrench['force_x_enu'], wrench['force_y_enu'],
                      wrench['force_z_enu']], axis=-1).astype(float)
    fmag = np.linalg.norm(force, axis=1)
    out['force_pulses'] = run_times.detect_force_pulses(wrench, header, force_amp)
    out['force_before_first_pulse_max_N'] = float(np.max(fmag[(t >= 0) & (t < 9.5)]))
    out['force_between_pulses_max_N'] = float(np.max(fmag[(t > 13.5) & (t < 19.0)]))
    out['force_after_second_pulse_max_N'] = float(np.max(fmag[t > 23.5]))
    off = ((t >= 0) & (t <= 30) &
           ~(((t >= 9.9) & (t <= 12.6)) | ((t >= 19.9) & (t <= 22.6))))
    out['force_off_pulse_max_N'] = float(np.max(fmag[off])) if off.any() else None
    for p in out['force_pulses']:
        if not p.get('detected'):
            continue
        m = (t >= p['t_on_s']) & (t <= p['t_off_s'])
        mean_enu = np.mean(force[m], axis=0)
        expected = np.array([0.0, float(force_amp), 0.0])
        p['force_enu_mean_N'] = [float(v) for v in mean_enu]
        p['force_enu_min_N'] = [float(v) for v in np.min(force[m], axis=0)]
        p['force_enu_max_N'] = [float(v) for v in np.max(force[m], axis=0)]
        p['force_enu_error_N'] = float(np.linalg.norm(mean_enu - expected))
    # Body torque fit.
    att = dataset(ulog, 'vehicle_attitude')
    if att is not None:
        torque_frd, _ = run_times._body_frame_wrench(
            wrench, header + (align['t0_boot_s'] - header[0]), att.data)
        win = (t >= 0) & (t <= 30)
        fits = {}
        for axis, key, fkey in ((0, 'roll', 'roll_frequency_Hz'),
                                (1, 'pitch', 'pitch_frequency_Hz')):
            fits[key] = run_times.sine_fit(t[win], torque_frd[win, axis],
                                           freqs.get(fkey, 0.0))
            fits[f'{key}_frequency_estimate'] = run_times.estimate_frequency(
                t[win], torque_frd[win, axis],
                0.10 if axis == 0 else 0.25,
                0.35 if axis == 0 else 0.55)
        fits['yaw'] = run_times.sine_fit(t[win], torque_frd[win, 2], 0.0)
        out['torque_sine_fit'] = fits
        out['torque_body_max_abs_Nm'] = [float(v) for v in
                                         np.max(np.abs(torque_frd[win]), axis=0)]
    issues = []
    if sum(1 for p in out['force_pulses'] if p.get('detected')) != 2:
        issues.append('missing force pulse')
    for p in out['force_pulses']:
        if not p.get('detected'):
            continue
        if abs(p['edge_error_on_s']) > 0.12 or abs(p['edge_error_off_s']) > 0.12:
            issues.append('pulse edge')
        if abs(p['mean_force_N'] - force_amp) > 0.02:
            issues.append('pulse amplitude')
        if p.get('force_enu_error_N', 0.0) > 0.02:
            issues.append('ENU force components')
    if out['force_off_pulse_max_N'] is not None and out['force_off_pulse_max_N'] > 0.02:
        issues.append('force off-pulse')
    fits = out.get('torque_sine_fit', {})
    for key, expected in (('roll', torque_amp), ('pitch', torque_amp)):
        amp = (fits.get(key) or {}).get('amplitude')
        if amp is None or abs(amp - expected) > 0.03:
            issues.append(f'{key} torque amplitude')
    for key, expected in (('roll', freqs.get('roll_frequency_Hz')),
                          ('pitch', freqs.get('pitch_frequency_Hz'))):
        est = (fits.get(f'{key}_frequency_estimate') or {}).get('frequency_Hz')
        if expected is not None and (est is None or abs(est - expected) > 0.01):
            issues.append(f'{key} torque frequency')
    out['issues'] = issues
    return out


def active_metrics(ulog, t0):
    out = {}
    rs = dataset(ulog, 'rate_ctrl_status')
    if rs is not None and 'rate_indi_active' in rs.data:
        t = rs.data['timestamp'] / 1e6 - t0
        m = (t >= 0) & (t <= 30)
        out['rate_indi_active_fraction'] = float(
            np.asarray(rs.data['rate_indi_active'], dtype=bool)[m].mean()) if m.any() else None
    ai = dataset(ulog, 'acceleration_indi_status')
    if ai is not None:
        t = ai.data['timestamp'] / 1e6 - t0
        m = (t >= 0) & (t <= 30)
        out['acc_indi_active_fraction'] = float(
            np.asarray(ai.data['acc_indi_active'], dtype=bool)[m].mean()) if m.any() else None
        out['acc_indi_feedback_valid_fraction'] = float(
            np.asarray(ai.data['feedback_valid'], dtype=bool)[m].mean()) if m.any() else None
    return out


def landing_ok(ulog, t0):
    land = dataset(ulog, 'vehicle_land_detected')
    landed = bool(np.asarray(land.data['landed'])[-1]) if land is not None and len(land.data.get('landed', [])) else None
    pos = dataset(ulog, 'vehicle_local_position')
    final_z = float(np.asarray(pos.data['z'])[-1]) if pos is not None else None
    return bool(landed) or (final_z is not None and final_z > -0.45), landed, final_z


def analyse_run(run_dir, source='new', out_path=None):
    ulogs = glob.glob(os.path.join(run_dir, '*.ulg'))
    if not ulogs:
        return {'run': run_dir, 'status': 'technical_failure',
                'reason': 'missing ULog'}
    ulog = ULog(ulogs[0])
    ev = run_times.load_events(run_dir)
    align = run_times.alignment(run_dir, ev)
    if align['t0_boot_s'] is None:
        return {'run': run_dir, 'status': 'technical_failure',
                'reason': 'missing wrench'}
    t0 = align['t0_boot_s']
    params = {}
    p = os.path.join(run_dir, 'params.json')
    if os.path.isfile(p):
        params = json.load(open(p))
    group = params.get('group') or ev.get('group')
    level = params.get('level_Nm') or ev.get('torque', {}).get('roll_amplitude_Nm')
    force_amp = params.get('force_amplitude_N') or ev.get('force_amplitude_N')
    case = params.get('case') or os.path.basename(run_dir)
    result = {
        'case': case, 'run_dir': os.path.abspath(run_dir), 'source': source,
        'group': group, 'torque_Nm': level, 'force_N': force_amp,
        'alignment': {k: align[k] for k in
                      ('t0_gz_s', 't0_header_s', 't0_boot_s', 'boot_offset_s',
                       'boot_offset_spread_s', 'boot_offset_anchors')},
        'topics': {}, 'missing_topics': [], 'issues': [],
    }
    # Topics, parameters and gains.
    topics, missing = vfr.check_topics(ulog)
    result['topics'] = {k: v['rate_hz'] for k, v in topics.items()}
    result['missing_topics'] = missing
    if missing:
        result['issues'].append('missing topics: ' + ', '.join(missing))
    common_actual = {k: vfr.final_param(ulog, k) for k in vfr.COMMON_EXPECTED}
    common_bad = {k: {'expected': v, 'actual': common_actual[k]}
                  for k, v in vfr.COMMON_EXPECTED.items()
                  if not vfr.near(common_actual[k], v, 1e-4)}
    result['common_parameters'] = common_actual
    result['common_parameters_bad'] = common_bad
    if common_bad:
        result['issues'].append('common params: ' + ', '.join(common_bad))
    expected = vfr.EXPECTED_GROUP.get(group, {})
    got_group = {k: vfr.final_param(ulog, k) for k in vfr.GROUP_KEYS}
    result['group_parameters'] = got_group
    if not all(vfr.near(got_group[k], expected.get(k), 1e-6) for k in vfr.GROUP_KEYS):
        result['issues'].append('group params')
    # Torque normalization scale and effective gains.
    av = dataset(ulog, 'allocation_value')
    scale = None
    if av is not None:
        t_av = av.data['timestamp'] / 1e6 - t0
        m_av = (t_av >= 0) & (t_av <= 30)
        sc = np.stack([np.asarray(av.data[f'torque_setpoint_scale[{i}]'], dtype=float)[m_av]
                       for i in range(3)], axis=-1)
        if len(sc):
            scale = [float(v) for v in np.mean(sc, axis=0)]
    result['torque_setpoint_scale'] = scale
    if scale is not None:
        gains = vfr.effective_gains(
            ulog, {'allocator': {'torque_setpoint_scale': {'mean': scale}}})
        result['gains'] = gains
        if not (gains['pid_matches_target'] and gains['indi_matches_pid']):
            result['issues'].append('effective gains')
    else:
        result['issues'].append('missing torque scale')
    active = active_metrics(ulog, t0)
    result['active'] = active
    expected_inner = 0.0 if group == 'A' else 1.0
    expected_outer = 1.0 if group in ('C', 'D') else 0.0
    if active.get('rate_indi_active_fraction') is None or \
            abs(active['rate_indi_active_fraction'] - expected_inner) > 0.01:
        result['issues'].append('inner INDI active')
    if active.get('acc_indi_active_fraction') is None or \
            abs(active['acc_indi_active_fraction'] - expected_outer) > 0.01:
        result['issues'].append('outer INDI active')
    # Allocator torque instance.
    st = dataset(ulog, 'control_allocator_status', 1)
    result['torque_allocator_method'] = int(np.asarray(st.data['allocation_method'])[0]) if st is not None else None
    expected_method = 6 if group == 'D' else 3
    if result['torque_allocator_method'] != expected_method:
        result['issues'].append('allocator method')
    # Wrench verification and actual pulse windows.
    freqs = ev.get('torque', {})
    wm = wrench_metrics(run_dir, ulog, align, ev, force_amp, level, freqs)
    result['wrench'] = wm
    result['issues'].extend(wm.get('issues', []))
    windows = []
    for i, p in enumerate(wm.get('force_pulses', [])):
        if p.get('detected'):
            windows.append((p['t_on_s'], p['t_off_s']))
        else:
            windows.append(PULSES[i])
    result['actual_pulse_windows_s'] = windows
    # Ground truth primary and PX4 estimate secondary.
    gt = dataset(ulog, 'vehicle_local_position_groundtruth')
    if gt is not None:
        result['groundtruth'] = groundtruth_metrics(gt, t0, windows)
    else:
        result['issues'].append('missing groundtruth')
    est = dataset(ulog, 'vehicle_local_position')
    if est is not None:
        result['px4_estimate'] = groundtruth_metrics(est, t0, windows, source='vehicle_local_position')
    result['servos'] = servo_metrics(run_dir, align['t0_gz_s'])
    ok, landed, final_z = landing_ok(ulog, t0)
    result['landing'] = {'ok': ok, 'landed_ulog': landed, 'final_z_m': final_z}
    if not ok:
        result['issues'].append('not landed')
    # Early termination check.
    t_pos = est.data['timestamp'] / 1e6 - t0 if est is not None else np.array([])
    result['data_span_s'] = float(np.max(t_pos)) if len(t_pos) else None
    if len(t_pos) and np.max(t_pos) < 28.0:
        result['issues'].append('early termination')
    result['status'] = 'valid' if not result['issues'] else 'technical_failure'
    result['reason'] = '; '.join(result['issues'])
    if out_path is None:
        out_path = os.path.join(run_dir, 'force_check_metrics.json')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--source', default='new')
    p.add_argument('--out', default=None)
    args = p.parse_args()
    r = analyse_run(args.run, args.source, args.out)
    print(json.dumps({
        'case': r.get('case'), 'group': r.get('group'),
        'torque_Nm': r.get('torque_Nm'), 'force_N': r.get('force_N'),
        'status': r.get('status'), 'reason': r.get('reason'),
    }, indent=2))


if __name__ == '__main__':
    main()
