#!/usr/bin/env python3
"""Summarize the SHC09 baseline-diagnosis runs.

Scans build/px4_sitl_default/hover_baseline_diagnosis and writes
diagnosis_summary.csv / diagnosis_summary.json.
"""

import argparse
import csv
import json
import os

import numpy as np
from pyulog import ULog

import run_times


def first_cross(t, err, threshold):
    idx = np.where(err > threshold)[0]
    return float(t[idx[0]]) if len(idx) else None


def sustained_start(t, sat, window=0.5, fraction=0.5):
    if not sat.any():
        return None
    for tt in np.arange(0.0, 30.0, 0.1):
        m = (t >= tt) & (t < tt + window)
        if m.any() and sat[m].mean() > fraction:
            return float(tt)
    return None


def analyse(run_dir):
    metrics_path = os.path.join(run_dir, 'metrics.json')
    events_path = os.path.join(run_dir, 'events.json')
    if not os.path.isfile(metrics_path) or not os.path.isfile(events_path):
        return None
    name = os.path.basename(run_dir)
    metrics = json.load(open(metrics_path))
    events = json.load(open(events_path))
    ulogs = [f for f in os.listdir(run_dir) if f.endswith('.ulg')]
    if not ulogs:
        return None
    ulog = ULog(os.path.join(run_dir, ulogs[0]))
    align = run_times.alignment(run_dir, events)
    t0 = align.get('t0_boot_s')
    if t0 is None:
        return None
    pos = next((d for d in ulog.data_list if d.name == 'vehicle_local_position'), None)
    att = next((d for d in ulog.data_list if d.name == 'vehicle_attitude'), None)
    sv = next((d for d in ulog.data_list if d.name == 'actuator_servos'), None)
    if pos is None or att is None or sv is None:
        return None
    t = pos.data['timestamp'] / 1e6 - t0
    m = (t >= 0.0) & (t <= 30.0)
    err = np.sqrt(pos.data['x'] ** 2 + pos.data['y'] ** 2 +
                  (pos.data['z'] + 10.0) ** 2)
    ta = att.data['timestamp'] / 1e6 - t0
    ma = (ta >= 0.0) & (ta <= 30.0)
    w, x, y, z = (att.data[f'q[{i}]'] for i in range(4))
    roll = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    ts = sv.data['timestamp'] / 1e6 - t0
    ms = (ts >= 0.0) & (ts <= 30.0)
    ctrl = np.stack([sv.data[f'control[{i}]'][ms] for i in range(6)])
    sat = np.any(np.abs(ctrl) > 0.99, axis=0)
    ts_valid = ts[ms]
    torque = events.get('torque', {})
    row = {
        'case': name,
        'group': events.get('group'),
        'torque_Nm': torque.get('roll_amplitude_Nm'),
        'pitch_torque_Nm': torque.get('pitch_amplitude_Nm'),
        'force_N': events.get('force_amplitude_N'),
        'pos_rms_m': float(np.sqrt(np.mean(err[m] ** 2))),
        'pos_peak_m': float(np.max(err[m])),
        'pos_end_30s_m': float(err[m][-1]),
        'pos_mean_last5s_m': float(err[(t >= 25) & (t <= 30)].mean()),
        'first_gt_0p5m_s': first_cross(t[m], err[m], 0.5),
        'first_gt_1m_s': first_cross(t[m], err[m], 1.0),
        'first_gt_2m_s': first_cross(t[m], err[m], 2.0),
        'first_gt_5m_s': first_cross(t[m], err[m], 5.0),
        'att_roll_peak_deg': float(np.max(np.abs(roll[ma]))),
        'att_pitch_peak_deg': float(np.max(np.abs(pitch[ma]))),
        'servo_max_deg': metrics.get('servos', {}).get('joint_actual_max_abs_deg'),
        'raw_saturated_samples': metrics.get('servos', {}).get('raw_cmd_saturated_samples'),
        'first_saturation_s': float(ts_valid[sat][0]) if sat.any() else None,
        'sustained_saturation_s': sustained_start(ts_valid, sat),
    }
    for i, pulse in enumerate(metrics.get('pulses', [])):
        q = pulse['pulse']
        row[f'pulse{i+1}_peak_v_mps'] = q.get('peak_abs_v_along_mps')
        row[f'pulse{i+1}_max_horiz_err_m'] = q.get('max_horizontal_error_m')
        row[f'pulse{i+1}_max_disp_m'] = q.get('max_abs_d_along_m')
    fp = metrics.get('applied_wrench', {}).get('force_pulses', [])
    row['force1_N'] = fp[0].get('mean_force_N') if len(fp) > 0 and fp[0].get('detected') else None
    row['force2_N'] = fp[1].get('mean_force_N') if len(fp) > 1 and fp[1].get('detected') else None
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='build/px4_sitl_default/hover_baseline_diagnosis')
    args = p.parse_args()
    rows = []
    for name in sorted(os.listdir(args.root)):
        run_dir = os.path.join(args.root, name)
        if not os.path.isdir(run_dir):
            continue
        row = analyse(run_dir)
        if row:
            rows.append(row)
    out_csv = os.path.join(args.root, 'diagnosis_summary.csv')
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(rows, open(os.path.join(args.root, 'diagnosis_summary.json'), 'w'), indent=2)
    print('wrote', out_csv, 'with', len(rows), 'runs')
    for r in rows:
        print(f"{r['case']}: M={r['torque_Nm']} F={r['force_N']} "
              f"RMS={r['pos_rms_m']:.2f} peak={r['pos_peak_m']:.2f} "
              f"end={r['pos_end_30s_m']:.2f} >5m={r['first_gt_5m_s']} "
              f"sat={r['first_saturation_s']}/{r['sustained_saturation_s']} "
              f"servo={r['servo_max_deg']:.1f}")


if __name__ == '__main__':
    main()
