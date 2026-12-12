#!/usr/bin/env python3
"""Summarize the formal SHC09 experiment-1 sweep.

Outputs under the data root:
  summary_16.csv    one row per level/group condition (the 16 formal runs)
  runs.csv          alias of summary_16.csv for backwards compatibility
  group_deltas.csv  A->B, B->C and C->D changes for every level
  d_pca.csv         D-group PCA rho / scaling / fallback summary
  summary.json      machine-readable copy

Only valid runs receive the full 30 s metrics.  A run that lost the position
hold and ended early keeps its ULog and data span, but its complete-window
metrics are reported as missing.
"""

import argparse
import csv
import json
import os
import statistics

GROUPS = ['A', 'B', 'C', 'D']


def fnum(x):
    return float(x) if x is not None and x != '' else None


def mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def load_runs(root):
    verification = {}
    vpath = os.path.join(root, 'verification.json')
    if os.path.isfile(vpath):
        for r in json.load(open(vpath)):
            verification[r['case']] = r
    runs = []
    for tag in sorted(os.listdir(root)):
        if not tag.startswith('M') or not os.path.isdir(os.path.join(root, tag)):
            continue
        level_dir = os.path.join(root, tag)
        for group in GROUPS:
            group_dir = os.path.join(level_dir, group)
            if not os.path.isdir(group_dir):
                continue
            for run_name in sorted(os.listdir(group_dir)):
                run_dir = os.path.join(group_dir, run_name)
                if not os.path.isdir(run_dir):
                    continue
                metrics_path = os.path.join(run_dir, 'metrics.json')
                params_path = os.path.join(run_dir, 'params.json')
                if not os.path.isfile(metrics_path) or not os.path.isfile(params_path):
                    continue
                metrics = json.load(open(metrics_path))
                params = json.load(open(params_path))
                vr = verification.get(params['case'], {})
                status = vr.get('status', 'unknown')
                pe = metrics.get('position_error_0_30s', {})
                at = metrics.get('attitude_0_30s', {})
                sv = metrics.get('servos', {})
                ai = metrics.get('acceleration_indi', {})
                ri = metrics.get('rate_indi', {})
                aw = metrics.get('applied_wrench', {})
                alloc = metrics.get('allocator', {})
                torque_inst = alloc.get('torque_instance') or {}
                pulses = metrics.get('pulses', [])
                p1 = pulses[0]['pulse'] if len(pulses) > 0 else {}
                p2 = pulses[1]['pulse'] if len(pulses) > 1 else {}
                fp = aw.get('force_pulses', [])

                def valid_metric(value):
                    return value if status == 'valid' else None

                row = {
                    'case': params['case'],
                    'level_Nm': float(params['level_Nm']),
                    'tag': tag,
                    'group': group,
                    'run': int(params['run']),
                    'status': status,
                    'status_reason': vr.get('reason', ''),
                    'data_span_s': vr.get('data_span_s'),
                    'pos_rms_m': valid_metric(pe.get('rms_m')),
                    'pos_peak_m': valid_metric(pe.get('peak_m')),
                    'horizontal_rms_m': valid_metric(pe.get('horizontal_rms_m')),
                    'horizontal_peak_m': valid_metric(pe.get('horizontal_peak_m')),
                    'alt_max_err_m': valid_metric(pe.get('altitude_max_abs_error_m')),
                    'pos_end_30s_m': valid_metric(pe.get('end_30s_m')),
                    'yaw_max_dev_deg': valid_metric(at.get('yaw_max_abs_dev_deg')),
                    'roll_rms_deg': valid_metric(at.get('roll_rms_deg')),
                    'pitch_rms_deg': valid_metric(at.get('pitch_rms_deg')),
                    'att_peak_deg': valid_metric(max(at.get('roll_peak_abs_deg') or 0.0,
                                                     at.get('pitch_peak_abs_deg') or 0.0)),
                    'servo_max_deg': valid_metric(sv.get('joint_actual_max_abs_deg')),
                    'servo_raw_max_deg': valid_metric(sv.get('raw_cmd_max_abs_deg')),
                    'servo_sat_fraction': valid_metric(sv.get('raw_cmd_saturated_fraction')),
                    'servo_sat_samples': valid_metric(sv.get('raw_cmd_saturated_samples')),
                    'inner_indi_active': valid_metric(ri.get('active_fraction_0_30s')),
                    'outer_indi_active': valid_metric(ai.get('active_fraction_0_30s')),
                    'outer_indi_valid': valid_metric(ai.get('feedback_valid_fraction_0_30s')),
                    'pulse1_peak_vx_mps': valid_metric(p1.get('peak_abs_v_along_mps')),
                    'pulse1_max_x_error_m': valid_metric(p1.get('max_ned_x_error_m')),
                    'pulse1_disp_x_m': valid_metric(p1.get('max_abs_d_along_m')),
                    'pulse1_max_horiz_err_m': valid_metric(p1.get('max_horizontal_error_m')),
                    'pulse1_recovery_s': valid_metric(p1.get('recovery_v_along_s')),
                    'pulse2_peak_vx_mps': valid_metric(p2.get('peak_abs_v_along_mps')),
                    'pulse2_max_x_error_m': valid_metric(p2.get('max_ned_x_error_m')),
                    'pulse2_disp_x_m': valid_metric(p2.get('max_abs_d_along_m')),
                    'pulse2_max_horiz_err_m': valid_metric(p2.get('max_horizontal_error_m')),
                    'pulse2_recovery_s': valid_metric(p2.get('recovery_v_along_s')),
                    'pca_rho_min': valid_metric(torque_inst.get('solver_rho_min_valid')),
                    'pca_scaled_fraction': valid_metric(torque_inst.get('valid_scaled_fraction')),
                    'pca_valid_samples': valid_metric(torque_inst.get('valid_samples_0_30s')),
                    'fallback_fraction': valid_metric(torque_inst.get('fallback_fraction_0_30s')),
                    'force1_N': fp[0].get('mean_force_N') if len(fp) > 0 and fp[0].get('detected') else None,
                    'force2_N': fp[1].get('mean_force_N') if len(fp) > 1 and fp[1].get('detected') else None,
                    'torque_scale': vr.get('torque_scale'),
                    'pid_effective': vr.get('pid_effective'),
                    'indi_effective': vr.get('indi_effective'),
                    'gain_rel_diff': vr.get('gain_rel_diff'),
                    'torque_start_boot_s': metrics.get('torque_start_boot_s'),
                    'boot_offset_s': (metrics.get('alignment') or {}).get('boot_offset_s'),
                }
                runs.append(row)
    return runs


def deltas_for_level(rows):
    out = []
    by_group = {r['group']: r for r in rows}
    for a, b in (('A', 'B'), ('B', 'C'), ('C', 'D')):
        if a not in by_group or b not in by_group:
            continue
        ra, rb = by_group[a], by_group[b]

        def delta(key):
            va, vb = ra.get(key), rb.get(key)
            return (vb - va) if va is not None and vb is not None else None

        def ratio(key):
            va, vb = ra.get(key), rb.get(key)
            return (vb / va) if va not in (None, 0.0) and vb is not None else None

        out.append({
            'level_Nm': ra['level_Nm'],
            'transition': f'{a}->{b}',
            'from_status': ra['status'], 'to_status': rb['status'],
            'pos_rms_delta_m': delta('pos_rms_m'),
            'pos_peak_delta_m': delta('pos_peak_m'),
            'horizontal_rms_delta_m': delta('horizontal_rms_m'),
            'horizontal_peak_delta_m': delta('horizontal_peak_m'),
            'att_peak_delta_deg': delta('att_peak_deg'),
            'servo_max_delta_deg': delta('servo_max_deg'),
            'servo_sat_fraction_delta': delta('servo_sat_fraction'),
            'pulse1_peak_vx_delta_mps': delta('pulse1_peak_vx_mps'),
            'pulse1_max_x_error_delta_m': delta('pulse1_max_x_error_m'),
            'pulse2_peak_vx_delta_mps': delta('pulse2_peak_vx_mps'),
            'pulse2_max_x_error_delta_m': delta('pulse2_max_x_error_m'),
            'pos_rms_ratio': ratio('pos_rms_m'),
            'horizontal_rms_ratio': ratio('horizontal_rms_m'),
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    args = p.parse_args()
    root = args.data_root
    runs = load_runs(root)

    fieldnames = list(runs[0].keys()) if runs else []
    for name in ('summary_16.csv', 'runs.csv'):
        path = os.path.join(root, name)
        with open(path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if runs:
                writer.writeheader()
                writer.writerows(runs)

    deltas = []
    for tag in sorted(set(r['tag'] for r in runs)):
        deltas.extend(deltas_for_level([r for r in runs if r['tag'] == tag]))
    if deltas:
        with open(os.path.join(root, 'group_deltas.csv'), 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(deltas[0].keys()))
            writer.writeheader()
            writer.writerows(deltas)

    d_rows = [r for r in runs if r['group'] == 'D']
    if d_rows:
        with open(os.path.join(root, 'd_pca.csv'), 'w', newline='') as f:
            keys = ['case', 'level_Nm', 'status', 'pca_rho_min',
                    'pca_scaled_fraction', 'pca_valid_samples',
                    'fallback_fraction', 'servo_sat_fraction']
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in d_rows:
                writer.writerow({k: r.get(k) for k in keys})

    summary = {
        'runs': len(runs),
        'levels': sorted(set(r['tag'] for r in runs)),
        'counts': {s: sum(1 for r in runs if r['status'] == s)
                   for s in ('valid', 'unstable', 'technical_failure', 'unknown')},
        'conditions': runs,
        'deltas': deltas,
        'd_pca': d_rows,
    }
    json.dump(summary, open(os.path.join(root, 'summary.json'), 'w'), indent=2)
    print(json.dumps({
        'runs': len(runs),
        'counts': summary['counts'],
        'representative_condition_count': len(runs),
    }, indent=2))
    for d in deltas:
        print(f"M{int(round(d['level_Nm'] * 100)):03d} {d['transition']}: "
              f"dRMS={d['pos_rms_delta_m']} dServo={d['servo_max_delta_deg']} "
              f"dP1vx={d['pulse1_peak_vx_delta_mps']}")


if __name__ == '__main__':
    main()
