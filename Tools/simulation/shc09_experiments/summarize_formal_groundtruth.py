#!/usr/bin/env python3
"""Summarize the 0.4 N formal SHC09 batch with Gazebo ground truth.

The sweep's own summary uses PX4's local-position estimate.  This script
recomputes the required metrics from ``vehicle_local_position_groundtruth``
and the actual wrench pulse windows, then writes one row per condition.
"""

import argparse
import csv
import glob
import json
import os

import analyze_force_check as afc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', required=True)
    p.add_argument('--out-csv', default=None)
    args = p.parse_args()
    root = args.data_root
    rows = []
    for level_dir in sorted(glob.glob(os.path.join(root, 'M*'))):
        if not os.path.isdir(level_dir):
            continue
        for group in 'ABCD':
            run_dirs = sorted(glob.glob(os.path.join(level_dir, group, 'run*')))
            for run_dir in run_dirs:
                out = os.path.join(run_dir, 'groundtruth_metrics.json')
                r = afc.analyse_run(run_dir, source='formal_F040', out_path=out)
                gt = r.get('groundtruth') or {}
                c = gt.get('combined') or {}
                w = gt.get('window_30s') or {}
                pulses = gt.get('pulses') or []
                p1 = pulses[0] if len(pulses) > 0 and pulses[0] else {}
                p2 = pulses[1] if len(pulses) > 1 and pulses[1] else {}
                sv = r.get('servos') or {}
                wm = r.get('wrench') or {}
                fits = wm.get('torque_sine_fit') or {}
                pc_path = os.path.join(run_dir, 'parameter_check.json')
                pc = json.load(open(pc_path)) if os.path.isfile(pc_path) else {}
                ti = (pc.get('allocator') or {}).get('torque_instance') or {}
                fp = wm.get('force_pulses') or []
                rows.append({
                    'case': r.get('case'),
                    'level_Nm': r.get('torque_Nm'),
                    'group': r.get('group'),
                    'status': r.get('status'),
                    'reason': r.get('reason'),
                    'h_rms_30s_m': w.get('horizontal_pos_rms_m'),
                    'h_peak_30s_m': w.get('horizontal_pos_peak_m'),
                    'p1_along_x_rms_m': p1.get('along_pos_rms_m'),
                    'p2_along_x_rms_m': p2.get('along_pos_rms_m'),
                    'combined_along_x_rms_m': c.get('along_pos_rms_m'),
                    'combined_along_x_peak_m': c.get('along_pos_peak_abs_m'),
                    'servo_actual_peak_deg': sv.get('actual_peak_abs_deg'),
                    'servo_raw_peak_deg': sv.get('raw_cmd_peak_abs_deg'),
                    'servo_sat_fraction': sv.get('raw_cmd_sat_fraction'),
                    'pca_rho_min': ti.get('solver_rho_min_valid'),
                    'pca_fallback_fraction': ti.get('fallback_fraction_0_30s'),
                    'pca_scaled_fraction': ti.get('valid_scaled_fraction'),
                    'data_span_s': r.get('data_span_s'),
                    'landed': (r.get('landing') or {}).get('ok'),
                    'torque_roll_amp_Nm': (fits.get('roll') or {}).get('amplitude'),
                    'torque_pitch_amp_Nm': (fits.get('pitch') or {}).get('amplitude'),
                    'force1_N': fp[0].get('mean_force_N') if len(fp) > 0 else None,
                    'force2_N': fp[1].get('mean_force_N') if len(fp) > 1 else None,
                })
    out_csv = args.out_csv or os.path.join(root, 'formal_F040_16.csv')
    with open(out_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json.dump(rows, open(os.path.join(root, 'formal_F040_16.json'), 'w'), indent=2)
    print(f'runs: {len(rows)}; valid: {sum(1 for r in rows if r["status"] == "valid")}')
    for r in rows:
        print(f'{r["case"]}: hRMS={r["h_rms_30s_m"]} hPeak={r["h_peak_30s_m"]} '
              f'xRMS(p1/p2/comb)={r["p1_along_x_rms_m"]}/{r["p2_along_x_rms_m"]}/'
              f'{r["combined_along_x_rms_m"]} servo={r["servo_actual_peak_deg"]} '
              f'sat={r["servo_sat_fraction"]} rho={r["pca_rho_min"]} '
              f'fb={r["pca_fallback_fraction"]}')
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
