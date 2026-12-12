#!/usr/bin/env python3
"""PX4-primary summary for the 16-condition formal feedback batch.

The 30 s horizontal metrics and the two-pulse along-force metrics come from
``vehicle_local_position``.  Gazebo ground truth is kept in adjacent columns
as a cross-check.  D-group PCA rho/fallback comes from parameter_check.json.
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
            for run_dir in sorted(glob.glob(os.path.join(level_dir, group, 'run*'))):
                r = afc.analyse_run(run_dir, source='formal_16',
                                    out_path=os.path.join(run_dir, 'force_check_metrics.json'))
                px = r.get('px4_estimate') or {}
                gt = r.get('groundtruth') or {}
                pw = px.get('window_30s') or {}
                pc = px.get('combined') or {}
                pp = px.get('pulses') or []
                gw = gt.get('window_30s') or {}
                gc = gt.get('combined') or {}
                gp = gt.get('pulses') or []
                sv = r.get('servos') or {}
                pc_path = os.path.join(run_dir, 'parameter_check.json')
                pcj = json.load(open(pc_path)) if os.path.isfile(pc_path) else {}
                ti = (pcj.get('allocator') or {}).get('torque_instance') or {}
                rows.append({
                    'case': r.get('case'),
                    'level_Nm': r.get('torque_Nm'),
                    'group': r.get('group'),
                    'status': r.get('status'),
                    'reason': r.get('reason'),
                    'px4_h_rms_30s_m': pw.get('horizontal_pos_rms_m'),
                    'px4_h_peak_30s_m': pw.get('horizontal_pos_peak_m'),
                    'px4_p1_along_rms_m': pp[0].get('along_pos_rms_m') if len(pp) > 0 else None,
                    'px4_p2_along_rms_m': pp[1].get('along_pos_rms_m') if len(pp) > 1 else None,
                    'px4_combined_along_rms_m': pc.get('along_pos_rms_m'),
                    'gt_h_rms_30s_m': gw.get('horizontal_pos_rms_m'),
                    'gt_h_peak_30s_m': gw.get('horizontal_pos_peak_m'),
                    'gt_p1_along_rms_m': gp[0].get('along_pos_rms_m') if len(gp) > 0 else None,
                    'gt_p2_along_rms_m': gp[1].get('along_pos_rms_m') if len(gp) > 1 else None,
                    'gt_combined_along_rms_m': gc.get('along_pos_rms_m'),
                    'servo_actual_peak_deg': sv.get('actual_peak_abs_deg'),
                    'servo_sat_fraction': sv.get('raw_cmd_sat_fraction'),
                    'd_rho_min': ti.get('solver_rho_min_valid') if group == 'D' else None,
                    'd_fallback_fraction': ti.get('fallback_fraction_0_30s') if group == 'D' else None,
                    'd_scaled_fraction': ti.get('valid_scaled_fraction') if group == 'D' else None,
                    'data_span_s': r.get('data_span_s'),
                    'landed': (r.get('landing') or {}).get('ok'),
                })
    out_csv = args.out_csv or os.path.join(root, 'formal_16_px4.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json.dump(rows, open(os.path.join(root, 'formal_16_px4.json'), 'w'), indent=2)
    print(f'runs {len(rows)}; valid {sum(1 for r in rows if r["status"] == "valid")}')
    for r in rows:
        print(f'{r["case"]}: px4 hRMS={r["px4_h_rms_30s_m"]} hPeak={r["px4_h_peak_30s_m"]} '
              f'xRMS p1/p2/comb={r["px4_p1_along_rms_m"]}/{r["px4_p2_along_rms_m"]}/'
              f'{r["px4_combined_along_rms_m"]} sat={r["servo_sat_fraction"]} '
              f'rho={r["d_rho_min"]} fb={r["d_fallback_fraction"]}')
    print('wrote', out_csv)


if __name__ == '__main__':
    main()
