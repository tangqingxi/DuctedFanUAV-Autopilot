#!/usr/bin/env python3
"""Acceptance metrics for the experiment-2 16-degree servo-bias runs.

The 8 s window starts at the first +45 deg yaw command in the ULog
(``vehicle_attitude_setpoint``).  Torque residual = requested physical torque
minus the allocator's reconstructed torque.  PCA rho/fallback are read from
``control_allocator_diagnostics`` instance 1.
"""

import argparse
import glob
import json
import os

import numpy as np
from pyulog import ULog


PARAM_EXPECTED = {
    'CA_SV_CS_LIM': 0.6,
    'MC_INDI_RATE_EN': 1,
    'MPC_INDI_ACC_EN': 1,
    'MC_INDI_R_P': 8.070,
    'MC_INDI_P_P': 8.107,
    'MC_INDI_Y_P': 17.305,
    'MC_ROLL_P': 3.0, 'MC_PITCH_P': 3.0, 'MC_YAW_P': 2.5,
    'MC_J_X': 0.0438, 'MC_J_Y': 0.0436, 'MC_J_Z': 0.005006,
    'CA_FORCE_CUTOFF': 8.0, 'MPC_INDI_A_LP': 8.0, 'CA_TORQ_CUTOFF': 16.0,
    'IMU_GYRO_CUTOFF': 100.0, 'IMU_DGYRO_CUTOFF': 16.0,
    'MC_INDI_T_DLY': 0.006, 'MPC_INDI_F_DLY': 0.035,
    'MPC_INDI_A_SRC': 1, 'MPC_INDI_F_SRC': 1,
    'MPC_XY_VEL_P_ACC': 1.8, 'MPC_Z_VEL_P_ACC': 4.0,
    'SIM_GZ_DIST_EN': 0,
}


def yaw_of(ds, prefix='q'):
    q = np.array([ds.data[f'{prefix}[{i}]'] for i in range(4)])
    return np.degrees(np.unwrap(np.arctan2(
        2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))))


def ds_of(ulog, name, mid=0):
    for d in ulog.data_list:
        if d.name == name and d.multi_id == mid:
            return d
    raise KeyError(f'{name}[{mid}]')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    p.add_argument('--out', default=None)
    args = p.parse_args()
    run = args.run
    out_path = args.out or os.path.join(run, 'metrics_final.json')
    ulog = ULog(glob.glob(os.path.join(run, '*.ulg'))[0])
    ev = json.load(open(os.path.join(run, 'events.json')))
    csv = np.genfromtxt(os.path.join(run, 'servo.csv'), delimiter=',', names=True)

    # First +45 deg command in the ULog, not the wall-clock wave start.
    sp = ds_of(ulog, 'vehicle_attitude_setpoint')
    t_sp = sp.data['timestamp'] / 1e6
    y_sp = yaw_of(sp, 'q_d')
    y0 = ev['yaw0_deg']
    cand = np.where((t_sp >= ev['wave_boot_ms'] / 1000.0 - 1.0) &
                    (t_sp <= ev['wave_boot_ms'] / 1000.0 + 2.0) &
                    (y_sp - y0 > 40.0))[0]
    t_wave = float(t_sp[cand[0]]) if len(cand) else ev['wave_boot_ms'] / 1000.0
    t_end = t_wave + 8.0

    att = ds_of(ulog, 'vehicle_attitude')
    t_att = att.data['timestamp'] / 1e6
    y_att = yaw_of(att)
    m_att = (t_att >= t_wave) & (t_att <= t_end)
    y_ref = np.interp(t_att[m_att], t_sp, y_sp)
    y_err = np.degrees(np.arctan2(
        np.sin(np.radians(y_att[m_att] - y_ref)),
        np.cos(np.radians(y_att[m_att] - y_ref))))

    # Torque request / reconstructed allocation.
    tq = ds_of(ulog, 'vehicle_torque_setpoint', 1)
    t_tq = tq.data['timestamp'] / 1e6
    req = np.array([tq.data[f'xyz[{i}]'] for i in range(3)])
    high = np.array([tq.data[f'xyz_indi_feedback[{i}]'] for i in range(3)])
    av = ds_of(ulog, 'allocation_value')
    t_av = av.data['timestamp'] / 1e6
    alloc = np.array([av.data[f'raw_allocated_torque[{i}]'] for i in range(3)])
    scale = np.array([av.data[f'torque_setpoint_scale[{i}]'] for i in range(3)])
    idx = np.clip(np.searchsorted(t_av, t_tq), 0, scale.shape[1] - 1)
    req_phys = req / scale[:, idx]
    high_phys = high / scale[:, idx]
    resid = req_phys - alloc
    m_tq = (t_tq >= t_wave) & (t_tq <= t_end)
    res_rms = [float(np.sqrt(np.mean(resid[i][m_tq] ** 2))) for i in range(3)]
    req_rms = [float(np.sqrt(np.mean(req_phys[i][m_tq] ** 2))) for i in range(3)]
    alloc_rms = [float(np.sqrt(np.mean(alloc[i][m_tq] ** 2))) for i in range(3)]

    # Servo window: align Gazebo time to the ULog via the bias-engagement anchor.
    csv_bias = csv['sim_time_s'][np.argmax(np.abs(csv['bias_1_deg']) > 0.1)]
    ulog_bias = ev['wave_boot_ms'] / 1000.0 - (ev['wave_time'] - ev['bias_time'])
    x_wave = (t_wave - ulog_bias)
    x_end = x_wave + 8.0
    x_csv = csv['sim_time_s'] - csv_bias
    m_csv = (x_csv >= x_wave) & (x_csv <= x_end)
    raw = np.array([csv[f'raw_{i+1}_deg'][m_csv] for i in range(6)])
    cmd = np.array([csv[f'cmd_{i+1}_deg'][m_csv] for i in range(6)])
    act = np.array([csv[f'actual_{i+1}_deg'][m_csv] for i in range(6)])
    bias_cmd = np.mean(cmd - raw, axis=1)
    bias_act = np.mean(act - raw, axis=1)

    # Allocator diagnostics.
    diag = ds_of(ulog, 'control_allocator_diagnostics', 1)
    t_diag = diag.data['timestamp'] / 1e6
    rho = np.asarray(diag.data['solver_rho'], dtype=float)
    fb = np.asarray(diag.data['fallback']).astype(bool)
    m_diag = (t_diag >= t_wave) & (t_diag <= t_end)
    method = int(ds_of(ulog, 'control_allocator_status', 1).data['allocation_method'][0])

    # Active fractions in window.
    act_frac = {}
    for name, key in [('rate_ctrl_status', 'rate_indi_active'),
                      ('acceleration_indi_status', 'acc_indi_active')]:
        d = ds_of(ulog, name).data
        t = d['timestamp'] / 1e6
        m = (t >= t_wave) & (t <= t_end)
        act_frac[key] = float(np.mean(np.asarray(d[key])[m]))
    d = ds_of(ulog, 'acceleration_indi_status').data
    t = d['timestamp'] / 1e6
    m = (t >= t_wave) & (t <= t_end)
    act_frac['feedback_valid'] = float(np.mean(np.asarray(d['feedback_valid'])[m]))

    # Parameter check.
    ip = ulog.initial_parameters
    actual_params = {k: ip.get(k) for k in PARAM_EXPECTED}
    params_ok = all(abs(float(actual_params[k]) - v) < 1e-5
                    for k, v in PARAM_EXPECTED.items())

    # Physical torque scale and effective INDI P (median over window).
    scales = np.array([np.median(scale[i][(t_av >= t_wave) & (t_av <= t_end)]) for i in range(3)])
    j = np.array([0.0438, 0.0436, 0.005006])
    indi_p = np.array([8.070, 8.107, 17.305])
    eff_p = scales * j * indi_p

    # Worst-rho sample and its torque decomposition.
    scaling = None
    if method == 6 and m_diag.any():
        k = np.where(m_diag)[0][np.argmin(rho[m_diag])]
        t = float(t_diag[k])
        sc = np.array([np.interp(t, t_av, scale[i]) for i in range(3)])
        rr = np.array([np.interp(t, t_tq, req[i]) for i in range(3)]) / sc
        hh = np.array([np.interp(t, t_tq, high[i]) for i in range(3)]) / sc
        aa = np.array([np.interp(t, t_av, alloc[i]) for i in range(3)])
        pp = hh + rho[k] * (rr - hh)
        xi = np.clip(np.searchsorted(x_csv, t - ulog_bias), 0, len(x_csv) - 1)
        scaling = {
            't_rel_s': t - ulog_bias,
            'rho': float(rho[k]),
            'scale': sc.tolist(),
            'request_phys_Nm': rr.tolist(),
            'high_priority_phys_Nm': hh.tolist(),
            'low_priority_phys_Nm': (rr - hh).tolist(),
            'allocated_phys_Nm': aa.tolist(),
            'high_plus_rho_low_Nm': pp.tolist(),
            'residual_Nm': (aa - pp).tolist(),
            'servo_raw_deg': [float(csv[f'raw_{i+1}_deg'][xi]) for i in range(6)],
            'servo_cmd_deg': [float(csv[f'cmd_{i+1}_deg'][xi]) for i in range(6)],
            'servo_actual_deg': [float(csv[f'actual_{i+1}_deg'][xi]) for i in range(6)],
        }

    result = {
        'run': os.path.basename(run),
        'method': method,
        'params_ok': params_ok,
        'params_actual': actual_params,
        'window_t0_boot_s': t_wave,
        'window_duration_s': 8.0,
        'active_fractions': act_frac,
        'effective_p': eff_p.tolist(),
        'torque_scale': scales.tolist(),
        'yaw_error': {
            'mean_abs_deg': float(np.mean(np.abs(y_err))),
            'p95_abs_deg': float(np.percentile(np.abs(y_err), 95)),
            'rms_deg': float(np.sqrt(np.mean(y_err ** 2))),
        },
        'torque_residual': {
            'rms_Nm': res_rms,
            'request_rms_Nm': req_rms,
            'allocated_rms_Nm': alloc_rms,
            'matched_samples': int(m_tq.sum()),
        },
        'servo': {
            'raw_cmd_peak_deg': float(np.max(np.abs(raw))),
            'cmd_peak_deg': float(np.max(np.abs(cmd))),
            'actual_peak_deg': float(np.max(np.abs(act))),
            'tracking_error_peak_deg': float(np.max(np.abs(act - cmd))),
            'bias_cmd_minus_raw_deg': bias_cmd.tolist(),
            'bias_actual_minus_raw_deg': bias_act.tolist(),
        },
        'pca': {
            'rho_min': float(rho[m_diag].min()) if m_diag.any() else None,
            'valid_samples': int(m_diag.sum()),
            'scaled_samples': int(np.sum((rho[m_diag] > 0) & (rho[m_diag] < 1))),
            'fallback_samples': int(fb[m_diag].sum()),
        } if method == 6 else None,
        'scaling_sample': scaling,
    }
    json.dump(result, open(out_path, 'w'), indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
