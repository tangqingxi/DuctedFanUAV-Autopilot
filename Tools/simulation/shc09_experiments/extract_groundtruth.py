#!/usr/bin/env python3
"""Extract Gazebo ground-truth position/velocity/attitude into groundtruth.csv."""

import argparse
import glob
import json
import os

import numpy as np
from pyulog import ULog

import run_times


def extract(run_dir):
    events_path = os.path.join(run_dir, 'events.json')
    if not os.path.isfile(events_path):
        return False
    events = json.load(open(events_path))
    ulogs = glob.glob(os.path.join(run_dir, '*.ulg'))
    if not ulogs:
        return False
    ulog = ULog(ulogs[0])
    # Align to the actual Gazebo torque start, not the stale recorded boot time.
    align = run_times.alignment(run_dir, events)
    t0 = align.get('t0_boot_s')
    if t0 is None:
        return False
    pos = next((d for d in ulog.data_list
                if d.name == 'vehicle_local_position_groundtruth'), None)
    att = next((d for d in ulog.data_list
                if d.name == 'vehicle_attitude_groundtruth'), None)
    if pos is None or att is None:
        return False
    t = pos.data['timestamp'] / 1e6 - t0
    x = pos.data['x']; y = pos.data['y']; z = pos.data['z']
    vx = pos.data['vx']; vy = pos.data['vy']; vz = pos.data['vz']
    ta = att.data['timestamp'] / 1e6 - t0
    w, qx, qy, qz = (att.data[f'q[{i}]'] for i in range(4))
    roll = np.degrees(np.arctan2(2 * (w * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy)))
    pitch = np.degrees(np.arcsin(np.clip(2 * (w * qy - qz * qx), -1, 1)))
    yaw = np.degrees(np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)))
    # Align attitude to the position timestamps.
    idx = np.clip(np.searchsorted(ta, t), 1, len(ta) - 1)
    left = ta[idx - 1]; right = ta[idx]
    idx = np.where(np.abs(t - left) <= np.abs(t - right), idx - 1, idx)
    path = os.path.join(run_dir, 'groundtruth.csv')
    with open(path, 'w') as f:
        f.write('t_rel_s,x_m,y_m,z_m,vx_mps,vy_mps,vz_mps,roll_deg,pitch_deg,yaw_deg\n')
        for i in range(len(t)):
            f.write(f'{t[i]:.6f},{x[i]:.6f},{y[i]:.6f},{z[i]:.6f},'
                    f'{vx[i]:.6f},{vy[i]:.6f},{vz[i]:.6f},'
                    f'{roll[idx[i]]:.4f},{pitch[idx[i]]:.4f},{yaw[idx[i]]:.4f}\n')
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='build/px4_sitl_default/hover_baseline_diagnosis')
    args = p.parse_args()
    n = 0
    for name in sorted(os.listdir(args.root)):
        run_dir = os.path.join(args.root, name)
        if os.path.isdir(run_dir) and extract(run_dir):
            n += 1
    print('wrote groundtruth.csv for', n, 'runs')


if __name__ == '__main__':
    main()
