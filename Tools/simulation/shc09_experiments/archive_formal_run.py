#!/usr/bin/env python3
"""Copy one formal run from the build tree into the GNC archive."""

import argparse
import json
import os
import shutil
import time

REQUIRED = ['{case}.ulg', 'wrench.csv', 'events.json', 'metrics.json',
            'trajectory.csv', 'servo.csv']
OPTIONAL = ['overview.png', 'gz_console.log', 'groundtruth.csv']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--case', required=True)
    p.add_argument('--level', type=float, required=True)
    p.add_argument('--group', required=True)
    p.add_argument('--run', type=int, required=True)
    p.add_argument('--build', required=True)
    p.add_argument('--archive', required=True)
    p.add_argument('--attempt', type=int, default=1)
    args = p.parse_args()

    os.makedirs(args.archive, exist_ok=True)
    for pattern in REQUIRED:
        name = pattern.format(case=args.case)
        src = os.path.join(args.build, name)
        if not os.path.isfile(src):
            raise SystemExit(f'missing required file: {src}')
        shutil.copy2(src, os.path.join(args.archive, name))
    for name in OPTIONAL:
        src = os.path.join(args.build, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.archive, name))

    events_path = os.path.join(args.build, 'events.json')
    events = json.load(open(events_path))
    params = {
        'case': args.case,
        'level_Nm': args.level,
        'group': args.group,
        'run': args.run,
        'force_amplitude_N': events.get('force_amplitude_N'),
        'force_frame': events.get('force_frame'),
        'torque': events.get('torque'),
        'group_config': events.get('group_config'),
        'params': events.get('params'),
        'window_start_plugin_s': events.get('window_start_plugin_s'),
        'window_end_plugin_s': events.get('window_end_plugin_s'),
        'torque_start_gz_s': events.get('torque_start_gz_s'),
        'torque_start_header_s': events.get('torque_start_header_s'),
        'torque_start_boot_ms': events.get('torque_start_boot_ms'),
        'torque_start_boot_offset_s': events.get('torque_start_boot_offset_s'),
        'schedule': events.get('schedule'),
        'commands': events.get('commands'),
        'yaw0_deg': events.get('yaw0_deg'),
        'hover_z_actual_m': events.get('hover_z_actual_m'),
        'offboard_time_wall': events.get('offboard_time_wall'),
        'done_mode': events.get('done_mode'),
        'error': events.get('error'),
    }
    json.dump(params, open(os.path.join(args.archive, 'params.json'), 'w'), indent=2)

    meta = {
        'case': args.case,
        'level_Nm': args.level,
        'group': args.group,
        'run': args.run,
        'attempt': args.attempt,
        'build_dir': os.path.abspath(args.build),
        'archived_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'files': sorted(os.listdir(args.archive)),
    }
    json.dump(meta, open(os.path.join(args.archive, 'run_meta.json'), 'w'), indent=2)
    print('archived', args.case, '->', args.archive)


if __name__ == '__main__':
    main()
