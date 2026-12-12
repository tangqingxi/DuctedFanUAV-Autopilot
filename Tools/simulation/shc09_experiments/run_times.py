#!/usr/bin/env python3
"""Shared time-alignment helpers for the SHC09 experiment-1 runs.

The actual disturbance window is defined by the Gazebo ``disturbance_wrench``
record.  PX4 ULog timestamps are boot-time microseconds.  In SITL the boot clock
and the Gazebo simulation clock share the same base, but the flight script used
to store ``torque_start_boot_ms`` from a LOCAL_POSITION_NED sample taken while it
was waiting for the window to open, so the value lagged the real start by about
5.5 s (the disturbance lead plus one settle period).

The helpers below therefore

* take the first wrench sample (header stamp) as the actual torque start,
* estimate the small boot-vs-Gazebo offset from the four FBY pulse commands,
  which are logged with both a fresh boot timestamp and the Gazebo time,
* expose a single ``t0_boot_s`` so every analysis uses the same origin.

All analysis scripts in this directory import these helpers so the ULog, the
Gazebo wrench log and the servo log share one time axis.
"""

import json
import os

import numpy as np

PULSE_START_1 = 10.0
PULSE_START_2 = 20.0
PULSE_LEN = 2.5
OBSERVE_END = 30.0
NOMINAL_PULSES = ((PULSE_START_1, PULSE_START_1 + PULSE_LEN),
                  (PULSE_START_2, PULSE_START_2 + PULSE_LEN))


def load_events(run_dir):
    path = os.path.join(run_dir, 'events.json')
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_wrench(run_dir):
    path = os.path.join(run_dir, 'wrench.csv')
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None
    try:
        w = np.genfromtxt(path, delimiter=',', names=True)
    except Exception:
        return None
    if w is None or w.size == 0:
        return None
    if w.ndim == 0:
        w = w.reshape(1)
    return w


def wrench_header_s(wrench):
    """Gazebo message header time for every wrench sample [s]."""
    if wrench is None or len(wrench) == 0:
        return np.array([])
    sec = np.asarray(wrench['header_sec'], dtype=float)
    nsec = np.asarray(wrench['header_nsec'], dtype=float)
    header = sec + nsec * 1e-9
    if not np.all(np.isfinite(header)) or np.all(header == 0.0):
        header = np.asarray(wrench['sim_time_s'], dtype=float)
    return header


def estimate_boot_offset(events):
    """Boot-time minus Gazebo-time offset from the pulse command anchors.

    Returns ``(offset_s, spread_s, n_anchors)``.  A positive offset means that
    the PX4 boot clock is ahead of the Gazebo clock.  The pulse commands are the
    best anchors because the flight loop refreshes the local-position timestamp
    on every iteration while it applies them.
    """
    values = []
    for cmd in events.get('commands', []) or []:
        boot_ms = cmd.get('command_boot_ms')
        gz_s = cmd.get('command_gz_s')
        if boot_ms in (None, 0) or gz_s is None:
            continue
        values.append(float(boot_ms) / 1000.0 - float(gz_s))
    if values:
        spread = float(np.ptp(values))
        if spread <= 0.20:
            return float(np.median(values)), spread, len(values)
        # Inconsistent anchors: do not apply a bogus offset.
        return 0.0, spread, len(values)

    # Fallback used for runs without force commands: trust the recorded start
    # only when it is close to the wrench start.
    boot_ms = events.get('torque_start_boot_ms')
    gz_s = events.get('torque_start_gz_s')
    if boot_ms not in (None, 0) and gz_s is not None:
        candidate = float(boot_ms) / 1000.0 - float(gz_s)
        if abs(candidate) <= 0.50:
            return candidate, 0.0, 1
    return 0.0, 0.0, 0


def alignment(run_dir, events=None):
    """Return the shared timing dictionary for one run."""
    if events is None:
        events = load_events(run_dir)
    wrench = load_wrench(run_dir)
    if wrench is None or len(wrench) == 0:
        return {
            'wrench': None,
            'header_s': np.array([]),
            't0_gz_s': None,
            't0_header_s': None,
            't0_boot_s': None,
            'boot_offset_s': 0.0,
            'boot_offset_spread_s': 0.0,
            'boot_offset_anchors': 0,
        }
    header = wrench_header_s(wrench)
    t0_header = float(header[0])
    offset, spread, anchors = estimate_boot_offset(events)
    return {
        'wrench': wrench,
        'header_s': header,
        't0_gz_s': t0_header,
        't0_header_s': t0_header,
        't0_boot_s': t0_header + offset,
        'boot_offset_s': offset,
        'boot_offset_spread_s': spread,
        'boot_offset_anchors': anchors,
    }


def detect_force_pulses(wrench, header_s, force_amplitude, tol=0.30):
    """Detect the two applied body-Y force pulses from the wrench log.

    Times are relative to the first wrench sample (the actual torque start).
    The force is constant while a pulse is on, so a threshold at half the
    commanded amplitude finds both edges.
    """
    out = []
    if wrench is None or len(header_s) == 0 or force_amplitude is None:
        return out
    t = header_s - header_s[0]
    fmag = np.sqrt(
        np.asarray(wrench['force_x_enu'], dtype=float) ** 2 +
        np.asarray(wrench['force_y_enu'], dtype=float) ** 2 +
        np.asarray(wrench['force_z_enu'], dtype=float) ** 2)
    threshold = 0.5 * abs(float(force_amplitude))
    for start, end in NOMINAL_PULSES:
        m = (t >= start - tol) & (t <= end + tol) & (fmag > threshold)
        if not m.any():
            out.append({'detected': False, 'nominal_start_s': start,
                        'nominal_end_s': end})
            continue
        idx = np.where(m)[0]
        first, last = int(idx[0]), int(idx[-1])
        out.append({
            'detected': True,
            'nominal_start_s': start,
            'nominal_end_s': end,
            't_on_s': float(t[first]),
            't_off_s': float(t[last]),
            'duration_s': float(t[last] - t[first]),
            'mean_force_N': float(np.mean(fmag[m])),
            'max_force_N': float(np.max(fmag[m])),
            'samples': int(m.sum()),
            'edge_error_on_s': float(t[first] - start),
            'edge_error_off_s': float(t[last] - end),
        })
    return out


def body_frame_wrench(wrench, header_s, t0_boot_s, attitude_dataset):
    """Rotate the world-ENU wrench into PX4 body FRD at each wrench sample.

    ``attitude_dataset`` is a pyulog data dict with ``timestamp`` and
    ``q[0..3]``.  Returns ``(t_rel_s, torque_frd[Nm], force_frd[N])``.
    """
    if wrench is None or attitude_dataset is None or len(header_s) == 0:
        return np.array([]), np.zeros((0, 3)), np.zeros((0, 3))
    t_boot = np.asarray(header_s, dtype=float) + (t0_boot_s - float(header_s[0]))
    res = _body_frame_wrench(wrench, t_boot, attitude_dataset)
    t_rel = np.asarray(header_s, dtype=float) - float(header_s[0])
    return t_rel, res[0], res[1]


def _body_frame_wrench(wrench, t_boot, attitude_dataset):
    t_att = np.asarray(attitude_dataset['timestamp'], dtype=float) / 1e6
    q = np.stack([np.asarray(attitude_dataset[f'q[{i}]'], dtype=float)
                  for i in range(4)])
    # R = body FRD -> NED.
    R = np.stack([
        np.stack([1 - 2 * (q[2] ** 2 + q[3] ** 2),
                  2 * (q[1] * q[2] - q[0] * q[3]),
                  2 * (q[1] * q[3] + q[0] * q[2])], axis=-1),
        np.stack([2 * (q[1] * q[2] + q[0] * q[3]),
                  1 - 2 * (q[1] ** 2 + q[3] ** 2),
                  2 * (q[2] * q[3] - q[0] * q[1])], axis=-1),
        np.stack([2 * (q[1] * q[3] - q[0] * q[2]),
                  2 * (q[2] * q[3] + q[0] * q[1]),
                  1 - 2 * (q[1] ** 2 + q[2] ** 2)], axis=-1),
    ], axis=-2)
    idx = np.searchsorted(t_att, t_boot)
    idx = np.clip(idx, 1, len(t_att) - 1)
    left = t_att[idx - 1]
    right = t_att[idx]
    idx = np.where(np.abs(t_boot - left) <= np.abs(t_boot - right), idx - 1, idx)
    R = R[idx]

    force_enu = np.stack([wrench['force_x_enu'], wrench['force_y_enu'],
                          wrench['force_z_enu']], axis=-1).astype(float)
    torque_enu = np.stack([wrench['torque_x_enu'], wrench['torque_y_enu'],
                           wrench['torque_z_enu']], axis=-1).astype(float)
    # ENU -> NED: (x, y, z)_ned = (y, x, -z)_enu.
    force_ned = np.stack([force_enu[:, 1], force_enu[:, 0], -force_enu[:, 2]],
                         axis=-1)
    torque_ned = np.stack([torque_enu[:, 1], torque_enu[:, 0], -torque_enu[:, 2]],
                          axis=-1)
    force_frd = np.einsum('nji,nj->ni', R, force_ned)
    torque_frd = np.einsum('nji,nj->ni', R, torque_ned)
    return torque_frd, force_frd


def sine_fit(t, y, freq):
    """Least-squares sine fit; returns amplitude, phase, correlation, rms."""
    if len(t) < 8:
        return {'amplitude': None, 'phase_rad': None, 'correlation': None,
                'rms_error': None, 'dc': None}
    w = 2.0 * np.pi * freq * t
    A = np.column_stack([np.sin(w), np.cos(w), np.ones_like(t)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ coef
    amp = float(np.hypot(coef[0], coef[1]))
    phase = float(np.arctan2(coef[1], coef[0]))
    corr = float(np.corrcoef(y, fit)[0, 1]) if np.std(fit) > 1e-12 else None
    return {
        'amplitude': amp,
        'phase_rad': phase,
        'correlation': corr,
        'rms_error': float(np.sqrt(np.mean((y - fit) ** 2))),
        'dc': float(coef[2]),
    }


def estimate_frequency(t, y, f_min, f_max, step=0.001):
    """Grid-search the sine frequency that minimises the fit residual."""
    if len(t) < 8:
        return {'frequency_Hz': None, 'amplitude': None, 'rms_error': None}
    best = None
    for freq in np.arange(f_min, f_max + 0.5 * step, step):
        fit = sine_fit(t, y, freq)
        if fit['rms_error'] is None:
            continue
        if best is None or fit['rms_error'] < best['rms_error']:
            best = {'frequency_Hz': float(freq),
                    'amplitude': fit['amplitude'],
                    'rms_error': fit['rms_error']}
    return best if best is not None else {
        'frequency_Hz': None, 'amplitude': None, 'rms_error': None}


def data_time(data, t0_boot_s):
    return np.asarray(data['timestamp'], dtype=float) / 1e6 - t0_boot_s
