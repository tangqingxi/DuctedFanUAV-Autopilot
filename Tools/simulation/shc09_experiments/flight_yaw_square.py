#!/usr/bin/env python3
import argparse, json, math, os, subprocess, sys, time
from pymavlink import mavutil

p = argparse.ArgumentParser()
p.add_argument('--bias', type=float, default=8.0)
p.add_argument('--amp-deg', type=float, default=45.0)
p.add_argument('--half-period', type=float, default=2.0)
p.add_argument('--flips', type=int, default=4)
p.add_argument('--hover-z', type=float, default=-10.0)
p.add_argument('--out', required=True)
p.add_argument('--model', default='SHC09_0')
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

conn = mavutil.mavlink_connection('udpin:0.0.0.0:14540')
conn.wait_heartbeat(timeout=60)
print('heartbeat', conn.target_system, conn.target_component, flush=True)
time.sleep(2)
# Request ATTITUDE at 20 Hz so the heading is fresh (the onboard link does not
# stream it by default and stale yaw caused an unintended pre-test turn).
conn.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                           mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE, 50000, 0, 0, 0, 0, 0)
att = None
t0 = time.time()
while time.time() - t0 < 5:
    m = conn.recv_match(type='ATTITUDE', blocking=True, timeout=0.5)
    if m:
        att = m
        break
yaw_ref = att.yaw if att else 0.0
print('initial yaw ref deg', math.degrees(yaw_ref), flush=True)

mask = 8 | 16 | 32 | 64 | 128 | 256 | 2048  # position + yaw
start = time.time()
events = {'bias_deg': args.bias, 'amp_deg': args.amp_deg, 'half_period': args.half_period,
          'flips': args.flips, 'hover_z': args.hover_z}

def send_sp(x=0.0, y=0.0, z=None, yaw=None):
    if z is None:
        z = args.hover_z
    if yaw is None:
        yaw = yaw_ref
    conn.mav.set_position_target_local_ned_send(
        int((time.time() - start) * 1000), 1, 1,
        mavutil.mavlink.MAV_FRAME_LOCAL_NED, mask,
        x, y, z, 0, 0, 0, 0, 0, 0, yaw, 0)

last_boot_ms = [0]
def pump(seconds, yaw=None):
    if yaw is None:
        yaw = yaw_ref
    t0 = time.time()
    while time.time() - t0 < seconds:
        send_sp(yaw=yaw)
        m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
        if m is not None:
            last_boot_ms[0] = m.time_boot_ms
        conn.recv_match(blocking=False)
        time.sleep(1 / 30)

def latest(typ):
    m = conn.recv_match(type=typ, blocking=False)
    return m

def wait_mode(name, timeout=25):
    t0 = time.time()
    while time.time() - t0 < timeout:
        send_sp()
        conn.recv_match(blocking=False)
        if conn.flightmode == name:
            return True
        time.sleep(1 / 30)
    return False

# Pre-stream for offboard
pump(2.0)
# Arm
for attempt in range(10):
    conn.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)
    pump(0.5)
    if conn.motors_armed():
        break
print('armed', conn.motors_armed(), flush=True)
conn.set_mode('OFFBOARD')
ok = wait_mode('OFFBOARD')
print('offboard', ok, conn.flightmode, flush=True)
events['offboard_time'] = time.time() - start
events['offboard_boot_ms'] = last_boot_ms[0]

# Climb and wait for a stable hover
stable_since = None
deadline = time.time() + 40
z_last = None
while time.time() < deadline:
    send_sp()
    m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
    if m is not None:
        last_boot_ms[0] = m.time_boot_ms
        z_last = m.z
        if abs(m.z - args.hover_z) < 0.4 and abs(m.vz) < 0.2:
            if stable_since is None:
                stable_since = time.time()
            elif time.time() - stable_since > 4:
                break
        else:
            stable_since = None
    time.sleep(1 / 30)
print('hover z', z_last, 'stable', stable_since is not None, flush=True)
events['hover_time'] = time.time() - start
events['hover_boot_ms'] = last_boot_ms[0]

yaw0 = yaw_ref
print('yaw0 deg', math.degrees(yaw0), flush=True)
events['yaw0_deg'] = math.degrees(yaw0)

# Engage bias in Gazebo (degrees, physical servo order CS1..CS6)
vec = [args.bias * s for s in (-1, 1, 1, 1, -1, -1)]
payload = 'data: [' + ', '.join(f'{v:.6f}' for v in vec) + ']'
subprocess.run(['gz', 'topic', '-t', f'/model/{args.model}/servo_bias',
                '-m', 'gz.msgs.Float_V', '-p', payload], check=True, timeout=15)
print('bias engaged', vec, flush=True)
events['bias_time'] = time.time() - start
events['bias_boot_ms'] = last_boot_ms[0]
pump(10.0, yaw=yaw0)

# Yaw square wave
events['wave_time'] = time.time() - start
events['wave_boot_ms'] = last_boot_ms[0]
for k in range(args.flips):
    off = args.amp_deg if (k % 2 == 0) else -args.amp_deg
    yaw_ref = yaw0 + math.radians(off)
    print(f'flip {k}: yaw_ref {off:+.1f} deg', flush=True)
    pump(args.half_period, yaw=yaw_ref)
pump(2.0, yaw=yaw0 + math.radians(args.amp_deg if (args.flips - 1) % 2 == 0 else -args.amp_deg))
events['wave_end'] = time.time() - start
events['wave_end_boot_ms'] = last_boot_ms[0]

with open(os.path.join(args.out, 'events.json'), 'w') as f:
    json.dump(events, f, indent=2)

# Land
conn.mav.command_long_send(1, 1, mavutil.mavlink.MAV_CMD_NAV_LAND, 0, 0, 0, 0, 0, 0, 0, 0)
print('landing cmd sent', conn.flightmode, flush=True)
t0 = time.time()
while time.time() - t0 < 20:
    m = conn.recv_match(type='LOCAL_POSITION_NED', blocking=False)
    if m and m.z > -0.3:
        break
    time.sleep(0.1)
print('done mode', conn.flightmode, flush=True)
