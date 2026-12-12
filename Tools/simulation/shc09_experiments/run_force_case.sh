#!/bin/bash
# Run one SHC09 hover torque + body-Y force-pulse case.
#
# Usage: ./run_force_case.sh <case-name> <A|B|C|D> <force-N> <torque-Nm> [output-dir]
#
# Examples:
#   run_force_case.sh M060_A_r1 A 0.4 0.6
#   run_force_case.sh M060_D_r1 D 0.4 0.6
#
# Backward compatibility: with only three numeric arguments the torque defaults
# to 0.1 Nm (the pretest setting). A non-numeric fourth argument is treated as
# the output directory and torque defaults to 0.1 Nm.
# SHC09_RATE_INDI_P can override the roll, pitch and yaw gains as three numbers.
# SHC09_CANDIDATE_A=1 writes the DF4 A-candidate attitude/position/velocity gains.
#
# Each case starts a fresh headless Gazebo world, sets the A/B/C/D group
# parameters, hovers at NED [0, 0, -10] m, runs a 30 s torque window with two
# 2.5 s body-Y force pulses at t = 10.0-12.5 s and 20.0-22.5 s, then lands.
set -u
if [ $# -lt 3 ]; then
  echo "usage: $0 <case-name> <A|B|C|D> <force-N> <torque-Nm> [output-dir]"
  echo "  A: MC_INDI_RATE_EN=0 MPC_INDI_ACC_EN=0 CA_METHOD=3"
  echo "  B: MC_INDI_RATE_EN=1 MPC_INDI_ACC_EN=0 CA_METHOD=3"
  echo "  C: MC_INDI_RATE_EN=1 MPC_INDI_ACC_EN=1 CA_METHOD=3"
  echo "  D: MC_INDI_RATE_EN=1 MPC_INDI_ACC_EN=1 CA_METHOD=6"
  exit 1
fi
NAME=$1; GROUP=$2; FORCE=$3
if [ "$GROUP" != "A" ] && [ "$GROUP" != "B" ] && [ "$GROUP" != "C" ] && [ "$GROUP" != "D" ]; then
  echo "ERROR: group must be A, B, C or D"
  exit 1
fi
TORQUE=0.1
if [ $# -ge 4 ]; then
  if [[ "$4" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
    TORQUE=$4
    OUT=${5:-}
  else
    OUT=$4
  fi
fi
rate_gain_args=()
if [ -n "${SHC09_RATE_INDI_P:-}" ]; then
  read -r -a rate_gains <<< "$SHC09_RATE_INDI_P"
  if [ "${#rate_gains[@]}" -ne 3 ]; then
    echo "ERROR: SHC09_RATE_INDI_P must contain three gains: roll pitch yaw" >&2
    exit 1
  fi
  rate_gain_args=(--rate-indi-p "${rate_gains[@]}")
fi
step_args=()
if [ -n "${SHC09_STEP_XY:-}" ]; then
  read -r -a step_xy <<< "$SHC09_STEP_XY"
  if [ "${#step_xy[@]}" -ne 3 ]; then
    echo "ERROR: SHC09_STEP_XY must contain three numbers: x y duration" >&2
    exit 1
  fi
  step_args=(--step-xy "${step_xy[@]}")
fi
if [ -n "${SHC09_STEP_YAW:-}" ]; then
  read -r -a step_yaw <<< "$SHC09_STEP_YAW"
  if [ "${#step_yaw[@]}" -ne 2 ]; then
    echo "ERROR: SHC09_STEP_YAW must contain two numbers: degrees duration" >&2
    exit 1
  fi
  step_args+=(--step-yaw "${step_yaw[@]}")
fi
pid_args=()
if [ -n "${SHC09_PID_GAINS:-}" ]; then
  read -r -a pid_gains <<< "$SHC09_PID_GAINS"
  if [ "${#pid_gains[@]}" -ne 9 ]; then
    echo "ERROR: SHC09_PID_GAINS must contain nine gains: rP rI rD pP pI pD yP yI yD" >&2
    exit 1
  fi
  pid_args=(--pid-gains "${pid_gains[@]}")
fi
candidate_args=()
if [ -n "${SHC09_CANDIDATE_A:-}" ]; then
  candidate_args=(--candidate-a)
fi
feedback_args=()
if [ -n "${SHC09_FEEDBACK_PROFILE:-}" ]; then
  case "$SHC09_FEEDBACK_PROFILE" in
    none|df4) feedback_args=(--feedback-profile "$SHC09_FEEDBACK_PROFILE") ;;
    *) echo "ERROR: SHC09_FEEDBACK_PROFILE must be none or df4" >&2; exit 1 ;;
  esac
fi
force_frame_args=()
if [ -n "${SHC09_FORCE_FRAME:-}" ]; then
  case "$SHC09_FORCE_FRAME" in
    body_frd|world_enu|world_ned) force_frame_args=(--force-frame "$SHC09_FORCE_FRAME") ;;
    *) echo "ERROR: SHC09_FORCE_FRAME must be body_frd, world_enu or world_ned" >&2; exit 1 ;;
  esac
fi

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ=$(cd "$SCRIPT_DIR/../../.." && pwd)
ROOT=$PROJ/build/px4_sitl_default/rootfs
OUT=${OUT:-$PROJ/build/px4_sitl_default/hover_force_screening/$NAME}
mkdir -p "$OUT"
# The flight script and PX4 run from rootfs, so the output path must be absolute.
OUT=$(cd "$OUT" && pwd)

mkdir -p "$OUT"
rm -f "$OUT"/*.ulg "$OUT"/wrench.csv "$OUT"/events.json "$OUT"/metrics.json \
      "$OUT"/trajectory.csv "$OUT"/overview.png "$OUT"/px4.log "$OUT"/gz_console.log \
      "$OUT"/servo.csv "$OUT"/.launch_stamp
touch "$OUT/.launch_stamp"

# High-rate allocator / servo logging for this experiment (100 Hz for the
# control-allocation diagnostics, 50 Hz for local position).
mkdir -p "$ROOT/etc/logging"
cp "$SCRIPT_DIR/logger_topics.txt" "$ROOT/etc/logging/logger_topics.txt"

# Fresh Gazebo world for every run (PX4 attaches to an existing world otherwise).
for pid in $(pgrep -f "[g]z sim"); do kill "$pid" 2>/dev/null; done
for i in $(seq 1 20); do pgrep -f "[g]z sim" >/dev/null || break; sleep 0.5; done
pgrep -f "[g]z sim" >/dev/null && { echo "ERROR: Gazebo still running"; exit 1; }

LAUNCH_STAMP=$(date +%s.%N)
export PX4_HOVER_LAUNCH_STAMP=$LAUNCH_STAMP

FIFO=$(mktemp -u /tmp/px4_force_fifo.XXXXXX)
mkfifo "$FIFO"
( sleep 900 > "$FIFO" ) & KEEP=$!
cd "$ROOT"
env HEADLESS=1 PX4_SIM_MODEL=gz_SHC09 GZ_IP=127.0.0.1 \
    PX4_SERVO_BIAS_LOG="$OUT/servo.csv" \
    ../bin/px4 < "$FIFO" > "$OUT/px4.log" 2>&1 & PX4=$!

sleep 25

python3 "$SCRIPT_DIR/flight_force_pulse.py" \
    --group "$GROUP" --force "$FORCE" --torque "$TORQUE" --out "$OUT" --px4-fifo "$FIFO" \
    "${rate_gain_args[@]}" "${step_args[@]}" "${pid_args[@]}" "${candidate_args[@]}" \
    "${feedback_args[@]}" "${force_frame_args[@]}"
RC=$?

# The FIFO write must never block when PX4 has already exited.
if kill -0 "$PX4" 2>/dev/null; then
  timeout 5 bash -c "echo shutdown > '$FIFO'" 2>/dev/null || true
fi
sleep 10
kill "$PX4" "$KEEP" 2>/dev/null
pkill -f "[g]z sim" 2>/dev/null
sleep 3

# Save the ULog written by this run. Compare against a stamp created before
# launch: px4.log keeps being written after the ULog is closed, so it cannot be
# used as the age reference.
ULOG=$(find "$ROOT/log" -name '*.ulg' -newer "$OUT/.launch_stamp" -printf '%T@ %p\n' 2>/dev/null \
       | sort -n | tail -1 | cut -d' ' -f2-)
[ -n "$ULOG" ] && cp "$ULOG" "$OUT/$NAME.ulg"

# Save the Gazebo server console log that contains the disturbance events.
GZLOG=$(python3 - "$OUT/events.json" <<'PY' 2>/dev/null
import json, sys
try:
    print(json.load(open(sys.argv[1])).get('gz_console_log') or '')
except Exception:
    print('')
PY
)
[ -n "$GZLOG" ] && [ -f "$GZLOG" ] && cp "$GZLOG" "$OUT/gz_console.log"

if [ -f "$OUT/$NAME.ulg" ]; then
  python3 "$SCRIPT_DIR/analyze_force_case.py" --run "$OUT" --force "$FORCE" \
      --group "$GROUP" --title "$NAME: group=$GROUP, FBY=${FORCE} N, M=${TORQUE} Nm" || true
else
  echo "WARNING: no ULog copied for $NAME"
fi

echo "case=$NAME group=$GROUP force=${FORCE}N torque=${TORQUE}Nm rc=$RC"
ls -lh "$OUT"
exit $RC
