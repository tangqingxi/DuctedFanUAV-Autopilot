#!/bin/bash
# Run one SHC09 yaw-square-wave servo-bias experiment case.
# Usage: ./run_case.sh <case-name> <CA_METHOD 3|6> <bias-deg> [output-dir]
set -u
if [ $# -lt 3 ]; then
  echo "usage: $0 <case-name> <CA_METHOD 3|6> <bias-deg> [output-dir]"
  echo "  CA_METHOD 3 = INDI+INV (C group), 6 = INDI+PCA (D group)"
  exit 1
fi
NAME=$1; METHOD=$2; B=$3
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ=$(cd "$SCRIPT_DIR/../../.." && pwd)
ROOT=$PROJ/build/px4_sitl_default/rootfs
OUT=${4:-$PROJ/build/px4_sitl_default/servo_bias_experiments/$NAME}
LIMIT=$(python3 -c "print((40.0-$B)/40.0)")

mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
rm -f "$OUT"/*.ulg "$OUT/servo.csv" "$OUT/events.json" "$OUT/overview.png" \
      "$OUT/px4.log" "$OUT/params.txt" "$OUT/.launch_stamp"
touch "$OUT/.launch_stamp"

# High-rate control/allocation logging for the experiment-2 window.
mkdir -p "$ROOT/etc/logging"
cp "$SCRIPT_DIR/logger_topics.txt" "$ROOT/etc/logging/logger_topics.txt"

# Fresh Gazebo world for every run (PX4 attaches to an existing world otherwise).
for pid in $(pgrep -f "[g]z sim"); do kill "$pid" 2>/dev/null; done
for i in $(seq 1 20); do pgrep -f "[g]z sim" >/dev/null || break; sleep 0.5; done
pgrep -f "[g]z sim" >/dev/null && { echo "ERROR: Gazebo still running"; exit 1; }

FIFO=$(mktemp -u /tmp/px4_fifo.XXXXXX)
mkfifo "$FIFO"
( sleep 600 > "$FIFO" ) & KEEP=$!
cd "$ROOT"
env HEADLESS=1 PX4_SIM_MODEL=gz_SHC09 GZ_IP=127.0.0.1 \
    PX4_SERVO_BIAS_LOG="$OUT/servo.csv" \
    ../bin/px4 < "$FIFO" > "$OUT/px4.log" 2>&1 & PX4=$!

sleep 25
PARAMS=(
  "CA_AIRFRAME 16"
  "CA_SV_CS_COUNT 6"
  "CA_METHOD $METHOD"
  "CA_SV_CS_LIM $LIMIT"
  "MC_INDI_RATE_EN 1"
  "MPC_INDI_ACC_EN 1"
  "MC_ROLLRATE_P 0.42"
  "MC_ROLLRATE_I 0.32"
  "MC_ROLLRATE_D 0.0"
  "MC_PITCHRATE_P 0.42"
  "MC_PITCHRATE_I 0.32"
  "MC_PITCHRATE_D 0.0"
  "MC_YAWRATE_P 0.17"
  "MC_YAWRATE_I 0.11"
  "MC_YAWRATE_D 0.0"
  "MC_ROLLRATE_K 1.0"
  "MC_PITCHRATE_K 1.0"
  "MC_YAWRATE_K 1.0"
  "MC_INDI_R_P 8.070"
  "MC_INDI_P_P 8.107"
  "MC_INDI_Y_P 17.305"
  "MC_J_X 0.0438"
  "MC_J_Y 0.0436"
  "MC_J_Z 0.005006"
  "MC_ROLL_P 3.0"
  "MC_PITCH_P 3.0"
  "MC_YAW_P 2.5"
  "MC_ATT_ERR_MODE 0"
  "MC_YAW_WEIGHT 0.4"
  "MPC_XY_P 0.95"
  "MPC_Z_P 1.0"
  "MPC_XY_VEL_P_ACC 1.8"
  "MPC_XY_VEL_I_ACC 0.4"
  "MPC_XY_VEL_D_ACC 0.2"
  "MPC_Z_VEL_P_ACC 4.0"
  "MPC_Z_VEL_I_ACC 2.0"
  "MPC_Z_VEL_D_ACC 0.0"
  "MPC_VEL_LP 0.0"
  "MPC_VELD_LP 8.0"
  "MPC_MASS 2.1"
  "MPC_THR_HOVER 0.4865"
  "CA_FORCE_CUTOFF 8.0"
  "MPC_INDI_A_LP 8.0"
  "CA_TORQ_CUTOFF 16.0"
  "IMU_GYRO_CUTOFF 100.0"
  "IMU_DGYRO_CUTOFF 16.0"
  "MC_INDI_T_DLY 0.006"
  "MPC_INDI_F_DLY 0.035"
  "MPC_INDI_A_SRC 1"
  "MPC_INDI_F_SRC 1"
  "SIM_GZ_DIST_EN 0"
)
: > "$OUT/params.txt"
for c in "${PARAMS[@]}"; do
  echo "$c" >> "$OUT/params.txt"
  echo "param set $c" > "$FIFO"
  sleep 0.2
done
sleep 3

python3 "$SCRIPT_DIR/flight_yaw_square.py" --bias "$B" --out "$OUT"

echo shutdown > "$FIFO" 2>/dev/null
sleep 8
kill "$PX4" "$KEEP" 2>/dev/null
pkill -f "[g]z sim" 2>/dev/null
sleep 2

ULOG=$(find "$ROOT/log" -name '*.ulg' -newer "$OUT/.launch_stamp" -printf '%T@ %p\n' 2>/dev/null \
       | sort -n | tail -1 | cut -d' ' -f2-)
[ -n "$ULOG" ] && cp "$ULOG" "$OUT/$NAME.ulg"
python3 "$SCRIPT_DIR/plot_run.py" --run "$OUT" --out "$OUT/overview.png" \
    --title "$NAME: method=$METHOD bias=${B} deg limit=$LIMIT"
ls -lh "$OUT"
