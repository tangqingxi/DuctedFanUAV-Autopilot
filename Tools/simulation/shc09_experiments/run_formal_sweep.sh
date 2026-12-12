#!/bin/bash
# Formal SHC09 experiment-1 sweep: torque levels x A/B/C/D x one run.
#
# Usage:
#   run_formal_sweep.sh
#
# Default protocol (2026-12-12):
#   levels 0.3/0.4/0.5/0.6 N m, roll 0.2 Hz, pitch 0.4 Hz, 30 s,
#   one run per group, 0.2 N force in Gazebo world ENU +Y applied at
#   10.0-12.5 s and 20.0-22.5 s after the actual torque start.
#   A/B/C/D use the unified DF4 reference gains and the verified INDI P.
#
# Environment overrides:
#   LEVELS="0.3 0.4"  GROUP_LIST="A B C D"  RUNS="1"
#   FORCE=0.2  FORCE_FRAME=world_enu  MAX_ATTEMPTS=2
#   SHC09_RATE_INDI_P="roll pitch yaw" for an alternate gain configuration
#   SHC09_FEEDBACK_PROFILE=none|df4 for the DF4 feedback filter/delay override
#   SHC09_FORMAL_BUILD_ROOT and SHC09_FORMAL_DATA_ROOT to keep runs separate
#
# Build files stay under build/px4_sitl_default/hover_force_screening/formal/.
# The essentials are archived under
# GNC_expermentions/01_hover_ablation/data/Mxxx/<group>/run<N>/.
set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJ=$(cd "$SCRIPT_DIR/../../.." && pwd)
LEVELS=${LEVELS:-"0.3 0.4 0.5 0.6"}
GROUP_LIST=${GROUP_LIST:-"A B C D"}
RUNS=${RUNS:-"1"}
FORCE=${FORCE:-0.2}
FORCE_FRAME=${FORCE_FRAME:-world_enu}
MAX_ATTEMPTS=${MAX_ATTEMPTS:-2}
BUILD_ROOT=${SHC09_FORMAL_BUILD_ROOT:-$PROJ/build/px4_sitl_default/hover_force_screening/formal}
FAIL_ROOT=${BUILD_ROOT}_failures
DATA_ROOT=${SHC09_FORMAL_DATA_ROOT:-$PROJ/GNC_expermentions/01_hover_ablation/data}
mkdir -p "$BUILD_ROOT" "$FAIL_ROOT" "$DATA_ROOT"

# Unified formal configuration: DF4 reference PID/attitude/position/velocity
# gains for all groups, and the INDI P derived from the same normalized gain.
export SHC09_CANDIDATE_A=${SHC09_CANDIDATE_A:-1}
export SHC09_RATE_INDI_P=${SHC09_RATE_INDI_P:-"8.070 8.107 17.305"}
export SHC09_FORCE_FRAME="$FORCE_FRAME"
SHC09_FEEDBACK_PROFILE=${SHC09_FEEDBACK_PROFILE:-none}
export SHC09_FEEDBACK_PROFILE
unset SHC09_STEP_XY SHC09_STEP_YAW SHC09_PID_GAINS

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

log "formal sweep start: levels=[$LEVELS] groups=[$GROUP_LIST] runs=[$RUNS] force=$FORCE frame=$FORCE_FRAME feedback=$SHC09_FEEDBACK_PROFILE rate_indi_p=[$SHC09_RATE_INDI_P]"

for M in $LEVELS; do
  TAG=$(python3 -c "print(f'M{int(round(float('$M')*100)):03d}')")
  for G in $GROUP_LIST; do
    for R in $RUNS; do
      CASE="${TAG}_${G}_r${R}"
      BUILD="$BUILD_ROOT/$CASE"
      ARCH="$DATA_ROOT/$TAG/$G/run$R"
      if [ -f "$ARCH/$CASE.ulg" ] && [ -f "$ARCH/metrics.json" ] \
          && [ -f "$ARCH/params.json" ] && [ -f "$ARCH/servo.csv" ]; then
        log "SKIP $CASE (already archived)"
        continue
      fi

      ok=0
      for ATTEMPT in $(seq 1 "$MAX_ATTEMPTS"); do
        log "RUN $CASE attempt $ATTEMPT/$MAX_ATTEMPTS (torque $M Nm, force $FORCE N, group $G)"
        rm -rf "$BUILD"
        mkdir -p "$BUILD"
        timeout 600 "$SCRIPT_DIR/run_force_case.sh" "$CASE" "$G" "$FORCE" "$M" "$BUILD" \
            > "$BUILD/run.log" 2>&1
        RC=$?
        if [ "$RC" -eq 0 ] && [ -f "$BUILD/$CASE.ulg" ] && [ -f "$BUILD/metrics.json" ]; then
          if python3 "$SCRIPT_DIR/archive_formal_run.py" \
                --case "$CASE" --level "$M" --group "$G" --run "$R" \
                --build "$BUILD" --archive "$ARCH" --attempt "$ATTEMPT"; then
            log "OK $CASE attempt $ATTEMPT"
            ok=1
            break
          fi
        fi
        log "FAIL $CASE attempt $ATTEMPT rc=$RC"
        cp -a "$BUILD" "$FAIL_ROOT/${CASE}_attempt${ATTEMPT}" 2>/dev/null || true
        pkill -f "bin/px4" 2>/dev/null || true
        pkill -f "[g]z sim" 2>/dev/null || true
        sleep 3
      done

      if [ "$ok" -eq 0 ]; then
        mkdir -p "$ARCH"
        echo "technical failure: no valid ULog/metrics after $MAX_ATTEMPTS attempts" \
            > "$ARCH/TECHNICAL_FAILURE.txt"
        log "TECHNICAL_FAILURE $CASE"
      fi
    done
  done
done

log "formal sweep finished"
if [ -f "$SCRIPT_DIR/verify_formal_runs.py" ]; then
  python3 "$SCRIPT_DIR/verify_formal_runs.py" --data-root "$DATA_ROOT" \
      > "$BUILD_ROOT/verification.log" 2>&1 || true
fi
if [ -f "$SCRIPT_DIR/summarize_formal.py" ]; then
  python3 "$SCRIPT_DIR/summarize_formal.py" --data-root "$DATA_ROOT" \
      > "$BUILD_ROOT/summary.log" 2>&1 || true
fi
log "verification and summary scripts finished"
