#!/bin/bash
# Run the headless TrackDLO synthetic-rope demo and print "[demo] RESULT: PASS|FAIL".
# Outputs (errors.csv, overlay PNGs) go to $TRACKDLO_DEMO_OUT (default: a new temp dir).
set -o pipefail
source /opt/ros/noetic/setup.bash
source "${DEVEL}/setup.bash"
export TRACKDLO_DEMO_OUT="${TRACKDLO_DEMO_OUT:-$(mktemp -d -t trackdlo_demo_XXXX)}"
export ROS_HOME="${ROS_HOME:-$(mktemp -d -t ros_home_XXXX)}"
LOG="${TRACKDLO_DEMO_OUT}/roslaunch.log"
timeout 900 roslaunch trackdlo synthetic_demo.launch "$@" 2>&1 | tee "${LOG}" \
  | grep --line-buffered -E '^\[demo\]|Received camera projection|ERROR|Error|Traceback'
grep -E "Avg (tracking step|total)" "${LOG}" | tail -2 | sed -e "s/\x1b\[[0-9;]*m//g" -e "s/^/[demo] tracker timing: /"
if grep -q '\[demo\] RESULT: PASS' "${LOG}"; then exit 0; fi
grep -q '\[demo\] RESULT:' "${LOG}" || echo "[demo] RESULT: FAIL (demo did not finish; see ${LOG})"
exit 1
