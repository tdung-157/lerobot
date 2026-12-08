#!/usr/bin/env bash
# Run the multitask DiT stack on one PC: policy server, OpenPI robot client, web dashboard.
# Usage: stack_dit.sh {server|mock|robot|stop|status}
#   server  load the model (GPU)         mock   simulated robot + dashboard on port 8081
#   robot   real robot + dashboard :8080 stop   stop what this script started
# "robot" only connects. Nothing moves until you press Start or Home on the web page.
# Same ports as the FineART stack.sh: run `stack.sh stop` there first.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
ROOT="$PWD"                                              # this checkout: the DiT policy code
EVAL="$(realpath "${EVAL_ROOT:-$ROOT/../lerobot}")"      # checkout holding custom_astribot/eval_web + bringup
OPENPI="$(realpath "${OPENPI_ROOT:-$ROOT/../openpi}")"; RL="$(realpath "${OPENPI_RL_ROOT:-$ROOT/../openpi-rl}")"
MODEL="${MODEL:-$ROOT/../models/astri_serve_gendata_0812}"
ROBOT_CONFIG="${ROBOT_CONFIG:-$EVAL/outputs/astribot-bringup/robot.yaml}"
# The dashboard's Sequence mode lists the dataset's subtasks (meta/subtasks.json) in this order.
DATASET="${DATASET:-$ROOT/../data/gen_astri_serv_data}"
WEB_ARGS=(--policy-name "Multitask DiT")
if [[ -f "$DATASET/meta/subtasks.json" ]]; then
    WEB_ARGS+=(--subtasks "$(realpath "$DATASET")")
else
    echo "No $DATASET/meta/subtasks.json: the dashboard runs without Sequence mode (set DATASET)." >&2
fi
export PYTHONPATH="$RL:$OPENPI/packages/openpi-client/src"
unit() { # name, working dir, extra systemd-run args..., -- command...
    local name="$1" dir="$2"; shift 2
    systemctl --user reset-failed "$name" 2>/dev/null || true
    systemd-run --user --quiet --unit="$name" --working-directory="$dir" -p TimeoutStopSec=40 "$@"
}
case "${1:-}" in
server)
    unit dit-server "$ROOT" -p MemoryMax=24G -E HF_HUB_OFFLINE=1 -E "PATH=$PATH" -- \
        uv run --locked --extra multi_task_dit --extra dataset \
        --with 'websockets>=14,<18' --with 'msgpack>=1.1,<2' \
        python -m custom_astribot.serve_dit --checkpoint "$MODEL" --openpi-root "$OPENPI" --device cuda ;;
mock)
    unit dit-mock-client "$EVAL" -E "PYTHONPATH=$PYTHONPATH" -- "$OPENPI/.venv/bin/python" -m rl.robot_client \
        --config custom_astribot/eval_web/robot.yaml --run-dir "$EVAL/outputs/astribot-dit-mock-eval"
    unit dit-mock-web "$EVAL" -E "PATH=$PATH" -- uv run --no-sync python -m custom_astribot.eval_web \
        --run-dir "$EVAL/outputs/astribot-dit-mock-eval" --port 8081 "${WEB_ARGS[@]}" ;;
robot)
    # shellcheck disable=SC2016
    unit dit-robot-client "$EVAL" -E "RL_PATH=$PYTHONPATH" -E "CFG=$ROBOT_CONFIG" -- /bin/bash -c '
        source /opt/ros/humble/setup.bash
        source outputs/astribot-bringup/install/local_setup.bash
        export ROS_DOMAIN_ID=25 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
        export PYTHONPATH="$RL_PATH:$PYTHONPATH"
        exec /usr/bin/python3 -m rl.robot_client --backend ros2_astribot --config "$CFG" \
            --run-dir "$PWD/outputs/astribot-dit-eval"'
    unit dit-web "$EVAL" -E "PATH=$PATH" -- uv run --no-sync python -m custom_astribot.eval_web \
        --run-dir "$EVAL/outputs/astribot-dit-eval" --robot-url http://127.0.0.1:8021 "${WEB_ARGS[@]}" ;;
stop)
    # Client first: on exit it tells the robot to hold its current position.
    for u in dit-robot-client dit-mock-client dit-web dit-mock-web dit-server; do
        systemctl --user stop "$u" 2>/dev/null || true
    done ;;
status)
    systemctl --user list-units --all 'dit-*' --no-pager ;;
*) sed -n '2,7p' "$0"; exit 2 ;;
esac
