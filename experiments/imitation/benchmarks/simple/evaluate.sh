#!/usr/bin/env bash
# Run one level of an installed official SIMPLE evaluator against the policy server.
set -euo pipefail

if [[ $# -lt 4 || ${1:-} == --help ]]; then
  echo 'Usage: bash experiments/imitation/benchmarks/simple/evaluate.sh SIMPLE_ROOT TASK EPISODE_DIR OUTPUT_DIR [evaluator options]'
  [[ ${1:-} == --help ]] && exit 0
  exit 2
fi

simple_root=$(realpath "$1")
task=$2
episodes=$(realpath "$3")
output=$4
[[ "$output" == /* ]] || output="$PWD/$output"
shift 4

[[ -f "$simple_root/pyproject.toml" ]] || { echo 'Expected an installed SIMPLE checkout.' >&2; exit 2; }
[[ -d "$episodes" ]] || { echo "Episode directory not found: $episodes" >&2; exit 2; }
if [[ -e "$output" ]]; then
  echo "Choose a new output directory: $output already exists." >&2
  exit 2
fi

case "$task" in
  G1WholebodyBendPickMP-v0|G1WholebodyTabletopGraspMP-v0)
    evaluator=eval
    agent=psi0
    ;;
  G1Wholebody*Teleop-v0)
    evaluator=eval-decoupled-wbc
    agent=psi0_decoupled_wbc
    ;;
  *) echo "Unsupported SIMPLE task: $task" >&2; exit 2 ;;
esac

cd "$simple_root"
export TASK_NAME="$task"
exec uv run --no-sync "$evaluator" "simple/$task" "$agent" train \
  --data-format lerobot --data-dir "$episodes" --eval-dir "$output" \
  --host 127.0.0.1 --port "${BSP_SERVE_PORT:-21000}" --headless \
  --num-workers 1 --num-episodes 10 "$@"
