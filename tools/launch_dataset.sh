#!/usr/bin/env bash
# One explicit stage per invocation. All long jobs have a new log and PID.
set -euo pipefail
ACTION=${1:?Usage: launch_dataset.sh inspect|prepare|validate|train|summarize twitter|weibo|hashtag [observation_seconds]}
DATASET=${2:?Missing dataset}
OBSERVATION=${3:-}
TT_FUTURE_BINS=${TT_FUTURE_BINS:-7}
[[ "$TT_FUTURE_BINS" =~ ^[1-9][0-9]*$ ]] || { echo "TT_FUTURE_BINS must be positive" >&2; exit 2; }
CACHE_SUFFIX=""
if [[ "$TT_FUTURE_BINS" != 7 ]]; then CACHE_SUFFIX="_k$TT_FUTURE_BINS"; fi
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
case "$ACTION" in inspect|prepare|validate|train|summarize) ;; *) echo 'Unknown action' >&2; exit 1 ;; esac
case "$DATASET" in twitter|weibo|hashtag) ;; *) echo 'Unknown dataset' >&2; exit 1 ;; esac
: "${PYTHON_BIN:?Set an absolute existing Python executable}"
[[ "$PYTHON_BIN" = /* && -x "$PYTHON_BIN" ]] || { echo 'Invalid PYTHON_BIN' >&2; exit 1; }
: "${TT_OUTPUT_BASE:=$ROOT/outputs}"
[[ "$TT_OUTPUT_BASE" = /* ]] || { echo 'TT_OUTPUT_BASE must be absolute' >&2; exit 1; }
if [[ "$ACTION" != inspect ]]; then
  : "${OBSERVATION:?Missing observation seconds}"
  : "${TT_PREDICTION:?Set prediction cutoff in seconds}"
  : "${TT_CACHE:=$ROOT/data/${DATASET}_o${OBSERVATION}_p${TT_PREDICTION}${CACHE_SUFFIX}}"
  [[ "$TT_CACHE" = /* ]] || { echo 'TT_CACHE must be absolute' >&2; exit 1; }
fi
mkdir -p "$TT_OUTPUT_BASE"
RUN="$TT_OUTPUT_BASE/${DATASET}_o${OBSERVATION:-all}_p${TT_PREDICTION:-all}${CACHE_SUFFIX}_${ACTION}_seed7_$(date +%Y%m%d_%H%M%S)_$$"
[[ ! -e "$RUN" && ! -e "$RUN.log" && ! -e "$RUN.pid" ]] || { echo 'Output exists' >&2; exit 1; }
COMMAND=("$PYTHON_BIN" -B -u tools/prepare_dataset.py "$ACTION" --dataset "$DATASET" --future-bins "$TT_FUTURE_BINS" --output "$RUN")
if [[ "$ACTION" != inspect ]]; then
  COMMAND+=(--observation "$OBSERVATION" --prediction "$TT_PREDICTION" --output-data "$TT_CACHE")
fi
case "$ACTION" in
  inspect|prepare)
    : "${TT_RAW:?Set the frozen original datasets.pkl path}"
    [[ "$TT_RAW" = /* ]] || { echo 'TT_RAW must be absolute' >&2; exit 1; }
    COMMAND+=(--raw "$TT_RAW")
    if [[ "$DATASET" == hashtag && "$ACTION" == inspect ]]; then
      COMMAND+=(--photos "${TT_PHOTOS:?Set TT_PHOTOS to the downloaded Hashtag photos directory}")
    fi
    if [[ "$ACTION" == prepare ]]; then
      : "${TT_AUDIT_REPORT:?Set report.json from successful inspect}"
      COMMAND+=(--audit-report "$TT_AUDIT_REPORT")
      [[ "$DATASET" != twitter ]] || COMMAND+=(--reference-data "${TT_REFERENCE_DATA:?Set original Twitter A cache directory}")
    fi
    ;;
  validate) COMMAND+=(--device "${TT_DEVICE:-cuda:0}") ;;
  train)
    : "${TT_VALIDATION_REPORT:?Set report.json from successful validate}"
    COMMAND+=(--validation-report "$TT_VALIDATION_REPORT" --device "${TT_DEVICE:-cuda:0}")
    ;;
  summarize)
    : "${TT_RUN_DIR:?Set the original completed training directory}"
    COMMAND+=(--run-dir "$TT_RUN_DIR")
    ;;
esac
export PYTHONDONTWRITEBYTECODE=1
setsid nohup "${COMMAND[@]}" > "$RUN.log" 2>&1 < /dev/null &
JOB_PID=$!
printf '%s\n' "$JOB_PID" > "$RUN.pid"
printf 'ACTION=%s\nPID=%s\nOUTPUT=%s\nLOG=%s.log\n' "$ACTION" "$JOB_PID" "$RUN" "$RUN"
if [[ "$ACTION" == prepare ]]; then printf 'CACHE=%s\n' "$TT_CACHE"; fi
printf "查看：tail -n 60 -f '%s.log'\n" "$RUN"
printf '本脚本不等待完成，也不自动启动下一阶段。\n'
