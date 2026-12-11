#!/usr/bin/env bash
set -euo pipefail
set -o noclobber

if (( $# < 7 )); then
    printf 'Usage: %s PROJECTS TRAIN_PY QUEUE_DIR COMMIT MODE VARIANT WINDOW [WINDOW ...]\n' "$0" >&2
    exit 2
fi
PROJECTS=$1
TRAIN_PY=$2
QUEUE_DIR=$3
EXPECTED=$4
MODE=$5
VARIANT=$6
shift 6
BASE=08bf7ca8c41d14bf20b05300bb4976f4da08894d
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
INPUTS="$SCRIPT_DIR/official_inputs.py"

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

case "$VARIANT" in
    02) BRANCH=ablation/offline-center-gru-observation; SUFFIX=gru_observation_tpp0_top30 ;;
    04) BRANCH=ablation/no-retrieval-no-future; SUFFIX=no_retrieval_no_future_tpp0p13 ;;
    09) BRANCH=ablation/offline-center-qwen3-vl-2b; SUFFIX=qwen3_vl_2b_tpp0p13_top30 ;;
    *) fail "Unknown variant: $VARIANT" ;;
esac
[[ "$MODE" == train || "$MODE" == cuda-smoke || ( "$MODE" == extract && "$VARIANT" == 09 ) ]] ||
    fail "Invalid mode '$MODE' for variant $VARIANT"
ACTUAL_BRANCH=$(git branch --show-current) || fail 'Cannot read the current Git branch'
ACTUAL_COMMIT=$(git rev-parse HEAD) || fail 'Cannot read the current Git commit'
[[ "$ACTUAL_BRANCH" == "$BRANCH" ]] || fail "Expected branch $BRANCH, got $ACTUAL_BRANCH"
[[ "$EXPECTED" == "$ACTUAL_COMMIT" ]] || fail "Expected commit $EXPECTED, got $ACTUAL_COMMIT"
GIT_STATUS=$(git --no-optional-locks status --porcelain) || fail 'Cannot check the Git working tree'
[[ -z "$GIT_STATUS" ]] || fail "Git working tree has local changes: $GIT_STATUS"
git merge-base --is-ancestor "$BASE" HEAD || fail "Missing base commit $BASE"
[[ -x "$TRAIN_PY" ]] || fail "Training Python is not executable: $TRAIN_PY"
[[ -r "$INPUTS" ]] || fail "Input preflight script is unreadable: $INPUTS"
[[ -d "$QUEUE_DIR" ]] || fail "Queue directory is missing: $QUEUE_DIR"
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || fail 'Set CUDA_VISIBLE_DEVICES to a single physical GPU index'

for window in "$@"; do
    [[ "$window" =~ ^(twitter-(1h|3h)|weibo-(30m|1h)|hashtag-(1d|3d))$ ]] ||
        fail "Unknown window '$window'"
    if [[ "$VARIANT" == 09 && ! "$window" =~ ^(twitter-3h|weibo-30m|hashtag-1d)$ ]]; then
        fail "Unsupported window '$window' for group 09. Use twitter-3h, hashtag-1d or weibo-30m."
    fi
done

OUTPUT_BINS=7
if [[ "$VARIANT" == 09 ]]; then
    OUTPUT_BINS=8
    [[ ${QWEN_REVISION:-} =~ ^[0-9a-f]{40}$ ]] || fail 'Set QWEN_REVISION to the full encoder commit SHA'
    QWEN_CACHE_SET=${QWEN_CACHE_SET:-default}
    [[ "$QWEN_CACHE_SET" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]] || fail "Invalid QWEN_CACHE_SET: $QWEN_CACHE_SET"
    if [[ "$MODE" == extract ]]; then
        [[ -x "${QWEN_PY:-}" ]] || fail 'Set QWEN_PY to an executable extraction Python'
        [[ -d "${QWEN_SNAPSHOT:-}" && ${QWEN_SNAPSHOT##*/} == "$QWEN_REVISION" ]] ||
            fail "QWEN_SNAPSHOT must name the local encoder revision $QWEN_REVISION"
        QWEN_BATCH_SIZE=${QWEN_BATCH_SIZE:-4}
        [[ "$QWEN_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || fail "Invalid QWEN_BATCH_SIZE: $QWEN_BATCH_SIZE"
    fi
fi
printf 'mode=%s variant=%s branch=%s base=%s commit=%s python=%s gpu=%s windows=%s\n' \
    "$MODE" "$VARIANT" "$BRANCH" "$BASE" "$ACTUAL_COMMIT" "$TRAIN_PY" "$CUDA_VISIBLE_DEVICES" "$*"

run_window() {
    local window=$1 resolved graph target follower global center cached joint dataset
    local graph_input future_bins
    local -a fields common train evaluate
    resolved=$("$TRAIN_PY" -B "$INPUTS" fields --projects "$PROJECTS" --window "$window" --variant "$VARIANT") || return
    mapfile -t fields <<< "$resolved"
    if [[ ${#fields[@]} != 5 ]]; then
        printf 'ERROR: expected five input paths for %s, got %s\n' "$window" "${#fields[@]}" >&2
        return 2
    fi
    graph=${fields[0]}
    target=${fields[1]}
    follower=${fields[2]}
    global=${fields[3]}
    center=${fields[4]}
    cached="$PROJECTS/Three_trend_cache/data/$graph"
    graph_input=$graph
    future_bins=7
    if [[ "$VARIANT" == 09 ]]; then
        graph_input=$cached
        future_bins=8
    fi
    "$TRAIN_PY" -B "$INPUTS" preflight --projects "$PROJECTS" --window "$window" --variant "$VARIANT" || return

    if [[ "$VARIANT" == 09 ]]; then
        joint="$PWD/outputs/joint_content/$QWEN_REVISION/$QWEN_CACHE_SET/$graph"
        if [[ "$MODE" == extract && ! -e "$joint" && ! -L "$joint" ]]; then
            dataset=${graph%%_*}
            "$QWEN_PY" -B -u tools/prepare_joint_content.py \
                --dataset "$dataset" --graph-dir "$cached" --raw "$cached/datasets.pkl" \
                --global-cache "$global" --target-cache "$target" --output "$joint" \
                --model-path "$QWEN_SNAPSHOT" --revision "$QWEN_REVISION" \
                --max-seq 100 --batch-size "$QWEN_BATCH_SIZE" --device cuda:0 || return
        fi
        "$TRAIN_PY" -B -u tools/prepare_joint_content.py --graph-dir "$cached" \
            --global-cache "$global" --target-cache "$target" --max-seq 100 \
            --revision "$QWEN_REVISION" --verify-cache "$joint" || return
        if [[ "$MODE" == extract ]]; then
            printf 'joint_content=%s\n' "$joint"
            return
        fi
    fi

    common=(--graph-data "$graph_input" --global-cache "$global" --follower-cache "$follower"
            --target-cache "$target" --future-bins "$future_bins" --fusion observed-follower --seed 7
            --batch-size 64 --device cuda:0 --log-every 25 --max-seq 100 --patience 10
            --lr 0.001 --weight-decay 0.000001 --clip-norm 5
            --attribute-graph-direction bidirectional)
    case "$VARIANT" in
        02) train=(--route variational --tpp-beta 0 --observed-otreg-strength 0) ;;
        04) train=(--route deterministic --tpp-beta 0.13 --observed-otreg-strength 0.1) ;;
        09) train=(--route variational --tpp-beta 0.13 --observed-otreg-strength 0.1 --joint-content-cache "$joint") ;;
    esac
    if [[ "$VARIANT" == 02 || "$VARIANT" == 09 ]]; then
        train+=(--retrieval-center-cache "$center" --kl-beta 0.4 --mse-beta 0.5
                --future-ode-rtol 1e-5 --future-ode-atol 1e-7)
    fi
    if [[ "$MODE" == cuda-smoke ]]; then
        "$TRAIN_PY" -B -u tools/train_trends.py "${common[@]}" "${train[@]}" --skip-test --epochs 1 --output "$RUN" || return
        "$TRAIN_PY" -B -u tools/train_trends.py "${common[@]}" "${train[@]}" --skip-test --epochs 2 --resume "$RUN/last.pth" || return
        if [[ "$VARIANT" == 04 ]]; then
            evaluate=(tools/evaluate_condition_popularity.py)
        else
            evaluate=(tools/compare_prior_inference.py --strategy fixed_single --retrieval-center-cache "$center")
            if [[ "$VARIANT" == 09 ]]; then evaluate+=(--joint-content-cache "$joint"); fi
        fi
        "$TRAIN_PY" -B -u "${evaluate[@]}" --graph-data "$graph_input" --global-cache "$global" \
            --follower-cache "$follower" --target-cache "$target" --future-bins "$future_bins" --device cuda:0 \
            --checkpoint "$RUN/best.pth" --split valid --output "${RUN}_valid_recheck" || return
        [[ -s "${RUN}_valid_recheck/report.json" ]]
        return
    fi
    "$TRAIN_PY" -B -u tools/train_trends.py "${common[@]}" "${train[@]}" --epochs 50 --output "$RUN" || return
    [[ -s "$RUN/report.json" && -s "$RUN/test_predictions.json" ]]
}

for window in "$@"; do
    RUN="$QUEUE_DIR/${window}_k${OUTPUT_BINS}_${SUFFIX}_seed7"
    LOG="$RUN.log"
    printf 'START window=%s path=%s log=%s\n' "$window" "$RUN" "$LOG"
    if ! run_window "$window" > "$LOG" 2>&1; then
        printf 'FAILED window=%s mode=%s log=%s\n' "$window" "$MODE" "$LOG" >&2
        exit 1
    fi
    printf 'COMPLETE window=%s mode=%s log=%s\n' "$window" "$MODE" "$LOG"
done
printf 'QUEUE_COMPLETE mode=%s path=%s\n' "$MODE" "$QUEUE_DIR"
