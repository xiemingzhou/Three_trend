#!/usr/bin/env bash
set -euo pipefail
set -o noclobber

if (( $# < 7 )); then
    printf 'Usage: %s PROJECTS TRAIN_PY QUEUE_DIR COMMIT MODE GROUP WINDOW [WINDOW ...]\n' "$0" >&2
    exit 2
fi
PROJECTS=$1
TRAIN_PY=$2
QUEUE=$3
COMMIT=$4
MODE=$5
GROUP=$6
shift 6
BASE=08bf7ca8c41d14bf20b05300bb4976f4da08894d
HELPER=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)/official_inputs.py
VIT_REVISION=b4569560a39a0f1af58e3ddaf17facf20ab919b0
QWEN_REVISION=5cf2132abc99cad020ac570b19d031efec650f2b
NO_IMAGE_RERUN=${ENCODER_NO_IMAGE_RERUN:-0}

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

case "$GROUP" in
  06) BRANCH=ablation/offline-center-bert-vit; NAME=bert_vit; KIND=image; REVISION=$VIT_REVISION ;;
  07) BRANCH=ablation/offline-center-qwen-clip; NAME=qwen_clip; KIND=text; REVISION=$QWEN_REVISION ;;
  08) BRANCH=ablation/offline-center-qwen-vit; NAME=qwen_vit ;;
  *) fail "Invalid group: $GROUP" ;;
esac
[[ "$MODE" == train || "$MODE" == cuda-smoke || ( "$MODE" == extract && "$GROUP" != 08 ) ]] ||
    fail "Invalid mode '$MODE' for group $GROUP"
ACTUAL_BRANCH=$(git branch --show-current) || fail 'Cannot read the current Git branch'
ACTUAL_COMMIT=$(git rev-parse HEAD) || fail 'Cannot read the current Git commit'
[[ "$ACTUAL_BRANCH" == "$BRANCH" ]] || fail "Expected branch $BRANCH, got $ACTUAL_BRANCH"
[[ "$COMMIT" == "$ACTUAL_COMMIT" ]] || fail "Expected commit $COMMIT, got $ACTUAL_COMMIT"
GIT_STATUS=$(git --no-optional-locks status --porcelain) || fail 'Cannot check the Git working tree'
[[ -z "$GIT_STATUS" ]] || fail "Git working tree has local changes: $GIT_STATUS"
git merge-base --is-ancestor "$BASE" HEAD || fail "Missing base commit $BASE"
[[ -r "$HELPER" ]] || fail "Input preflight script is unreadable: $HELPER"
[[ -x "$TRAIN_PY" ]] || fail "Training Python is not executable: $TRAIN_PY"
[[ -d "$QUEUE" ]] || fail "Queue directory is missing: $QUEUE"
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || fail 'Set CUDA_VISIBLE_DEVICES to a single physical GPU index'

for window in "$@"; do
    [[ "$window" =~ ^(twitter-3h|hashtag-1d|weibo-30m)$ ]] ||
        fail "Unsupported window '$window' for group $GROUP. Use twitter-3h, hashtag-1d or weibo-30m."
    if [[ "$window" == weibo-30m && "$GROUP" != 07 && ( "$NO_IMAGE_RERUN" != 1 || "$MODE" == extract ) ]]; then
        fail "Group $GROUP reuses the corresponding text-only result for weibo-30m"
    fi
done

if [[ "$MODE" == extract ]]; then
    EXTRACTION_BATCH=${EXTRACTION_BATCH:-8}
    [[ -x "${ENCODER_PY:-}" ]] || fail 'Set ENCODER_PY to an executable extraction Python'
    [[ -d "${SNAPSHOT:-}" && ${SNAPSHOT##*/} == "$REVISION" ]] ||
        fail "SNAPSHOT must name the local encoder revision $REVISION"
    [[ "$EXTRACTION_BATCH" =~ ^[1-9][0-9]*$ ]] || fail "Invalid EXTRACTION_BATCH: $EXTRACTION_BATCH"
fi
printf 'group=%s mode=%s branch=%s commit=%s gpu=%s windows=%s\n' \
    "$GROUP" "$MODE" "$BRANCH" "$ACTUAL_COMMIT" "$CUDA_VISIBLE_DEVICES" "$*"

run_window() {
    local window=$1 base graph target follower global center dataset cached image text
    local -a fields cache_args common train verify rerun_args=()
    if [[ "$window" == weibo-30m && "$GROUP" != 07 ]]; then
        rerun_args=(--allow-no-image-rerun)
    fi
    base=$("$TRAIN_PY" -B "$HELPER" fields --projects "$PROJECTS" --variant "$GROUP" --window "$window" "${rerun_args[@]}") || return
    mapfile -t fields <<< "$base"
    if [[ ${#fields[@]} != 5 ]]; then
        printf 'ERROR: expected five input paths for %s, got %s\n' "$window" "${#fields[@]}" >&2
        return 2
    fi
    graph=${fields[0]}
    target=${fields[1]}
    follower=${fields[2]}
    global=${fields[3]}
    center=${fields[4]}
    dataset=${graph%%_*}
    cached="$PROJECTS/Three_trend_cache/data/$graph"
    "$TRAIN_PY" -B "$HELPER" preflight --projects "$PROJECTS" --variant "$GROUP" --window "$window" "${rerun_args[@]}" || return

    image="$PROJECTS/Three_trend_bert_vit/outputs/content_features/image/$graph"
    text="$PROJECTS/Three_trend_qwen_clip/outputs/content_features/text/$graph"
    verify=(--graph-dir "$cached" --global-cache "$global" --target-cache "$target" --max-seq 100)
    if [[ "$MODE" == extract ]]; then
        local out=$image
        if [[ "$KIND" == text ]]; then out=$text; fi
        if [[ ! -e "$out" && ! -L "$out" ]]; then
            "$ENCODER_PY" -B -u tools/prepare_content_features.py --kind "$KIND" "${verify[@]}" \
                --dataset "$dataset" --raw "$cached/datasets.pkl" --revision "$REVISION" --snapshot "$SNAPSHOT" \
                --device cuda:0 --batch-size "$EXTRACTION_BATCH" --output "$out" || return
        fi
        "$TRAIN_PY" -B -u tools/prepare_content_features.py --kind "$KIND" "${verify[@]}" \
            --revision "$REVISION" --verify-cache "$out"
        return
    fi

    cache_args=("${rerun_args[@]}")
    if [[ "$GROUP" != 07 && ${#rerun_args[@]} -eq 0 ]]; then
        "$TRAIN_PY" -B -u tools/prepare_content_features.py --kind image "${verify[@]}" \
            --revision "$VIT_REVISION" --verify-cache "$image" || return
        cache_args+=(--image-feature-cache "$image")
    fi
    if [[ "$GROUP" != 06 ]]; then
        "$TRAIN_PY" -B -u tools/prepare_content_features.py --kind text "${verify[@]}" \
            --revision "$QWEN_REVISION" --verify-cache "$text" || return
        cache_args+=(--text-feature-cache "$text")
    fi
    common=(--graph-data "$cached" --target-cache "$target" --global-cache "$global" --follower-cache "$follower"
            --retrieval-center-cache "$center" --future-bins 8 --device cuda:0 "${cache_args[@]}")
    train=(--route variational --fusion observed-follower --seed 7 --tpp-beta .13 --mse-beta .5 --kl-beta .4
           --batch-size 64 --max-seq 100 --patience 10 --lr .001 --weight-decay .000001 --clip-norm 5
           --attribute-graph-direction bidirectional --observed-otreg-strength .1
           --future-ode-rtol 1e-5 --future-ode-atol 1e-7 --log-every 25)
    if [[ "$MODE" == cuda-smoke ]]; then
        "$TRAIN_PY" -B -u tools/train_trends.py "${common[@]}" "${train[@]}" --epochs 1 --skip-test --output "$RUN" || return
        "$TRAIN_PY" -B -u tools/train_trends.py "${common[@]}" "${train[@]}" --epochs 2 --skip-test --resume "$RUN/last.pth" || return
        "$TRAIN_PY" -B -u tools/compare_prior_inference.py "${common[@]}" --checkpoint "$RUN/best.pth" \
            --strategy fixed_single --split valid --output "${RUN}_valid_recheck" || return
        [[ -s "${RUN}_valid_recheck/report.json" ]]
        return
    fi
    "$TRAIN_PY" -B -u tools/train_trends.py "${common[@]}" "${train[@]}" --epochs 50 --output "$RUN" || return
    [[ -s "$RUN/report.json" && -s "$RUN/test_predictions.json" ]]
}

for window in "$@"; do
    RUN="$QUEUE/${window}_${GROUP}_${NAME}_${MODE}_k8_top30_tpp0p13_seed7"
    LOG="$RUN.log"
    printf 'START window=%s output=%s log=%s\n' "$window" "$RUN" "$LOG"
    if ! run_window "$window" > "$LOG" 2>&1; then
        printf 'FAILED window=%s log=%s\n' "$window" "$LOG" >&2
        exit 1
    fi
    printf 'COMPLETE window=%s log=%s\n' "$window" "$LOG"
done
printf 'QUEUE_COMPLETE mode=%s output=%s\n' "$MODE" "$QUEUE"
