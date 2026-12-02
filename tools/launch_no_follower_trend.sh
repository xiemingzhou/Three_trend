#!/usr/bin/env bash
set -euo pipefail
set -o noclobber

if (( $# < 4 )); then
    printf 'Usage: bash %s PROJECTS TRAIN_PY QUEUE_DIR WINDOW [WINDOW ...]\n' "$0" >&2
    exit 2
fi
PROJECTS=$1
TRAIN_PY=$2
QUEUE_DIR=$3
shift 3
WINDOWS=("$@")
FULL="$PROJECTS/Three_trend_two_way_tpp_offline_center"
CACHE="$PROJECTS/Three_trend_cache/data"
BRANCH=ablation/offline-center-no-follower-trend
BASE=08bf7ca8c41d14bf20b05300bb4976f4da08894d

[[ $(git branch --show-current) == "$BRANCH" && -z $(git status --porcelain) ]]
git merge-base --is-ancestor "$BASE" HEAD
[[ -x "$TRAIN_PY" && -d "$QUEUE_DIR" && ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]]
printf 'branch=%s base=%s commit=%s python=%s gpu=%s\n' \
    "$BRANCH" "$BASE" "$(git rev-parse HEAD)" "$TRAIN_PY" "$CUDA_VISIBLE_DEVICES"

select_window() {
    BASELINE_COMMIT=$BASE
    case "$1" in
        twitter-1h)
            GRAPH=twitter_A_images_o3600_p259200
            BASELINE_SUFFIX=offline_top30_seed7_gpu3_20261126_220223
            CENTER_SUFFIX=id_v1
            BASELINE_COMMIT=6a38b8916b114fede705040ef2d312b0b8da0071
            ;;
        twitter-3h)
            GRAPH=twitter_A_images_o10800_p259200
            BASELINE_SUFFIX=top30_seed7_151_gpu4_20261130_192911
            CENTER_SUFFIX=20261130_192911
            ;;
        hashtag-1d)
            GRAPH=hashtag_o86400_p2419200
            BASELINE_SUFFIX=top30_seed7_158_gpu2_20261130_195821
            CENTER_SUFFIX=20261130_195821
            ;;
        hashtag-3d)
            GRAPH=hashtag_o259200_p2419200
            BASELINE_SUFFIX=top30_seed7_158_gpu5_20261130_205554
            CENTER_SUFFIX=20261130_205554
            ;;
        weibo-30m)
            GRAPH=weibo_o1800_p86400
            BASELINE_SUFFIX=top30_seed7_158_gpu2_20261130_011129
            CENTER_SUFFIX=id_v1
            ;;
        weibo-1h)
            GRAPH=weibo_o3600_p86400
            BASELINE_SUFFIX=top30_seed7_151_gpu2_20261130_190628
            CENTER_SUFFIX=20261130_190628
            ;;
        *) printf 'Unknown window: %s\n' "$1" >&2; return 2 ;;
    esac
    local time_window=${GRAPH##*_o}
    TO=${time_window%_p*}
    TP=${time_window##*_p}
    FOLLOWER="data/$GRAPH/follower_to${TO}_l6_v1.pkl"
    GLOBAL="data/$GRAPH/global_${TO}.pkl"
    TARGET="data/$GRAPH/future_to${TO}_tp${TP}_k7_v1.pkl"
    CENTER="$FULL/outputs/retrieval_centers/${GRAPH}_k7_top30_${CENTER_SUFFIX}.json"
    BASELINE="$FULL/outputs/${GRAPH}_k7_two_way_tpp0p13_${BASELINE_SUFFIX}"
}

check_inputs() {
    "$TRAIN_PY" -B - "$GRAPH" "$TO" "$TP" "$TARGET" "$FOLLOWER" "$GLOBAL" "$CENTER" \
        "$BASELINE" "$BASELINE_COMMIT" <<'PY'
import json
from pathlib import Path
import pickle
import sys

from data_processing.follower_bins import precise_id
from data_processing.future_labels import FutureLabelIndex, check_future_bins, file_source
from data_processing.image_preprocessing import IMAGE_METADATA, read_image_preprocessing
from data_processing.retrieval_center import CACHE_IDENTITY_KEY, SPLITS, load_retrieval_centers


def require(condition, message):
    if not condition:
        raise SystemExit(message)


graph, to, tp, target, follower, global_cache, center, baseline, commit = sys.argv[1:]
graph = Path('data') / graph
target, follower, global_cache, center, baseline = map(Path, (target, follower, global_cache, center, baseline))
run = json.loads((baseline / 'run_config.json').read_text())
report = json.loads((baseline / 'report.json').read_text())
require(run['commit'] == report['commit'] == commit and report['status'] == 'COMPLETE' and report['test'],
        'Expected complete baseline run and commit')
require(run['route'] == 'variational' and run['model_config']['fusion'] == 'observed-follower'
        and run['model_config']['include_follower'] and run['model_config']['retrieval_center_enabled']
        and run['model_config']['attribute_graph_direction'] == 'bidirectional'
        and run['model_config']['observed_otreg_strength'] == .1
        and run['model_config']['rtol'] == 1e-5 and run['model_config']['atol'] == 1e-7,
        'Baseline model configuration differs')
require(run['training_config'] == {'batch_size': 64, 'lr': .001, 'weight_decay': 1e-6, 'clip_norm': 5.,
                                  'patience': 10, 'seed': 7, 'max_seq': 100}
        and run['objective_weights'] == {'kl_beta': .4, 'mse_beta': .5, 'tpp_beta': .13},
        'Baseline training recipe differs')

with target.open('rb') as handle:
    index = FutureLabelIndex(pickle.load(handle))
task = index.config
check_future_bins(task, 7)
require(task == run['task_config'] and task['observation_seconds'] == int(to) and task['prediction_seconds'] == int(tp),
        'Baseline task or window differs')
identity = {'raw_sha256': index.source['sha256'], 'raw_bytes': index.source['bytes'],
            'target_config_sha256': index.payload['config_sha256']}
paths = {'target': target, 'follower': follower, 'global': global_cache}
if read_image_preprocessing(graph, index.source, task, 100) is not None:
    paths['image_preprocessing'] = graph / IMAGE_METADATA
paths.update({f'graph_{split}': graph / f'{split}_t{to}_s100.pkl' for split in SPLITS})
for key, path in paths.items():
    source = file_source(path)
    identity[key] = {name: source[name] for name in ('sha256', 'bytes')}
    require(identity[key] == run['data_identity'].get(key), f'Baseline fingerprint differs for {path}')
centers, identity[CACHE_IDENTITY_KEY] = load_retrieval_centers(center, task, identity)
require(identity == run['data_identity'] == report['data_identity'], 'Baseline input fingerprints differ')

with global_cache.open('rb') as handle:
    _, _, mapping, _ = pickle.load(handle)
ids = {split: set() for split in SPLITS}
for cid, row in mapping.items():
    ids[row[2]].add(precise_id(cid))
require(sum(map(len, ids.values())) == len(mapping), 'Duplicate raw cascade IDs in global mapping')
for split in SPLITS:
    require(ids[split] == set(centers[split]), f'Raw cascade IDs differ for {split}')
    require(ids[split] <= index.records.keys(), f'Future labels missing for {split}')
predictions = json.loads((baseline / 'test_predictions.json').read_text())
predicted_ids = {row['raw_cascade_id'] for row in predictions}
require(predicted_ids == ids['test'] and len(predictions) == len(predicted_ids), 'Baseline test IDs differ')
require(all(row['target_popularity'] == index[row['raw_cascade_id']]['future_increment'] for row in predictions),
        'Baseline test labels differ')
print(json.dumps({'baseline': str(baseline), 'baseline_commit': commit, 'center': str(center.resolve()),
                  'raw_cascade_counts': {split: len(ids[split]) for split in SPLITS}, 'data_identity': identity}))
PY
}

for window in "${WINDOWS[@]}"; do
    select_window "$window"
    RUN="$QUEUE_DIR/${GRAPH}_k7_no_follower_trend_tpp0p13_top30_seed7"
    LOG="$RUN.log"
    printf 'START window=%s output=%s log=%s\n' "$window" "$RUN" "$LOG"
    if ! (
        if [[ ! "data/$GRAPH" -ef "$CACHE/$GRAPH" ]]; then
            printf 'Graph cache link differs: data/%s should point to %s/%s\n' "$GRAPH" "$CACHE" "$GRAPH" >&2
            exit 1
        fi
        check_inputs &&
        "$TRAIN_PY" -B -u tools/train_trends.py \
            --graph-data "$GRAPH" --global-cache "$GLOBAL" --follower-cache "$FOLLOWER" \
            --target-cache "$TARGET" --future-bins 7 --retrieval-center-cache "$CENTER" \
            --route variational --fusion observed-follower --tpp-beta 0.13 --seed 7 \
            --batch-size 64 --device cuda:0 --log-every 25 --max-seq 100 --patience 10 \
            --lr 0.001 --weight-decay 0.000001 --clip-norm 5 --kl-beta 0.4 --mse-beta 0.5 \
            --attribute-graph-direction bidirectional --observed-otreg-strength 0.1 \
            --future-ode-rtol 1e-5 --future-ode-atol 1e-7 --epochs 50 --output "$RUN" &&
        [[ -s "$RUN/report.json" && -s "$RUN/test_predictions.json" ]]
    ) > "$LOG" 2>&1; then
        printf 'FAILED window=%s log=%s\n' "$window" "$LOG" >&2
        exit 1
    fi
    printf 'COMPLETE window=%s report=%s/report.json\n' "$window" "$RUN"
done
printf 'QUEUE_COMPLETE output=%s\n' "$QUEUE_DIR"
