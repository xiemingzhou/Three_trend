#!/usr/bin/env bash
set -euo pipefail

MODEL=${1:?用法 run_native_baseline.sh concat|vnoip TW1|TW3|WB05|WB1|HT1|HT3 GPU编号}
TASK=${2:?请输入任务编号}
GPU=${3:?请输入 GPU 编号}
ADAPTER=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

if [[ -z ${PERSONAL:-} ]]; then
    for mount in /mnt/network_data /mnt/share; do
        candidate="$mount/personal_space/xiemingzhou"
        if [[ -d "$candidate/projects" && -x ${PY:-"$candidate/envs/xmz_concat/bin/python"} ]]; then
            PERSONAL=$candidate
            break
        fi
    done
fi
: "${PERSONAL:?请设置当前服务器的个人目录}"
PROJECTS="$PERSONAL/projects"
PY=${PY:-"$PERSONAL/envs/xmz_concat/bin/python"}

case "$TASK" in
    TW1)
        TO=3600 TP=259200 RECIPE=twitter1d
        CACHE="$PROJECTS/Three_trend_2/data/twitter_A_images_o3600_p259200"
        RAW="$PROJECTS/Three_trend/data/twitter_A_images/datasets.pkl"
        ;;
    TW3)
        TO=10800 TP=259200 RECIPE=twitter1d
        CACHE="$PROJECTS/Three_trend/data/twitter_A_images_o10800_p259200"
        RAW="$PROJECTS/Three_trend/data/twitter_A_images/datasets.pkl"
        ;;
    WB05|WB1)
        if [[ $TASK = WB05 ]]; then TO=1800; else TO=3600; fi
        TP=86400 RECIPE=$TASK
        CACHE="$PROJECTS/Three_trend_weibo/data/weibo_o${TO}_p${TP}"
        RAW="$CACHE/datasets.pkl"
        ;;
    HT1)
        TO=86400 TP=2419200 RECIPE=twitter1d
        CACHE="$PROJECTS/Three_trend_hashtag/data/hashtag_o86400_p2419200_158_20261115_200557_3697795"
        RAW="$PROJECTS/Three_trend/data/hashtag_cleaned_20261113_053954_2173262/datasets.pkl"
        ;;
    HT3)
        TO=259200 TP=2419200 RECIPE=twitter2d
        CACHE="$PROJECTS/Three_trend_hashtag/data/hashtag_o259200_p2419200_retry_20261115_203849_3395487"
        RAW="$PROJECTS/Three_trend/data/hashtag_cleaned_20261113_053954_2173262/datasets.pkl"
        ;;
    *) echo "未知任务 $TASK" >&2; exit 2 ;;
esac

case "$MODEL" in
    concat)
        CODE=${NATIVE_REPO:-"$PROJECTS/ConCat_three_trend_native/ConCat-main"}
        case "$RECIPE" in
            twitter1d) preset=(--max_events=10000 --tpp_hdims=32) ;;
            twitter2d) preset=(--max_events=10000 --tpp_hdims=16) ;;
            WB05) preset=(--max_events=10000 --tpp_hdims=64) ;;
            WB1) preset=(--max_events=40000 --tpp_hdims=128 --lr=0.0015) ;;
        esac
        ;;
    vnoip)
        CODE=${NATIVE_REPO:-"$PROJECTS/VNOIP_three_trend_native"}
        preset=(--prediction_time="$TP" --lr=0.002)
        case "$RECIPE" in
            twitter1d) preset+=(--max_events=10000 --interval_num=12 --tpp_hdims=64 --timesteps=1000 --kl_beta=0.4 --mse_beta=0.5) ;;
            twitter2d) preset+=(--max_events=15000 --interval_num=32 --tpp_hdims=128 --timesteps=1000 --kl_beta=0.2 --mse_beta=0.1) ;;
            WB05) preset+=(--max_events=10000 --interval_num=4 --tpp_hdims=128 --timesteps=1500 --kl_beta=0.6 --mse_beta=0.1) ;;
            WB1) preset+=(--max_events=15000 --interval_num=32 --tpp_hdims=128 --timesteps=1500 --kl_beta=0.4 --mse_beta=0.5) ;;
        esac
        ;;
    *) echo "未知模型 $MODEL" >&2; exit 2 ;;
esac

cd -- "$CODE"
test -f train.py
test -x "$PY"
export CUDA_VISIBLE_DEVICES="$GPU"
if [[ ${PREPARE_ONLY:-0} != 1 ]]; then
    "$PY" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA device is unavailable"; print(torch.cuda.get_device_name(0))'
    (
        flock -x 9
        if ! "$PY" -B -c 'from data_utils_fast import batch_by_size_fast' 2>/dev/null; then
            "$PY" -B setup.py build_ext --inplace
        fi
    ) 9>.three_trend_native_build.lock
fi

DATASET="three_trend_${TASK}_o${TO}_p${TP}"
mkdir -p data
(
    flock -x 9
    "$PY" -B -u "$ADAPTER/tools/prepare_native_baseline.py" --model "$MODEL" --task "$TASK" \
        --native-repo "$CODE" --source-cache "${SOURCE_CACHE:-$CACHE}" --raw "${SOURCE_RAW:-$RAW}" \
        --output-dir "data/$DATASET"
) 9>"data/.$DATASET.lock"
if [[ ${PREPARE_ONLY:-0} = 1 ]]; then exit 0; fi

OUT=${EXPERIMENT_ROOT:-"$CODE/outputs_three_trend"}
mkdir -p -- "$OUT"
RUN=$(mktemp -d "$OUT/${TASK}_${MODEL}_seed0_$(date +%Y%m%d_%H%M%S)_XXXXXX")
cmd=("$PY" -B -u train.py --data="$DATASET" --observation_time="$TO" --experiment_dir="$RUN" "${preset[@]}")
cp "data/$DATASET/preparation.json" "$RUN/data_preparation.json"
git rev-parse HEAD > "$RUN/native_commit.txt"
git -C "$ADAPTER" rev-parse HEAD > "$RUN/adapter_commit.txt"
printf '%q ' "${cmd[@]}" > "$RUN/command.txt"
printf '\n' >> "$RUN/command.txt"
printf 'RUN=%s\n' "$RUN"
"${cmd[@]}" 2>&1 | tee "$RUN/console.log"
prediction=$(find "$RUN" -type f -name prediction.csv -print -quit)
if [[ -z $prediction || ! -s "${prediction%/*}/model.pth" ]]; then
    echo "原训练入口没有生成完整的最佳模型和预测，见 $RUN" >&2
    exit 1
fi
printf 'COMPLETE %s\n' "$RUN" | tee "$RUN/status.txt"
