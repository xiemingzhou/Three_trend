#!/usr/bin/env bash
# Launch only when explicitly invoked by the user in the activated server env.
set -euo pipefail
cd "$(dirname "$0")/.."
TT_ACTION="${1:-check}"
if [[ "$TT_ACTION" != check && "$TT_ACTION" != train ]]; then
  echo '用法：bash tools/launch_observed.sh check|train' >&2
  exit 2
fi
TT_READOUT="$(python -B -c 'from training.observed_config import BRANCH_READOUT; print(BRANCH_READOUT)')"
TT_SEED="${TT_SEED:-7}"
TT_DEVICE="${TT_DEVICE:-cuda:0}"
mkdir -p outputs
TT_RUN="outputs/twitter_A_${TT_READOUT}_${TT_ACTION}_seed${TT_SEED}_$(date +%Y%m%d_%H%M%S)"
TT_EXTRA=()
if [[ "$TT_ACTION" == check ]]; then
  TT_EXTRA+=(--check-only)
fi
nohup python -B -u tools/train_observed.py \
  --graph-data twitter_A_images \
  --global-cache data/twitter_A_images/global_10800.pkl \
  --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
  --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
  --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
  --lr 0.001 --weight-decay 0.000001 --clip-norm 5 \
  --attribute-graph-direction bidirectional --observed-otreg-strength 0.1 \
  --seed "$TT_SEED" --device "$TT_DEVICE" --log-every 25 --skip-test \
  --output "$TT_RUN" "${TT_EXTRA[@]}" \
  > "${TT_RUN}.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "${TT_RUN}.pid"
printf '分支：%s\n读出：%s\n输出目录：%s\n日志：%s.log\nPID：%s\n' \
  "$(git branch --show-current)" "$TT_READOUT" "$TT_RUN" "$TT_RUN" "$TT_PID"
printf "查看：tail -n 50 -f '%s.log'\n" "$TT_RUN"
printf '进程：ps -p %s -o pid,etime,args\n' "$TT_PID"
printf '停止：kill -TERM %s\n' "$TT_PID"
