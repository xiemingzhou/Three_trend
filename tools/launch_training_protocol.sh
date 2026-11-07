#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
TT_ACTION="${1:-}"
TT_PROTOCOL="${2:-vnoip_cosine}"
TT_RESUME="${3:-}"
case "$TT_ACTION" in check|train|_worker) ;;
  *) echo '用法：bash tools/launch_training_protocol.sh check | train legacy_fixed|vnoip_cosine [last.pth]' >&2; exit 2 ;;
esac
case "$TT_PROTOCOL" in legacy_fixed|vnoip_cosine) ;;
  *) echo '未知训练协议' >&2; exit 2 ;;
esac
TT_SEED="${TT_SEED:-7}"
TT_DEVICE="${TT_DEVICE:-cuda:0}"
if [[ "$TT_ACTION" == _worker ]]; then
  TT_RUN="${4:?missing run directory}"
  if [[ "$TT_PROTOCOL" == vnoip_cosine ]]; then TT_LR=0.002; TT_CLIP=0; else TT_LR=0.001; TT_CLIP=5; fi
  TT_OUTPUT_ARGS=(--output "$TT_RUN")
  if [[ -n "$TT_RESUME" ]]; then TT_OUTPUT_ARGS=(--resume "$TT_RESUME"); fi
  exec python -B -u tools/train_trends.py \
    --route variational --training-protocol "$TT_PROTOCOL" \
    --graph-data twitter_A_images --global-cache data/twitter_A_images/global_10800.pkl \
    --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
    --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
    --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
    --lr "$TT_LR" --clip-norm "$TT_CLIP" --weight-decay 0.000001 \
    --kl-beta 0.4 --mse-beta 0.5 --attribute-graph-direction bidirectional \
    --observed-otreg-strength 0.1 --future-ode-rtol 1e-5 --future-ode-atol 1e-7 \
    --seed "$TT_SEED" --device "$TT_DEVICE" --log-every 25 "${TT_OUTPUT_ARGS[@]}"
fi
if [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
  echo '请先提交源代码改动，再启动有版本记录的任务。' >&2; exit 1
fi
if [[ "$TT_ACTION" == check && -n "$TT_RESUME" ]]; then
  echo 'check不接受恢复检查点' >&2; exit 2
fi
mkdir -p outputs
TT_RUN="outputs/twitter_A_protocol_${TT_ACTION}_${TT_PROTOCOL}_seed${TT_SEED}_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
if [[ "$TT_ACTION" == check ]]; then
  nohup python -B -u tools/validate_training_protocol.py --device "$TT_DEVICE" --seed "$TT_SEED" \
    --output "$TT_RUN" > "${TT_RUN}.log" 2>&1 < /dev/null &
else
  if [[ -n "$TT_RESUME" && ! -f "$TT_RESUME" ]]; then echo '恢复检查点不存在' >&2; exit 1; fi
  nohup bash tools/launch_training_protocol.sh _worker "$TT_PROTOCOL" "$TT_RESUME" "$TT_RUN" \
    > "${TT_RUN}.log" 2>&1 < /dev/null &
fi
TT_PID=$!
printf '%s\n' "$TT_PID" > "${TT_RUN}.pid"
printf '分支：%s\n动作：%s\n协议：%s\n输出／日志前缀：%s\nPID：%s\n' \
  "$(git branch --show-current)" "$TT_ACTION" "$TT_PROTOCOL" "$TT_RUN" "$TT_PID"
if [[ -n "$TT_RESUME" ]]; then printf '原输出目录内恢复：%s\n' "$TT_RESUME"; fi
printf "查看：tail -n 50 -f '%s.log'\n" "$TT_RUN"
printf '进程：ps -p %s -o pid,etime,args\n停止：kill -TERM %s\n' "$TT_PID" "$TT_PID"
