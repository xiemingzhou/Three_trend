#!/usr/bin/env bash
# main model unchanged; new time settings use isolated data/output directories.
set -euo pipefail
cd "$(dirname "$0")/.."
TT_ACTION="${1:-}"
TT_TO="${2:-}"
case "$TT_TO" in 3600|10800) ;; *) echo '观测时间只支持3600或10800秒' >&2; exit 2 ;; esac
case "$TT_ACTION" in prepare|train|_prepare_worker|_train_worker) ;;
  *) echo '用法：bash tools/launch_time_settings.sh prepare|train 3600|10800' >&2; exit 2 ;;
esac
TT_DATA="twitter_A_images_o${TT_TO}_p259200"
TT_FUTURE_BINS="${TT_FUTURE_BINS:-7}"
[[ "$TT_FUTURE_BINS" =~ ^[1-9][0-9]*$ ]] || { echo "TT_FUTURE_BINS must be positive" >&2; exit 2; }
TT_K_SUFFIX=""
if [[ "$TT_FUTURE_BINS" != 7 ]]; then TT_K_SUFFIX="_k$TT_FUTURE_BINS"; fi
TT_DATA+="$TT_K_SUFFIX"
TT_DIR="data/${TT_DATA}"
TT_TARGET="${TT_DIR}/future_to${TT_TO}_tp259200_k${TT_FUTURE_BINS}_v1.pkl"
TT_FOLLOWER="${TT_DIR}/follower_to${TT_TO}_l6_v1.pkl"
TT_GLOBAL="${TT_DIR}/global_${TT_TO}.pkl"
TT_SEED="${TT_SEED:-7}"
TT_DEVICE="${TT_DEVICE:-cuda:0}"

if [[ "$TT_ACTION" == _prepare_worker ]]; then
  python -B -u tools/prepare_observation_setting.py \
    --observation "$TT_TO" --prediction 259200 \
    --future-bins "$TT_FUTURE_BINS" --reference-data data/twitter_A_images --output-data "$TT_DIR"
  python -B -u tools/validate_future_labels.py \
    --raw data/twitter_A_images/datasets.pkl --cache "$TT_TARGET" \
    --observation "$TT_TO" --prediction 259200 --future-bins "$TT_FUTURE_BINS" \
    --global-cache "$TT_GLOBAL" --graph-data "$TT_DATA" \
    --follower-cache "$TT_FOLLOWER" --max-seq 100
  python -B - "$TT_DIR" <<'PY'
import json, pathlib, subprocess, sys
p = pathlib.Path(sys.argv[1])
r = json.loads((p / 'time_setting_preparation.json').read_text())
assert r['status'] == 'COMPLETE'
assert r['frozen_split_preserved']
v = {'status': 'PASS', 'all_split_graph_join': True, 'task_config': r['task_config'],
     'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
with (p / 'time_setting_validation.json').open('x', encoding='utf-8') as f:
    json.dump(v, f, ensure_ascii=False, indent=2)
print('PREPARE_AND_VALIDATE_COMPLETE:', p, flush=True)
PY
  exit 0
fi

if [[ "$TT_ACTION" == _train_worker ]]; then
  TT_RUN="${3:?missing output directory}"
  python -B - "$TT_DIR" "$TT_TO" "$TT_FUTURE_BINS" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
r = json.loads((p / 'time_setting_preparation.json').read_text())
v = json.loads((p / 'time_setting_validation.json').read_text())
assert r['status'] == 'COMPLETE' and r['frozen_split_preserved']
assert v['status'] == 'PASS' and v['all_split_graph_join']
assert r['task_config'] == v['task_config']
assert r['task_config']['observation_seconds'] == int(sys.argv[2])
assert r['task_config']['prediction_seconds'] == 259200
assert r['task_config']['future_bins'] == int(sys.argv[3])
print('TIME_SETTING_VERIFIED:', r['task_config'], flush=True)
PY
  exec python -B -u tools/train_trends.py \
    --route variational --graph-data "$TT_DATA" --global-cache "$TT_GLOBAL" \
    --follower-cache "$TT_FOLLOWER" --target-cache "$TT_TARGET" --future-bins "$TT_FUTURE_BINS" \
    --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
    --lr 0.001 --weight-decay 0.000001 --clip-norm 5 \
    --kl-beta 0.4 --mse-beta 0.5 \
    --attribute-graph-direction bidirectional --observed-otreg-strength 0.1 \
    --future-ode-rtol 1e-5 --future-ode-atol 1e-7 \
    --seed "$TT_SEED" --device "$TT_DEVICE" --log-every 25 --output "$TT_RUN"
fi

if [[ -n "$(git status --porcelain --untracked-files=normal)" ]]; then
  echo '请先提交源代码改动，再启动有版本记录的任务。' >&2
  exit 1
fi
if [[ "$TT_ACTION" == prepare && -e "$TT_DIR" ]]; then
  echo "缓存目录已存在，保留现场，不覆盖：${TT_DIR}" >&2
  exit 1
fi
if [[ "$TT_ACTION" == train && ! -f "${TT_DIR}/time_setting_validation.json" ]]; then
  echo "请先完成并通过prepare：${TT_DIR}" >&2
  exit 1
fi
mkdir -p outputs
TT_RUN="outputs/twitter_A_o${TT_TO}_p259200${TT_K_SUFFIX}_${TT_ACTION}_seed${TT_SEED}_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
nohup bash tools/launch_time_settings.sh "_${TT_ACTION}_worker" "$TT_TO" "$TT_RUN" \
  > "${TT_RUN}.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "${TT_RUN}.pid"
printf '分支：%s\n动作：%s\n缓存：%s\n输出／日志前缀：%s\nPID：%s\n' \
  "$(git branch --show-current)" "$TT_ACTION" "$TT_DIR" "$TT_RUN" "$TT_PID"
printf "查看：tail -n 50 -f '%s.log'\n" "$TT_RUN"
printf '进程：ps -p %s -o pid,etime,args\n' "$TT_PID"
printf '训练停止：kill -TERM %s\n' "$TT_PID"
if [[ "$TT_ACTION" == prepare ]]; then
  printf '准备完成标记：PREPARE_AND_VALIDATE_COMPLETE\n准备进程含子进程，停止准备任务前先查看：pstree -ap %s\n' "$TT_PID"
fi
