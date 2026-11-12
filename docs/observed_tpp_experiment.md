# 观测期 TPP 似然实验

`observed-tpp-loss` 从 `main@42dfe4f` 分出。两组均使用完整变分路线，由 MMCas 图摘要、ConCat 观测状态与强度积分、粉丝 TCN 经三路门控生成条件向量。基线的 `tpp_beta=0`，实验组使用 ConCat 原版权重 `tpp_beta=0.1`。

## 似然口径

本地 ConCat 原版在 [`model/temporal/neural.py`](../../ConCat-main/ConCat-main/model/temporal/neural.py#L151) 计算每条级联的对数似然，在 [`train.py`](../../ConCat-main/ConCat-main/train.py#L189) 将整个 batch 的对数似然之和除以有效事件数，再以 `0.1` 权重加入训练损失。Three_trend 从同一次 ConCat 前向取得 `unvalidated_loglik` 和 `node_mask`，在 [task_objective](../model/objectives.py#L43) 把这项损失加到原有的标量 MSLE、轨迹重构和分布对齐目标上。

```text
tpp_nll = -sum(unvalidated_loglik) / sum(node_mask)
objective = original_objective + tpp_beta * tpp_nll
```

事件对数强度在 GRU 更新前读取。有效掩码包含根帖和保留事件，padding 跳过。积分使用归一化观测窗口 `[0,1]`，终点 `1` 对应 `To`。例如观察期实际有 150 个事件，第 100 个发生在 `0.6`，当 `max_seq=100` 时，前 100 个事件参与 GRU 更新和事件项，强度从 `0.6` 继续积分到 `1`。后 50 个事件的时间落在积分区间内，它们的单次更新和对数强度项随输入截断一起省去。这里的似然使用现有观测图提供的逐事件表示。 [ConCat 事件与积分实现](../model/temporal/concat_neural.py#L151)

`--observed-otreg-strength` 控制独立的观测 ODE 能量正则，两组都取 `0.1`。`run_config.json` 和检查点的 `objective_weights` 记录 `tpp_beta`。启用组的 `history.jsonl` 记录每轮 `train.tpp_event_count` 与 `train.tpp_nll`，后者按有效事件数汇总各 batch。历史检查点缺失 `tpp_beta` 时按 `0` 比较。续训使用同一权重和原运行目录，`0.1` 组从头训练。

## 两组训练命令

两组复用 Twitter A 有图的 `twitter_A_images_o3600_p259200` 缓存。观测截止为 3600 秒，预测截止为 259200 秒，目标是 `(1h,72h]` 内的新增转发数。沿用原来的 7 个未来箱、6 个粉丝观测箱和 17248/3696/3695 的训练、验证、测试划分。原运行是 `adebb93` 的 `twitter_A_o3600_p259200_train_seed7_20261108_015214_316388`。下面的公共参数按该次运行配置和原启动器核对，两组仅改变 `tpp_beta`，使用独立输出目录。 [原运行配置](../../three-trend-log/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388/run_config.json) · [原时间设置说明](twitter_time_settings_20261106.md)

两组在 `gpu-158` 的独立目录 `/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_observed_tpp` 运行。训练、日志和检查点都写入该目录。通过符号链接读取原 `Three_trend_2` 下的 1h→72h 缓存，沿用 `xmz_concat` 环境和程序内的 `cuda:0`，两组选择同一张可用 GPU。原运行日志未记录物理卡号。 [原训练日志](../../three-trend-log/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388.log) · [服务器环境记录](../../three-trend-log/服务器环境与结果差异_20261110.md#1-环境与路径)

```bash
ssh -o BatchMode=yes gpu-158
```

分支同步到 `origin` 后，在 158 上首次准备独立目录。

```bash
PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
ORIGINAL_CODE="$PROJECTS/Three_trend_2"
TPP_CODE="$PROJECTS/Three_trend_observed_tpp"
GRAPH_DATA=twitter_A_images_o3600_p259200
REPO_URL="$(git -C "$ORIGINAL_CODE" remote get-url origin)"

git clone --branch observed-tpp-loss --single-branch "$REPO_URL" "$TPP_CODE" &&
  mkdir -p "$TPP_CODE/data" &&
  ln -sT "$ORIGINAL_CODE/data/$GRAPH_DATA" "$TPP_CODE/data/$GRAPH_DATA"
```

```bash
cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_observed_tpp
git branch --show-current  # 应显示 observed-tpp-loss
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
GRAPH_DATA=twitter_A_images_o3600_p259200
TO=3600
TP=259200
DATA_DIR="data/$GRAPH_DATA"

common=(--route variational --graph-data "$GRAPH_DATA"
        --global-cache "$DATA_DIR/global_${TO}.pkl"
        --follower-cache "$DATA_DIR/follower_to${TO}_l6_v1.pkl"
        --target-cache "$DATA_DIR/future_to${TO}_tp${TP}_k7_v1.pkl"
        --max-seq 100 --epochs 50 --patience 10 --batch-size 64 --seed 7 --device cuda:0
        --lr 0.001 --weight-decay 1e-6 --clip-norm 5 --kl-beta 0.4 --mse-beta 0.5
        --attribute-graph-direction bidirectional --observed-otreg-strength 0.1
        --future-ode-rtol 1e-5 --future-ode-atol 1e-7 --log-every 25)

mkdir -p outputs
BASE_RUN="outputs/twitter_A_o3600_p259200_tpp_beta0_seed7_$(date +%Y%m%d_%H%M%S)"
nohup "$PYTHON_BIN" -B -u tools/train_trends.py "${common[@]}" \
  --tpp-beta 0 --output "$BASE_RUN" > "${BASE_RUN}.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${BASE_RUN}.pid"
tail -n 50 -f "${BASE_RUN}.log"
```

基线结束后，在同一终端使用同一套公共参数启动 TPP 组。`tail -f` 中按 Ctrl+C 可返回终端，训练进程继续后台运行。

```bash
TPP_RUN="outputs/twitter_A_o3600_p259200_tpp_beta0p1_seed7_$(date +%Y%m%d_%H%M%S)"
nohup "$PYTHON_BIN" -B -u tools/train_trends.py "${common[@]}" \
  --tpp-beta 0.1 --output "$TPP_RUN" > "${TPP_RUN}.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${TPP_RUN}.pid"
tail -n 50 -f "${TPP_RUN}.log"
```

两组各自按验证集单次先验 `log2` MSLE 选 best，再执行一次最终测试。用 `run_config.json` 的 `data_identity` 核对两组与原运行使用同一份缓存。原运行验证和测试 `log2` MSLE 分别为 `0.883749` 和 `0.901045`，对照时一并查看新两组的 `report.json`、`history.jsonl` 和 `test_predictions.json`。 [原运行报告](../../three-trend-log/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388/report.json)
