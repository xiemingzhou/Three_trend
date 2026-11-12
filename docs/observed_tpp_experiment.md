# 观测期 TPP 似然实验

`observed-tpp-loss` 从 `main@42dfe4f` 分出。本轮只训练 `tpp_beta=0.1`，对照已完成的 Twitter A 有图 1h→72h、K=7 原实验。原实验的 TPP 权重为 `0`，直接使用已有结果。两次运行都使用完整变分路线和三路门控。

## 似然口径

本地 ConCat 原版在 [`model/temporal/neural.py`](../../ConCat-main/ConCat-main/model/temporal/neural.py#L151) 计算每条级联的对数似然，在 [`train.py`](../../ConCat-main/ConCat-main/train.py#L189) 将整个 batch 的对数似然之和除以有效事件数，再以 `0.1` 权重加入训练损失。Three_trend 从同一次 ConCat 前向取得 `unvalidated_loglik` 和 `node_mask`，在 [task_objective](../model/objectives.py#L43) 把这项损失加到原有的标量 MSLE、轨迹重构和分布对齐目标上。

```text
tpp_nll = -sum(unvalidated_loglik) / sum(node_mask)
objective = original_objective + tpp_beta * tpp_nll
```

事件对数强度在 GRU 更新前读取。有效掩码包含根帖和保留事件，padding 跳过。积分使用归一化观测窗口 `[0,1]`，终点 `1` 对应 `To`。例如观察期实际有 150 个事件，第 100 个发生在 `0.6`，当 `max_seq=100` 时，前 100 个事件参与 GRU 更新和事件项，强度从 `0.6` 继续积分到 `1`。后 50 个事件的时间落在积分区间内，它们的单次更新和对数强度项随输入截断一起省去。这里的似然使用现有观测图提供的逐事件表示。 [ConCat 事件与积分实现](../model/temporal/concat_neural.py#L151)

`--observed-otreg-strength` 控制独立的观测 ODE 能量正则，沿用原实验的 `0.1`。`run_config.json` 和检查点的 `objective_weights` 记录 `tpp_beta`。本次的 `history.jsonl` 记录每轮 `train.tpp_event_count` 与 `train.tpp_nll`，后者按有效事件数汇总各 batch。历史检查点缺失 `tpp_beta` 时按 `0` 比较。本次 `0.1` 从头训练，若中断则用同一权重从本次的 `last.pth` 续训。

正式入口将有限累计曲线上超过 `1e-6` 的回落写成 `ODE_DECREASE` 日志，包含先验或后验、原始级联 ID 和下降区间。原曲线直接进入重建损失和标量预测头，求解容差沿用原配方。`history.jsonl` 的 `train_ode_monotonicity` 分开统计先验、后验受影响的样本数、样本比例和最大下降幅度。验证和最终测试在各自的 `ode_monotonicity` 中记录先验统计。遇到 `NaN` 或 `Inf` 时仍中断，训练批的 ODE 快照按原入口保存。

## TPP 训练命令

复用 Twitter A 有图的 `twitter_A_images_o3600_p259200` 缓存。观测截止为 3600 秒，预测截止为 259200 秒，目标是 `(1h,72h]` 内的新增转发数。目标文件固定为 `future_to3600_tp259200_k7_v1.pkl`，对应 7 个未来箱。K=16 对应另一个分箱设置，本次对照固定 K=7。保留 6 个粉丝观测箱和 17248/3696/3695 的训练、验证、测试划分。命令按 `adebb93` 的原运行 `twitter_A_o3600_p259200_train_seed7_20261108_015214_316388` 对齐，实验变量为 `tpp_beta=0.1`。 [原运行配置](../../three-trend-log/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388/run_config.json) · [原时间设置说明](twitter_time_settings_20261106.md)

本次在 `gpu-158` 的独立目录 `/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_observed_tpp` 运行。训练、日志和检查点都写入该目录。通过符号链接读取原 `Three_trend_2` 下的 1h→72h 缓存，沿用 `xmz_concat` 环境和程序内的 `cuda:0`。原运行日志未记录物理卡号。 [原训练日志](../../three-trend-log/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388.log) · [服务器环境记录](../../three-trend-log/服务器环境与结果差异_20261110.md#1-环境与路径)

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
git pull --ff-only origin observed-tpp-loss
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
GRAPH_DATA=twitter_A_images_o3600_p259200
DATA_DIR="data/$GRAPH_DATA"

common=(--route variational --graph-data "$GRAPH_DATA"
        --global-cache "$DATA_DIR/global_3600.pkl"
        --follower-cache "$DATA_DIR/follower_to3600_l6_v1.pkl"
        --target-cache "$DATA_DIR/future_to3600_tp259200_k7_v1.pkl"
        --max-seq 100 --epochs 50 --patience 10 --batch-size 64 --seed 7 --device cuda:0
        --lr 0.001 --weight-decay 1e-6 --clip-norm 5 --kl-beta 0.4 --mse-beta 0.5
        --attribute-graph-direction bidirectional --observed-otreg-strength 0.1
        --future-ode-rtol 1e-5 --future-ode-atol 1e-7 --log-every 25)

mkdir -p outputs
TPP_RUN="outputs/twitter_A_o3600_p259200_k7_tpp_beta0p1_seed7_$(date +%Y%m%d_%H%M%S)"
nohup "$PYTHON_BIN" -B -u tools/train_trends.py "${common[@]}" \
  --tpp-beta 0.1 --output "$TPP_RUN" > "${TPP_RUN}.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "${TPP_RUN}.pid"
tail -n 50 -f "${TPP_RUN}.log"
```

本次按验证集单次先验 `log2` MSLE 选 best，再执行一次最终测试。用 `run_config.json` 的 `data_identity` 核对与原运行使用同一份缓存。将本次 `report.json` 的验证和测试 `log2` MSLE 与原 K=7 运行的 `0.883749` 和 `0.901045` 对照。 [原运行报告](../../three-trend-log/twitter_A_o3600_p259200_train_seed7_20261108_015214_316388/report.json)
