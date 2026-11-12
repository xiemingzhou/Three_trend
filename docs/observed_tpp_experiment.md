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

下例以已准备好的 Weibo 1h→24h 缓存为例。换任务时将 `GRAPH_DATA`、`TO` 和 `TP` 改为该任务实际设置。两组使用同一份缓存、时间窗口、设备、种子和训练参数，各自按验证集单次先验 `log2` MSLE 选择 best。

```bash
GRAPH_DATA=weibo_o3600_p86400
TO=3600
TP=86400
DATA_DIR="data/$GRAPH_DATA"

common=(--route variational --graph-data "$GRAPH_DATA"
        --global-cache "$DATA_DIR/global_${TO}.pkl"
        --follower-cache "$DATA_DIR/follower_to${TO}_l6_v1.pkl"
        --target-cache "$DATA_DIR/future_to${TO}_tp${TP}_k7_v1.pkl"
        --max-seq 100 --epochs 50 --patience 10 --batch-size 64 --seed 7 --device cuda:0
        --lr 0.001 --weight-decay 1e-6 --clip-norm 5 --kl-beta 0.4 --mse-beta 0.5
        --attribute-graph-direction bidirectional --observed-otreg-strength 0.1
        --future-ode-rtol 1e-5 --future-ode-atol 1e-7 --skip-test)

python -B -u tools/train_trends.py "${common[@]}" \
  --tpp-beta 0 --output "outputs/${GRAPH_DATA}_tpp_beta0"
python -B -u tools/train_trends.py "${common[@]}" \
  --tpp-beta 0.1 --output "outputs/${GRAPH_DATA}_tpp_beta0p1"
```

两组的 `report.json` 记录最优验证轮次和 `best_validation_pop`。对照时一起保留 `run_config.json`、`history.jsonl` 以及各自的 `best.pth`。
