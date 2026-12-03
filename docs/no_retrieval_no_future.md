# 04 去检索和 Future

本分支从 `08bf7ca` 派生。正式训练入口为 `tools/train_trends.py`。原两路门控输出的 64 维条件直接送入 `64→128→64→1` 的标量预测器。保留 ConCat 和粉丝 TCN，以及 ConCat 的观测能量正则。标量通过 Softplus 输出，训练目标为 `log₂ MSLE + 0.13 × TPP NLL`，观测能量系数为 0.1。验证和测试都运行同一个确定性标量头。

沿用六窗口的图、global、粉丝缓存和 7 箱标签文件。标签文件用于完成原始级联 ID 和窗口对齐，并提供 `(To,Tp]` 的新增总量监督。`--future-bins 7` 检查缓存配置。该分支省略 `--retrieval-center-cache`、Future ODE 容差和非零 KL、重建权重。启动与续训均接受 `--route deterministic`，已有 `--route variational` 兼容为同一路径，产物记录 `deterministic`。

## 从 `best.pth` 单独复评

在实验仓库根目录使用与正式训练相同的 Python、缓存和逻辑设备。`GRAPH`、`TO`、`TP`、`RUN` 取对应窗口的启动配置。先复现验证分数，再按需补最终测试。评估输出放在新的目录。

```bash
DATA="data/$GRAPH"
COMMON=(--graph-data "$GRAPH" --global-cache "$DATA/global_${TO}.pkl"
        --follower-cache "$DATA/follower_to${TO}_l6_v1.pkl"
        --target-cache "$DATA/future_to${TO}_tp${TP}_k7_v1.pkl" --future-bins 7 --device cuda:0)

CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/evaluate_condition_popularity.py \
  "${COMMON[@]}" --checkpoint "$RUN/best.pth" --split valid --output "${RUN}_valid_recheck"

CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/evaluate_condition_popularity.py \
  "${COMMON[@]}" --checkpoint "$RUN/best.pth" --split test --output "${RUN}_test_recheck"
```

复评默认使用检查点的 batch size 和 `max_seq`，核对所选 split 的图指纹及其他共享输入的指纹。正式验收使用 `report.json` 与 `test_predictions.json`，比较同窗口 03 无检索组和完整组。纵向消融差值用 `04 测试 MSLE − 03 测试 MSLE`，联合移除差值用 `04 测试 MSLE − 完整组测试 MSLE`。
