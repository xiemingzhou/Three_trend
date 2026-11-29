# Twitter A 1h→72h 离线 Top-30 center 实验

检索组从 `35f1978` 的两路＋TPP 代码开始。首轮 K=7，训练 seed 7，TPP 权重 0.13。使用验证集单次先验 `log2` MSLE 选 best，与同窗口、同配方的历史两路＋TPP 0.13 结果对比。

158 上已有的三份 `{train,val,test}_t3600_center16_top30_maxseq100.pkl` 分别含 17,248、3,696、3,695 行，文件内的 `cascade_ids` 与 `centers` 按行对应。导入时直接读取这些 ID。旧版裸矩阵沿用同批 `{train,val,test}_3600.pkl` 的行序来绑定 ID。两种输入都写成同样的按 ID 查找的 JSON，并记录来源文件及标签、全局映射指纹。先由 ConCat 和粉丝 TCN 的两路门控得到 `c`，再用零初始化的可训练 `Linear(K, 64)` 加上检索信息。训练和先验预测都使用增强后的条件。

## 158 拉取和一次性导入

登录 158。在 Bash 执行。代码、导入输出和训练日志放在实验项目目录里，原数据通过软链接读取。下面的 `K=16` 使用当地产出的带 ID 文件。复现先前 K=7 实验时改成 `K=7`，并使用该次导入的 JSON 或备齐对应的旧版输入文件。

```bash
OFFLINE_PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
OFFLINE_CODE="$OFFLINE_PROJECTS/Three_trend_two_way_tpp_offline_center"
OFFLINE_BRANCH=feat/two-way-tpp-offline-center
TRAIN_PY=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
GRAPH=twitter_A_images_o3600_p259200
CENTER_SRC="/mnt/network_data/personal_workspace/xiaoweixi/Three_trend/$GRAPH"
GRAPH_SRC="$OFFLINE_PROJECTS/Three_trend_2/data/$GRAPH"
DATA="data/$GRAPH"
K=16
TARGET="$DATA/future_to3600_tp259200_k${K}_v1.pkl"
GLOBAL="$DATA/global_3600.pkl"
FOLLOWER="$DATA/follower_to3600_l6_v1.pkl"
CENTER="outputs/retrieval_centers/${GRAPH}_k${K}_top30_id_v1.json"

if [[ ! -e "$OFFLINE_CODE" ]]; then
  git clone --branch "$OFFLINE_BRANCH" --single-branch \
    https://github.com/xiemingzhou/Three_trend.git "$OFFLINE_CODE"
fi

cd "$OFFLINE_CODE" &&
git switch "$OFFLINE_BRANCH" &&
git pull --ff-only origin "$OFFLINE_BRANCH" &&
mkdir -p data outputs/retrieval_centers &&
{ [[ -e "$DATA" || -L "$DATA" ]] || ln -sT "$GRAPH_SRC" "$DATA"; } &&
[[ "$DATA" -ef "$GRAPH_SRC" ]] &&
"$TRAIN_PY" -B tools/import_retrieval_center.py \
  --source-dir "$CENTER_SRC" --global-cache "$GLOBAL" \
  --target-cache "$TARGET" --output "$CENTER"
```

导入成功时输出实际 `future_bins`，三个 split 的行数分别应为 `17248`、`3696` 和 `3695`。已有同一份 JSON 时可复用。新产物使用新的输出文件名。

新版离线检索交付 `{train,val,test}_t{To}_center_k{K}_top30.pkl`。每个文件是逐行的 `{'cascade_id': 原始ID, 'center': K维向量}` 列表。Twitter 和微博都可用同一条导入命令，`To` 和 `K` 由 `--target-cache` 读取。请将来源目录、目标缓存和 global 缓存指向同一窗口。新版文件缺少任何一个 split 都会报错，待三份齐全后再导入。历史的 `center{K}_top30_maxseq100.pkl` 仍可导入。正在续训的任务继续传原有 JSON。

微博 0.5h→24h、K=7 在 158 的导入示例。在本分支仓库根目录执行，预期三组分别为 3,923、840、840 条。

```bash
PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
CACHE="$PROJECTS/Three_trend_cache/data/weibo_o1800_p86400"
TRAIN_PY=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
"$TRAIN_PY" -B tools/import_retrieval_center.py --source-dir "$CACHE" \
  --global-cache "$CACHE/global_1800.pkl" \
  --target-cache "$CACHE/future_to1800_tp86400_k7_v1.pkl" \
  --output outputs/retrieval_centers/weibo_o1800_p86400_k7_top30_id_v1.json
```

## 验收和启动

CPU 合成验收覆盖 ID 对齐、检查点指纹、K=16 投影、梯度、正式训练、单次先验评估和续训。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  "$TRAIN_PY" -B -m unittest discover -s tests -p test_offline_retrieval_center.py -v
```

确认 `nvidia-smi` 中空闲的物理 GPU，将下方的 `GPU=3` 改为实际编号。从头训练，独立输出目录中会保存 `best.pth`、`last.pth` 和 `report.json`。

```bash
nvidia-smi
GPU=3
RUN="outputs/${GRAPH}_k${K}_two_way_tpp0p13_offline_top30_seed7_gpu${GPU}_$(date +%Y%m%d_%H%M%S)"
COMMON=(--graph-data "$GRAPH" --global-cache "$GLOBAL" --follower-cache "$FOLLOWER"
        --target-cache "$TARGET" --future-bins "$K" --retrieval-center-cache "$CENTER"
        --batch-size 64 --device cuda:0 --log-every 25)
TRAIN=(--route variational --fusion observed-follower --tpp-beta 0.13 --seed 7
       --max-seq 100 --patience 10 --lr 0.001 --weight-decay 0.000001 --clip-norm 5
       --kl-beta 0.4 --mse-beta 0.5 --attribute-graph-direction bidirectional
       --observed-otreg-strength 0.1 --future-ode-rtol 1e-5 --future-ode-atol 1e-7)

nohup env CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/train_trends.py \
  "${COMMON[@]}" "${TRAIN[@]}" --epochs 50 --output "$RUN" \
  > "$RUN.log" 2>&1 < /dev/null &
printf 'PID=%s\nRUN=%s\nLOG=%s\n' "$!" "$RUN" "$RUN.log"
```

训练结束后，独立先验评估复算 best 对应的验证分数。如遇中断，可以用该运行的 `last.pth` 和原缓存续训。续训的 `--epochs` 是目标总轮数，需大于已完成轮数。

```bash
CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/compare_prior_inference.py \
  "${COMMON[@]}" --checkpoint "$RUN/best.pth" --split valid --strategy fixed_single \
  --output "${RUN}_prior"

# 训练中断且 last.pth 已写入时执行
CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/train_trends.py \
  "${COMMON[@]}" "${TRAIN[@]}" --resume "$RUN/last.pth" --epochs 50
```

比较时读取同分箱数、同配方的对照运行和本轮的 `report.json`，对照 `best_validation_pop` 与 `test.pop`。
