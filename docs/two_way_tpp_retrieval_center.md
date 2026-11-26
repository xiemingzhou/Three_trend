# 两路门控 + TPP + Top-30 检索

对照是 `ablation/full-no-graph-gate-tpp-loss@ac2e851` 的六组两路 + TPP 实验。检索组从头训练，复用原数据划分（seed 0）、训练种子 7、K=7 和 TPP 权重 0.13。两级 GNN 仍为 ConCat 生成逐事件表示，ConCat 与粉丝 TCN 的两路门控输出 64 维条件 `c`。

## 源码和适配

| 来源 | 原始计算 | 本项目接入 |
| --- | --- | --- |
| 158 的 `xiaoweixi/Three_trend/gen_emb.py` 中 `write_all_cascades`、`add_observed_paths` | 导出根帖及观测期转发的时间、图文、用户资料和传播路径 | 从现有 `datasets.pkl` 直接读取，按原全局映射选定三个划分的 ID，复用图片匹配规则。Weibo 读取已去重原始数据且按无图运行。Hashtag 沿用按用户目录匹配图片。超出图前缀的缺失用户属性显示为 `unknown` |
| `gen_retrival2.py` 中 `qwen_conversation`、`qwen_embeddings`、`netlsd_embeddings`、`retrival` | 冻结 Qwen3-VL 编码完整观测期的事件，NetLSD 编码最早 100 个事件的无向路径图，两个距离等权相加 | 复用事件相对时间、分段、末有效 token 池化、归一化及 NetLSD 热迹。按原始数据顺序处理同距。训练查询排除自身，三个划分均从训练库取 Top-30 |
| `gen_retrival_center.py` 中 `calculate_center` | 对 30 条邻居的未来七箱按检索距离加权 | 从现有目标缓存取训练邻居的 K 箱整数新增量，逐箱取 `log2(1 + count)`，按 `softmax(-distance)` 汇总成 K 维 `center`。时间边界与预测目标一致 |
| `model/variational_popularity.py` 中 `encode_context` | 填装两路条件并生成先验、后验与标量预测 | `c_retrieval = c + Linear(K, 64)(center)`。权重和偏置从零开始，基础模型的初始化随机序列保持一致 |

每种距离用训练库均值和标准差逐特征标准化，再取特征维平均平方距离。两种距离各乘 1 后相加，汇总仍用源脚本的温度 1。缓存报告含各 split 的最近邻权重中位数及 Top-30 全同距比例。冻结模型默认 `Qwen/Qwen3-VL-Embedding-2B`，GPU 使用 bfloat16，单段最多 32000 tokens，segment batch size 1，NetLSD 使用 250 个热迹尺度。缓存记录解析出的 Qwen 提交、三个源脚本 SHA-256 和依赖版本。

训练与独立先验评估都校验目标时间边界、K、原始源、全局映射和目标缓存指纹，并按实际图缓存映射后的原始级联 ID 对齐。检查点要求一致的检索开关和对应 JSON 指纹。历史检查点缺少检索开关时按关闭读取。先验评估使用当前样本观测期和训练邻居的历史后续传播，当前验证或测试样本的真实未来仅用于评价。

## 158 拉取与验收

登录 158 后在 Bash 执行。新目录读取原两路 TPP 项目的六组缓存链接，输出在新目录创建。

```bash
PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
BASE="$PROJECTS/Three_trend_full_no_graph_gate_tpp"
CODE="$PROJECTS/Three_trend_two_way_tpp_retrieval_center"
BRANCH=feat/two-way-tpp-retrieval-center
TRAIN_PY=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
if [[ ! -e "$CODE" ]]; then
  git clone --branch "$BRANCH" --single-branch \
    https://github.com/xiemingzhou/Three_trend.git "$CODE"
fi
cd "$CODE"
git switch "$BRANCH"
git pull --ff-only origin "$BRANCH"
git log -2 --oneline
mkdir -p data outputs/retrieval_centers
(
  set -e
  for GRAPH in twitter_A_images_o3600_p259200 twitter_A_images_o10800_p259200 \
               weibo_o1800_p86400 weibo_o3600_p86400 \
               hashtag_o86400_p2419200 hashtag_o259200_p2419200; do
    source_dir="$BASE/data/$GRAPH"
    test -d "$source_dir" || { echo "Missing $source_dir" >&2; exit 1; }
    if [[ ! -e "data/$GRAPH" && ! -L "data/$GRAPH" ]]; then
      ln -sT "$source_dir" "data/$GRAPH"
    fi
    [[ "data/$GRAPH" -ef "$source_dir" ]] || { echo "Cache path differs for $GRAPH" >&2; exit 1; }
  done
)
```

以下测试使用 CPU 和合成缓存，包含 K=16 训练、先验评估、续训、17 点轨迹、历史 K=7 检查点，以及缓存和 K 不匹配的拒错。测试也检查邻居隔离、投影初始等价、可训练性和先验对查询自身未来标签的独立性。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$TRAIN_PY" -B -m unittest discover -s tests -p 'test_future_labels.py' -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$TRAIN_PY" -B -m unittest discover -s tests -p 'test_two_way_tpp_launcher.py' -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$TRAIN_PY" -B -m unittest discover -s tests -p 'test_retrieval_center.py' -v
```

## 生成 Twitter A 1h→72h 的 Top-30 缓存

158 上用带事件时间版本所用的 `xxw_retrieval` 环境生成缓存。该环境包含 `qwen-vl-utils 0.0.14`、`transformers 4.57.3` 和 `NetLSD 1.0.2`。正式训练仍使用 `TRAIN_PY`。把 `GPU=3` 替换为显存充足的空闲物理卡。

```bash
nvidia-smi
GPU=3
K=7
RETRIEVAL_PY=/home/xiaoweixi/.conda/envs/xxw_retrieval/bin/python
"$RETRIEVAL_PY" -B -c 'import sys, torch, torchvision, transformers, netlsd, networkx; from qwen_vl_utils import process_vision_info; print(sys.executable, torch.__version__, transformers.__version__)'

TASK=twitter
TO=3600
TP=259200
GRAPH=twitter_A_images_o${TO}_p${TP}
DATA="data/$GRAPH"
TARGET="$DATA/future_to${TO}_tp${TP}_k${K}_v1.pkl"
CENTER="outputs/retrieval_centers/${GRAPH}_k${K}_top30_event_time_v1.json"
CUDA_VISIBLE_DEVICES="$GPU" "$RETRIEVAL_PY" -B -u tools/build_retrieval_center.py \
  --dataset "$TASK" --data "$DATA" --global-cache "$DATA/global_${TO}.pkl" \
  --target-cache "$TARGET" --future-bins "$K" --device cuda:0 --output "$CENTER"
```

模型已在 Hugging Face 缓存时，可追加 `--qwen-local-files-only`。已知源模型版本时，加 `--qwen-revision <commit>` 固定版本。六组对照使用同一 Qwen 提交。显存不足时换卡重跑。

用正式入口执行一轮真实数据验收，可核对三份图缓存的 ID、再用独立先验评估复算最佳验证指标。该输出为验收运行，正式配置见下一节。

```bash
CHECK="outputs/check_${GRAPH}_top30_$(date +%Y%m%d_%H%M%S)"
COMMON=(--graph-data "$GRAPH" --global-cache "$DATA/global_${TO}.pkl" \
        --follower-cache "$DATA/follower_to${TO}_l6_v1.pkl" --target-cache "$TARGET" \
        --future-bins "$K" --retrieval-center-cache "$CENTER" --device cuda:0)
CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/train_trends.py "${COMMON[@]}" \
  --fusion observed-follower --tpp-beta 0.13 --seed 7 --batch-size 64 --epochs 1 --output "$CHECK"
CUDA_VISIBLE_DEVICES="$GPU" "$TRAIN_PY" -B -u tools/compare_prior_inference.py "${COMMON[@]}" \
  --checkpoint "$CHECK/best.pth" --strategy fixed_single --output "${CHECK}_prior"
```

## 正式对照

对每个窗口分别生成 center，再调用统一启动器。将前一节的 `TASK TO TP GRAPH` 换成表中对应值，更新 `DATA TARGET CENTER`。每次启动前选择空闲物理 GPU。先加 `--dry-run` 可核对实际命令。

| TASK | TO | TP | GRAPH |
| --- | ---: | ---: | --- |
| twitter | 3600 | 259200 | `twitter_A_images_o3600_p259200` |
| twitter | 10800 | 259200 | `twitter_A_images_o10800_p259200` |
| weibo | 1800 | 86400 | `weibo_o1800_p86400` |
| weibo | 3600 | 86400 | `weibo_o3600_p86400` |
| hashtag | 86400 | 2419200 | `hashtag_o86400_p2419200` |
| hashtag | 259200 | 2419200 | `hashtag_o259200_p2419200` |

```bash
"$TRAIN_PY" -B tools/launch_two_way_tpp.py --dataset "$TASK" --observation "$TO" \
  --future-bins 7 --tpp-beta 0.13 --retrieval-center-cache "$CENTER" --gpu "$GPU"
```

与历史两路 + TPP 0.13 对齐的训练配方为 batch 64、50 epochs、patience 10、AdamW、学习率 0.001、weight decay 1e-6、梯度裁剪 5、KL 权重 0.4、重建权重 0.5、观测 ODE 能量正则 0.1、未来 ODE `rtol=1e-5 / atol=1e-7`。用验证集单次先验 `log2` MSLE 选择 best，在最终测试报告记录同窗口指标。
