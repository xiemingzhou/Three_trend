# 两路门控与观测期 TPP 似然实验

`ablation/full-no-graph-gate-tpp-loss` 从 `ablation/full-no-graph-gate@fd5af2d` 创建，保留该版本的 Hashtag 数据接入。条件 `c` 由 ConCat 观测状态与强度积分、粉丝 TCN 两路门控生成，维度为 64。两级 GNN 为 ConCat 提供逐事件表示，先验、后验、未来累计 ODE 和标量预测头使用完整变分路线。

本次复用 `observed-tpp-loss` 的似然损失接入提交 `3583f3a`。原三路 TPP 实验的测试结果对应原分支，本次两路加 TPP 的服务器效果待训练。

## 似然来源与归约

ConCat 原版在 `model/temporal/neural.py::logprob` 计算每条级联的事件对数强度之和减去观测窗口强度积分。在 `train.py` 第 201–205 行将 batch 对数似然之和除以有效事件数，再以 `0.1` 权重加入损失。本项目复用同一次 ConCat 前向返回的 `unvalidated_loglik` 和 `node_mask`，在 `model/objectives.py::task_objective` 接入。

```text
loglik_b = sum_valid_events(log(lambda(t_i) + 1e-8)) - Lambda_b
tpp_nll = -sum_b(loglik_b) / sum(node_mask)
loss = MSLE_q + 0.5 * (reconstruction_q + reconstruction_p)
       + 0.4 * (KL(q||p) + terminal_alignment) + tpp_beta * tpp_nll
```

事件项包含根帖和保留事件，padding 跳过。事件强度在 GRU 更新前读取。图输入截断后，GRU 和事件求和使用保留事件，强度积分继续至归一化观测截止 `1`。例如 150 个观测事件只保留前 100 个，最后保留事件位于 `0.6`，积分仍覆盖 `0.6` 至 `1`。实现沿用 ConCat 的四项返回接口。

`--tpp-beta` 默认 `0`，本次实验显式传 `0.1`。`run_config.json` 和检查点记录 `objective_weights.tpp_beta`。`history.jsonl` 按有效事件数汇总每轮 `tpp_nll` 并记录 `tpp_event_count`。旧检查点缺失权重字段时补为 `0`，改变权重时从头训练。同配置续训使用原运行目录的 `last.pth`。

ConCat 的观测 ODE 能量正则继续使用 `--observed-otreg-strength 0.1`，通过自定义反向传播参与梯度计算。

## 未来 ODE 回落记录

复用 `observed-tpp-loss@7ce54c2` 的处理。正式训练、验证和最终测试对超过 `1e-6` 的有限回落记录 `ODE_DECREASE` 并继续使用原始曲线。`history.jsonl` 分开统计先验和后验的受影响样本比例、区间数和最大回落。遇到 `NaN`、`Inf` 或非有限相邻差值时仍中断并保存训练失败快照。求解容差为 `rtol=1e-5`、`atol=1e-7`。

旧两路无 TPP 3h→72h 运行曾因有限回落中断。本分支的回落处理是额外的运行行为变更，比较历史运行时需记录这一差异。

## 训练入口与配方

正式训练入口为 `tools/train_trends.py`。两路加 TPP 需同时显式指定 `--fusion observed-follower --tpp-beta 0.1`，省略时分别为三路与权重 `0`。数据准备仍可复用原分支的工具和缓存。

以下命令在 158 使用独立代码目录 `/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp`，运行 Twitter A 有图 1h→72h、K=7、seed 7。缓存来自 `Three_trend_2/data/twitter_A_images_o3600_p259200`。Python 使用既有 `xmz_concat` 环境。

```bash
ssh -o BatchMode=yes gpu-158
```

首次在 158 准备独立目录。代码、日志和检查点写入新目录，已有缓存通过软链接读取。

```bash
(
set -e

PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
CODE="$PROJECTS/Three_trend_full_no_graph_gate_tpp"
BRANCH=ablation/full-no-graph-gate-tpp-loss
GRAPH_DATA=twitter_A_images_o3600_p259200
CACHE="$PROJECTS/Three_trend_2/data/$GRAPH_DATA"
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python

test -x "$PYTHON_BIN" || { echo "找不到 Python：$PYTHON_BIN" >&2; exit 1; }
for file in datasets.pkl global_3600.pkl follower_to3600_l6_v1.pkl \
  future_to3600_tp259200_k7_v1.pkl train_t3600_s100.pkl \
  valid_t3600_s100.pkl test_t3600_s100.pkl image_preprocessing.json; do
  test -r "$CACHE/$file" || { echo "找不到缓存：$CACHE/$file" >&2; exit 1; }
done

cd "$PROJECTS"
git clone --branch "$BRANCH" --single-branch \
  https://github.com/xiemingzhou/Three_trend.git "$CODE"
cd "$CODE"
git switch "$BRANCH"
git log -1 --oneline
mkdir -p data outputs
ln -sT "$CACHE" "data/$GRAPH_DATA"
)
```

准备完成后执行后台训练。若在后续新运行前同步代码，可先在该独立目录执行 `git pull --ff-only origin ablation/full-no-graph-gate-tpp-loss`。命令会先显示 GPU 状态，再要求输入本次 Twitter 训练使用的一张物理 GPU 编号。该进程通过 `CUDA_VISIBLE_DEVICES` 选择物理卡，模型内部继续使用逻辑 `cuda:0`。

```bash
(
set -e

cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp
test "$(git branch --show-current)" = ablation/full-no-graph-gate-tpp-loss
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
TO=3600
TP=259200
GRAPH_DATA=twitter_A_images_o3600_p259200
DATA_DIR="data/$GRAPH_DATA"
nvidia-smi
read -r -p '输入本次 Twitter 训练使用的物理 GPU 编号: ' GPU
[[ "$GPU" =~ ^[0-9]+$ ]] || { echo '请填写一张物理卡的数字编号' >&2; exit 1; }
RUN="outputs/${GRAPH_DATA}_k7_observed_follower_tpp0p1_seed7_gpu${GPU}_$(date +%Y%m%d_%H%M%S)"

mkdir -p outputs
nohup env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" -B -u tools/train_trends.py \
  --route variational --fusion observed-follower --tpp-beta 0.1 \
  --graph-data "$GRAPH_DATA" \
  --global-cache "$DATA_DIR/global_${TO}.pkl" \
  --follower-cache "$DATA_DIR/follower_to${TO}_l6_v1.pkl" \
  --target-cache "$DATA_DIR/future_to${TO}_tp${TP}_k7_v1.pkl" \
  --max-seq 100 --epochs 50 --patience 10 --batch-size 64 --seed 7 --device cuda:0 \
  --lr 0.001 --weight-decay 1e-6 --clip-norm 5 --kl-beta 0.4 --mse-beta 0.5 \
  --attribute-graph-direction bidirectional --observed-otreg-strength 0.1 \
  --future-ode-rtol 1e-5 --future-ode-atol 1e-7 --log-every 25 \
  --output "$RUN" > "${RUN}.log" 2>&1 < /dev/null &

printf '%s\n' "$!" > "${RUN}.pid"
printf 'PHYSICAL_GPU=%s\nPID=%s\nLOG=%s/%s.log\nREPORT=%s/%s/report.json\n' \
  "$GPU" "$(cat "${RUN}.pid")" "$PWD" "$RUN" "$PWD" "$RUN"
tail -n 50 -f "${RUN}.log"
)
```

Ctrl+C 退出 `tail` 后，后台训练继续。完成标记为 `COMPLETE`，最终结果见打印的 `REPORT` 路径。

若运行 3h→72h，使用对应的独立目录，例如 `Three_trend_full_no_graph_gate_tpp_3h72h`。准备阶段将 `GRAPH_DATA` 改为 `twitter_A_images_o10800_p259200`，`CACHE` 改为 `$PROJECTS/Three_trend/data/$GRAPH_DATA`，文件检查中的 `3600` 相应改成 `10800`。训练阶段进入该目录，设置 `TO=10800` 和同一个 `GRAPH_DATA`，另选本次使用的物理 GPU，`TP=259200`、K=7 和其余训练参数沿用上例。

同一份缓存、窗口、设备、种子和训练参数下，以两路门控的 `tpp_beta=0` 为对照。按验证集单次先验 `log2` MSLE 选 best 后执行最终测试。已完成的 Twitter 1h→72h 两路无 TPP 运行 `twitter_A_o3600_p259200_k7_full_no_graph_gate_seed7_20261114_071724` 可作历史对照，其验证 MSLE 为 `0.911763`，测试 MSLE 为 `0.919940`。

## 158 微博与 Hashtag 多 GPU 训练

复用上文的独立代码目录，先拉取新提交，再启动各组训练。

```bash
ssh -o BatchMode=yes gpu-158
```

在 158 执行以下同步与缓存链接命令。Hashtag 使用已完成重新预处理的两个带后缀目录。原先不带后缀的 Hashtag 目录缺少 train、valid、test 图缓存。

```bash
(
set -e
cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp
git switch ablation/full-no-graph-gate-tpp-loss
git pull --ff-only origin ablation/full-no-graph-gate-tpp-loss
mkdir -p data outputs

PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
link_cache() {
  local source="$1" destination="data/$2"
  if [ -e "$destination" ] || [ -L "$destination" ]; then
    test "$(readlink -f "$destination")" = "$(readlink -f "$source")" || {
      echo "已有缓存链接指向不同目录：$destination" >&2
      return 1
    }
  else
    ln -sT "$source" "$destination"
  fi
}

link_cache "$PROJECTS/Three_trend_weibo/data/weibo_o1800_p86400" weibo_o1800_p86400
link_cache "$PROJECTS/Three_trend_weibo/data/weibo_o3600_p86400" weibo_o3600_p86400
link_cache "$PROJECTS/Three_trend_hashtag/data/hashtag_o86400_p2419200_158_20261115_200557_3697795" hashtag_o86400_p2419200
link_cache "$PROJECTS/Three_trend_hashtag/data/hashtag_o259200_p2419200_retry_20261115_203849_3395487" hashtag_o259200_p2419200
)
```

四组均使用完整变分路线、两路门控、TPP 权重 `0.1`、K=7、seed 7 和上文固定训练配方。微博使用原有无图缓存，Hashtag 使用有图缓存。

| 数据集 | 观测窗口 | 预测新增转发区间 | 启动参数 |
|---|---|---|---|
| 微博 | 0–0.5h | (0.5h,24h] | `--dataset weibo --observation 1800` |
| 微博 | 0–1h | (1h,24h] | `--dataset weibo --observation 3600` |
| Hashtag | 0–1天 | (1天,28天] | `--dataset hashtag --observation 86400` |
| Hashtag | 0–3天 | (3天,28天] | `--dataset hashtag --observation 259200` |

新入口 `tools/launch_two_way_tpp.py` 复用 `dataset_protocol.train_arguments` 的训练配方，显式附加 `--fusion observed-follower --tpp-beta 0.1`。每次启动只给该子进程设置一个 `CUDA_VISIBLE_DEVICES`，训练内部使用逻辑 `cuda:0`，各组生成独立的输出目录、日志、PID 和 `.launch.json`。

先用 `nvidia-smi` 确认空闲 GPU。以下物理卡号 0、1、2、3 是四卡并行示例，执行前可按实际空闲卡号替换。若当前 shell 已设置 `CUDA_VISIBLE_DEVICES`，新入口会为每个训练子进程单独设置为 `--gpu` 的值。

```bash
cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
nvidia-smi

# 只检查四组缓存与命令，尚不启动训练。
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset weibo --observation 1800 --gpu 0 --dry-run
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset weibo --observation 3600 --gpu 1 --dry-run
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset hashtag --observation 86400 --gpu 2 --dry-run
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset hashtag --observation 259200 --gpu 3 --dry-run
```

检查成功后，执行下面四条后台启动命令。每条启动后立即返回，可连续启动并行实验。

```bash
cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python

"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset weibo --observation 1800 --gpu 0
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset weibo --observation 3600 --gpu 1
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset hashtag --observation 86400 --gpu 2
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset hashtag --observation 259200 --gpu 3
```

启动器会打印每组 `OUTPUT`、`LOG`、`REPORT` 和精确的日志查看命令。后台训练由独立会话运行，终端断开后继续。最终报告仍由正式训练入口生成，按验证集单次先验 MSLE 选 best 并完成最终测试。需要再运行同一组时，新入口会新建运行目录。续训使用 `tools/train_trends.py --resume` 并传入原配置。

## 本地验证

2026-11-21，配置、数据协议、两路训练、变分模型与累计 ODE 的 72 项相关测试通过。两路模型的 TPP NLL 与手算归约一致，梯度可到达两级 GNN。记录模式保留有限回落原值和级联 ID，非有限值仍拒绝。

使用 4 条训练、2 条验证和 2 条测试的 CPU 合成缓存，通过正式入口训练 1 轮，按相同权重恢复至累计 2 轮并完成最终先验测试，再用 `compare_prior_inference.py --strategy fixed_single` 完成独立先验评估。两轮各计入 10 个有效事件，检查点保存两路配置与 `tpp_beta=0.1`，改变 TPP 权重的续训被拒绝。服务器全量训练及预测效果待实测。

多 GPU 启动入口的 3 项本地测试通过，覆盖四个任务的固定配方、每个子进程的 GPU 隔离、独立输出，以及缺失缓存和错误图片模式的拒绝。已在 158 只读确认上述四组真实缓存的文件齐全、任务配置匹配、图片元数据和预处理完成状态有效，7 段 Bash 命令通过 `bash -n`。本次未启动服务器训练。
