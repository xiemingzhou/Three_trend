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

## 158 统一训练目录与命令

六组两路门控＋TPP 实验统一在 `/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp` 运行。各组通过 `data/` 下的软链接读取自己的缓存，训练日志、PID、检查点和结果报告写入同一项目的 `outputs/`，每次启动使用独立的运行名。

### 1. 登录、同步代码并链接六组缓存

```bash
ssh -o BatchMode=yes gpu-158
```

登录后执行下面整段。已有项目目录会切到实验分支并快进更新，首次使用会克隆。重复执行时会复用已指向正确来源的缓存链接。Twitter 3h→72h 的缓存链接也在这里建立。

```bash
(
set -e

PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
CODE="$PROJECTS/Three_trend_full_no_graph_gate_tpp"
BRANCH=ablation/full-no-graph-gate-tpp-loss

if [[ ! -e "$CODE" ]]; then
  git clone --branch "$BRANCH" --single-branch \
    https://github.com/xiemingzhou/Three_trend.git "$CODE"
fi
cd "$CODE"
git switch "$BRANCH"
git pull --ff-only origin "$BRANCH"
git log -1 --oneline
mkdir -p data outputs

link_cache() {
  local source="$1" destination="data/$2"
  if [[ ! -d "$source" ]]; then
    printf '找不到缓存目录 %s\n' "$source" >&2
    return 1
  fi
  if [[ "$destination" -ef "$source" ]]; then
    return
  fi
  ln -sT "$source" "$destination"
}

link_cache "$PROJECTS/Three_trend_2/data/twitter_A_images_o3600_p259200" twitter_A_images_o3600_p259200
link_cache "$PROJECTS/Three_trend/data/twitter_A_images_o10800_p259200" twitter_A_images_o10800_p259200
link_cache "$PROJECTS/Three_trend_weibo/data/weibo_o1800_p86400" weibo_o1800_p86400
link_cache "$PROJECTS/Three_trend_weibo/data/weibo_o3600_p86400" weibo_o3600_p86400
link_cache "$PROJECTS/Three_trend_hashtag/data/hashtag_o86400_p2419200_158_20261115_200557_3697795" hashtag_o86400_p2419200
link_cache "$PROJECTS/Three_trend_hashtag/data/hashtag_o259200_p2419200_retry_20261115_203849_3395487" hashtag_o259200_p2419200
)
```

### 2. 选择 GPU 并启动需要的任务

在同一个目录执行以下公共命令。`GPU=3` 是示例，换成这次任务使用的空闲物理 GPU 编号。

```bash
cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_full_no_graph_gate_tpp
PYTHON_BIN=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
nvidia-smi
GPU=3
```

从下面选择要启动的一行。补跑此前因缺少缓存链接而退出的 Twitter 3h→72h 用第二行。并行启动下一组前，把 `GPU` 改为另一张空闲卡的编号。每个后台进程都按启动时的 `--gpu` 设置 `CUDA_VISIBLE_DEVICES`，进程内使用 `cuda:0`。

```bash
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset twitter --observation 3600   --gpu "$GPU"  # Twitter 1h→72h
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset twitter --observation 10800  --gpu "$GPU"  # Twitter 3h→72h
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset weibo   --observation 1800   --gpu "$GPU"  # 微博 0.5h→24h
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset weibo   --observation 3600   --gpu "$GPU"  # 微博 1h→24h
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset hashtag --observation 86400  --gpu "$GPU"  # Hashtag 1天→28天
"$PYTHON_BIN" -B tools/launch_two_way_tpp.py --dataset hashtag --observation 259200 --gpu "$GPU"  # Hashtag 3天→28天
```

若想先检查缓存与实际命令，可在所选命令的行尾注释前加 `--dry-run`。启动器会检查目标、粉丝、全局映射、三份图缓存和图片元数据。启动后会打印 `PID`、日志和最终 `report.json` 的路径，以及对应的 `tail` 命令。正式训练、验证和最终测试仍由 `tools/train_trends.py` 执行。

六组使用完整变分路线、`--fusion observed-follower --tpp-beta 0.1`、K=7、seed 7、batch size 64、最多 50 轮和 patience 10。Twitter A 和 Hashtag 使用有图缓存，微博使用无图缓存。以验证集单次先验 `log2` MSLE 选 best，并在结束后执行最终测试。

历史 Twitter 1h→72h 两路无 TPP 基线为 `twitter_A_o3600_p259200_k7_full_no_graph_gate_seed7_20261114_071724`，验证 MSLE 为 `0.911763`，测试 MSLE 为 `0.919940`。

## 本地验证

2026-11-21，配置、数据协议、两路训练、变分模型与累计 ODE 的 72 项相关测试通过。两路模型的 TPP NLL 与手算归约一致，梯度可到达两级 GNN。记录模式保留有限回落原值和级联 ID，非有限值仍拒绝。

使用 4 条训练、2 条验证和 2 条测试的 CPU 合成缓存，通过正式入口训练 1 轮，按相同权重恢复至累计 2 轮并完成最终先验测试，再用 `compare_prior_inference.py --strategy fixed_single` 完成独立先验评估。两轮各计入 10 个有效事件，检查点保存两路配置与 `tpp_beta=0.1`，改变 TPP 权重的续训被拒绝。

统一启动入口的 3 项本地测试通过，覆盖六个任务的缓存命名和固定配方、每个子进程的 GPU 隔离、独立输出，以及缺失缓存和错误图片模式的拒绝。新版文档的 4 段 Bash 命令在 158 通过 `bash -n`，Twitter 3h→72h 的七个必需源缓存文件均可读。
