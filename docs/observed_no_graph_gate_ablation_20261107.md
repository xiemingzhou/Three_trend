# 去掉门控中的直接图摘要：运行指南

## 1. 这组实验检验什么

新分支：`ablation/main-upper-no-graph-gate`，默认读出：`main_upper_no_graph_gate`。
起点是已跑上层门控分支`ablation/main-upper-direct`的`e7f426738330c70abee005b91f7056ff06a60be1`。
对照目录：`twitter_A_main_upper_train_seed7_20261105_193343`，best epoch=21（从0编号），验证MSLE约0.845379。

原版：图摘要g、ConCat观测摘要o、粉丝TCN特征f，三路Softmax加权。
本组：仅o、f两路Softmax加权，融合条件仍为64维，后接原64→128→64→1预测头。

```text
两级GNN → spatial_events → ConCat → h_obs＋log1p(integral) → 原观测投影 o ┐
完整观测期粉丝统计 → 原FollowerTCN → f ──────────────────────────────┴→ 两路门控 → 预测头
```

图摘要不进入权重计算，也不进入加权求和。图40→64投影已从最终模型移除。
两个GNN仍实际执行，并通过ConCat影响预测；图摘要均值池化仍计算，但结果不用于预测。
因此这组不是“无GNN”，也不等同于已有`h_obs_integral_follower`直接拼接组。
本组保留观测投影和门控，且预测头输入仍为64维，而直接拼接组输入为129维。

新权重顺序固定为`[observed, follower]`，每条级联的两个权重和为1，不保留无效第三权重。
公式为`w=softmax(W[o;f]+b)`，`c=w_o*o+w_f*f`，门控层128→2。

## 2. 初始化、损失和固定配方

同seed先调用原上层三路工厂初始化，再只替换融合模块。保留原骨干、观测投影、TCN和预测头的初值。
新门控从未训练的原门控取行`1:3`、列`64:192`以及对应偏置；替换层构造不推进随机状态。
没有从旧best/last加载权重。原`main_upper`三路模型的构造和前向行为保留。

训练是未来新增总量的`mean((log2(1+prediction)-log2(1+target))**2)`。
观测ODE能量正则0.1仍经自定义反向传播生效，不直接加入日志objective。
不构造或运行未来ODE、先验、后验、CurveEncoder；不增加TPP似然或其他辅助损失。

固定Twitter A原数据与级联ID划分17248/3696/3695，观测0–3小时，标签为3–24小时新增转发，根帖不计标签。
有图缓存、max_seq100和完整标签/粉丝事件保持不变，不筛小级联，不下载/预编码/预处理数据。
seed7，batch64，lr0.001，weight_decay1e-6，clip_norm5，epochs50，patience10。
AdamW betas=(0.9,0.999)，无学习率调度，观测ODE rtol/atol=1e-6。
沿用未舍入的验证MSLE选best；该分支训练入口默认跳过test，启动脚本也显式传`--skip-test`。

## 3. 服务器先check，再单独train

仅在实际运行的服务器选一条项目路径：

```bash
# 139
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
```

```bash
# 158
cd /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend
```

确认工作区修改已保留和处理后切换新分支，不reset或覆盖旧实验：

```bash
git status --short --branch
git fetch origin
git switch ablation/main-upper-no-graph-gate
git pull --ff-only origin ablation/main-upper-no-graph-gate
git log -1 --oneline
```

沿用上层门控实验的实际环境，不使用新版MMCas的专用环境替代。139通常为`conda activate xmz_concat`；
158若使用共享环境前缀，则为`conda activate /mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat`。
根据实际环境激活后执行：

```bash
python -B -c 'import sys; from training.observed_config import BRANCH_READOUT; print(sys.executable); print(BRANCH_READOUT)'
bash tools/launch_observed.sh check
```

应打印`main_upper_no_graph_gate`。check以nohup后台运行，启动器打印输出目录、日志路径、PID、查看/停止命令。
它只用TRAIN样本做小批量前反向及隔离检查，不执行完整valid/test评估；仍会核对各缓存的指纹。
每次使用新目录，不能复用旧组的检查输出。

等待`CHECK_PASSED_NOT_TRAINED`后，检查新输出目录中的`preflight.json`：

| 字段 | 预期 |
|---|---|
| status | PREFLIGHT_PASSED |
| graph_summary_computed | true |
| graph_summary_used | false |
| graph_projection_executed | false |
| gnn_to_concat_executed | true |
| follower_executed / gating_executed | true / true |
| gate_branch_order | observed, follower |
| future_ode_executed | false |
| observed_energy_regularization_active | true |

`isolation_checks`须包含`future_labels`、`unused_graph_gate_weights`、`unused_graph_prediction`。
改变已池化图摘要、保持其他编码固定时，门控权重和预测均须不变。
必要梯度组为tweet_gnn、cascade_gnn、observed_concat、predictor、follower、observed_projection、gate。
不应再有graph_projection梯度组。诊断反向还会拒绝图摘要意外收到直接梯度的情况。

只有本次check通过后，才由用户单独启动正式训练：

```bash
bash tools/launch_observed.sh train
```

启动器仍使用已约定的四个相对缓存路径，输出名包含读出、check/train、seed和时间。
不自动连着运行下一步，训练本身也会先进行预检并丢弃预检模型，再重新设置seed构建生产模型。

## 4. 查看、停止、恢复和结果解释

使用启动器打印的实际路径和PID替换下面占位内容：

```bash
tail -n 60 -f outputs/实际运行目录.log
ps -p 实际PID -o pid,etime,args
# 仅在确认PID属于本次任务且需要停止时执行
kill -TERM 实际PID
```

Ctrl+C只退出tail。旧日志、缓存和检查点保留。
恢复必须使用原分支、原提交、原参数及本组自己的last.pth；新旧读出检查点身份不同，不允许交叉恢复：

```bash
TT_RESUME='outputs/实际运行目录'
nohup python -B -u tools/train_observed.py \
  --resume "$TT_RESUME/last.pth" --epochs 50 --skip-test \
  > "${TT_RESUME}.resume.log" 2>&1 < /dev/null &
echo $! > "${TT_RESUME}.resume.pid"
tail -n 60 -f "${TT_RESUME}.resume.log"
```

回传run_config、preflight、history.jsonl、report、valid_predictions和完整日志。
报告应为`fusion_kind=observed_follower_two_way_softmax`，gate_summary仅有两路。
后续按验证集决定方案，test留待固定方案后统一报告，不按test反复挑选。

相对0.845379若更好，支持直接图摘要通路可能冗余或干扰；若更差，支持它在ConCat之外提供帮助；
若接近，只能说本seed下直接通路贡献有限。GNN→ConCat仍保留，任何结果都不能据此声称“GNN无效”。
初阶段只跑seed7；稳定性结论需要后续受控多seed对照。

## 5. 本地验证边界

本地仅执行合成CPU前后向及回归测试，不将它写成服务器真实Twitter A检查或完整训练通过。
初始化、门控权重、未用图摘要隔离、预测损失、缺图/未来标签隔离、GNN经ConCat反向、检查点身份与恢复均有检查。
关闭能量正则的额外诊断仅用于证明预测损失对GNN的有效梯度，正式运行仍固定0.1。
测试记录见`observed_no_graph_gate_validation_20261107.json`。
