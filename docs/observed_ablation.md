# ConCat观测输出的三组直接监督消融

2026-11-05新增图摘要拼接/main上层直接监督两组，见[新增两组说明与服务器命令](observed_graph_ablation_20261105.md)。原三组分支及其历史实验保持不变。

共同起点：main `e7b1985f9e08d128adab7aaf2003917f4f11d42f`。三个分支使用相同实现，只有`training/observed_config.py::BRANCH_READOUT`的固定值不同，CLI不能将一个分支切换为另一种读出。

| 分支 | 固定读出 | 输入宽度 |
|---|---|---:|
| `ablation/h-obs` | `h_obs` | 64 |
| `ablation/h-obs-integral` | `h_obs`拼接`log1p(integral)` | 65 |
| `ablation/h-obs-integral-follower` | 上述65维拼接现有FollowerTCN的64维输出 | 129 |

## 计算和监督边界

- 新入口`tools/train_observed.py`，独立于原`tools/train_trends.py`。原变分模型、入口和历史检查点保留。
- 保留多模态两级SuperGAT→ConCat；`h_obs, integral = temporal_result[:2]`来自`model/spatiotemporal.py`。GNN的逐事件输出继续影响ConCat，因此三组都不是“无GNN”。
- 不使用独立图摘要g和三路门控。图编码原函数仍会计算均值摘要，但摘要不接预测头，也无专属可训练投影；不将“未使用”写成“未计算”。
- 不构建或执行先验p、后验q、未来ODE、曲线编码、采样、seq_feature；不执行未来重构、KL或终态对齐。正式输入无观测曲线编码和未来标签。
- 三组标量头均为`Linear(D,128)→ReLU→Linear(128,64)→Linear(64,1)→Softplus`。D分别为64/65/129；h_obs组复用MMCas原64维预测头。新增输入仅增加第一层权重，隐藏层宽度固定；参数数目与输入宽度写入run_config。相同seed下骨干初始化相同，但不声称读出初始化或训练随机路径完全相同。
- 显式目标仅为未来新增总量的`log2(1+count)` MSLE。观测ConCat能量正则0.1仍经自定义backward生效，不计入日志objective；观测rtol=atol=1e-6。
- integral是模型强度积分，并非实际观测转发数。h_obs组仍计算积分，但不送入预测头。后两组使用`log1p(clamp_min(integral,0))`，延续原融合模块的变换。
- 仅第三组构建、执行FollowerTCN。粉丝输入保留完整观测期6箱×3通道，包含根帖，仍是事件用户属性统计。前两组仍加载粉丝sidecar以对齐ID和标签，TCN及其缺失向量不构建、不执行；逐事件用户属性仍在GNN/ConCat中。
- 不训练TPP负对数似然，也不新增SuperGAT attention辅助损失。

## 数据、选模与身份

仅使用现有Twitter A有图缓存；原始源指纹、3h/24h七箱任务、max_seq=100、17248/3696/3695样本数受入口校验。缓存完整指纹存入配置/检查点。根帖不计标签，不重建缓存、下载或编码图片。

训练保持seed7、batch64、AdamW(lr=0.001, weight_decay=1e-6, betas=(0.9,0.999))、固定学习率、clip5、50轮上限、patience10。按全验证集未舍入log2 MSLE选best；预测确定性，不再存在先验/后验口径。

启动脚本总是传`--skip-test`，探索阶段不产生测试集指标。固定方案后需要最终测试时另行明确安排，不用测试结果调参。最终best会保存`valid_predictions.json`和含raw/log分组指标的report。

每轮只汇总首批次各模块裁剪前梯度及末批次总范数，不逐batch转储张量。ConCat梯度包含隐式能量正则。前向/反向非零不等于该分支有预测收益。

新检查点schema为`observed_popularity_training_v1`；拒绝跨读出、代码提交、数据、训练参数和设备恢复，也不接受原变分检查点。输出目录必须新建，不覆盖旧文件。

## 服务器手动检查和启动

以下操作由用户执行。一次切换一个分支，分支名在上表选择；代码不会自动更新或启动服务器任务。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch ablation/h-obs
git pull --ff-only
conda activate xmz_concat

# 后台仅检查，不完整训练。脚本打印日志、PID、查看与停止命令。
bash tools/launch_observed.sh check
```

先确认对应日志出现`CHECK_PASSED_NOT_TRAINED`，`preflight.json`为`PREFLIGHT_PASSED`，再启动本分支训练：

```bash
bash tools/launch_observed.sh train
```

训练入口本身也强制先用最短/最长TRAIN样本检查B=2/B=1前反向、未来标签隔离、缺图mask隔离，以及无TCN组的粉丝输入隔离。检查失败直接退出；通过后丢弃检查模型/优化器、重置seed，正式模型重新初始化，仅用TRAIN观测初始化ActNorm。检查不会先看验证或测试标签。

完成当前分支后，将上述`git switch`分支名换成另外两项，重复check/train。启动后的进程已加载当前代码，但建议分支间串行运行，避免多个进程争用同一GPU。新目录按读出/动作/seed/时间区分，日志及PID位于目录旁边。

```bash
# 用启动脚本打印的真实路径/PID替换，不要直接复制占位符。
tail -n 50 -f outputs/实际运行目录.log
ps -p 实际PID -o pid,etime,args
kill -TERM 实际PID
```

Ctrl+C只退出tail。TERM停止不保存半个epoch；已完成epoch的last.pth可在原分支原提交下恢复：

```bash
TT_RESUME='outputs/实际运行目录'
nohup python -B -u tools/train_observed.py \
  --resume "$TT_RESUME/last.pth" --epochs 50 --skip-test \
  > "${TT_RESUME}.resume.log" 2>&1 < /dev/null &
echo $! > "${TT_RESUME}.resume.pid"
tail -n 50 -f "${TT_RESUME}.resume.log"
```

该恢复命令使用共同默认缓存/seed7/cuda:0/训练参数；若原运行显式使用其他参数，必须逐项原样传回。`TT_SEED`、`TT_DEVICE`可覆盖启动脚本默认值，例如`TT_DEVICE=cuda:1 bash tools/launch_observed.sh check`，但首轮三组应保持共同配置。

## 本地验证边界

新增测试覆盖三个实际模型在合成不同长度图上的前向/反向、原GNN/ConCat/TCN有效梯度、缺图与标签隔离、精确特征拼接、骨干同seed初始化、checkpoint/RNG/优化器恢复和跨组配置拒绝。它们不替代服务器真实Twitter A缓存预检，也不代表三组完整训练已经跑完。

2026-11-04本地使用`D:/anaconda3/envs/xmz_concat_local/python.exe`、PyTorch 2.7.1+cpu、torchdiffeq 0.2.3，以及单独装在忽略目录`outputs/observed_test_dependencies`中的项目指定PyG 2.3.1。原有环境未安装/升级包。完整回归115项通过、无跳过，新增9项中包含三个真实模型的合成图数值检查；Git Bash语法检查通过。保留原有`ResourceWarning`和弃用警告。该CPU环境不作为服务器吞吐或数值逐位复现的保证。

```bash
python -B -m unittest discover -s tests -p test_observed_training.py -v
```
