# A版无图训练：前三轮记录与未来ODE异常定位

定位实现提交：`7085d03`。这是诊断补丁，不是已经确认根因后的数值修复。

## 用户回传的事实

2026-10-31用户粘贴三行训练历史及异常栈，未直接读取服务器文件或检查点。数据对应当前A版无图路线，每轮270次训练更新，验证3696条。

| epoch（从0开始） | 训练objective | 验证log2 MSLE | 验证MAE（原数量） | 秒/轮 |
|---|---:|---:|---:|---:|
| 0 | 2.503519 | 0.971734 | 3.410254 | 1310.90 |
| 1 | 1.580653 | 0.928250 | 3.330812 | 1313.21 |
| 2 | 1.469678 | 0.935448 | 3.358580 | 1342.24 |

这三轮约66.11分钟，平均22.04分钟/轮。验证最优为epoch=1，不是最后一轮。训练目标下降、验证先改善后小幅回升；这些均值不能排除某个后续批次的局部数值问题，也不能说明优于基线。尚无本次最终测试结果。

异常位于`train_step → variational_terms → posterior_path = self._solve(posterior_z)`，是后续训练中的后验未来ODE求解，不是最终测试、ConCat积分或图片解码报错。若历史完整且没有其他未回传轮次，应在epoch=3（第4轮）中断；实际步号原日志没有记录，仍待核实。

按当前入口，完整一轮后保存last/best：预期last为epoch=2，best来自epoch=1。这个推断需只读核对检查点元数据，不替用户确认文件存在。当前中断轮未保存的更新不能按既有epoch边界恢复协议保留；从last恢复会重做该轮，不需重建数据缓存。

## 原异常不能区分什么

`integrate_cumulative_trend`使用dopri5，rtol=1e-3、atol=1e-4；原保护同时检查隐状态非有限、累计状态非有限，或相邻累计状态下降超过1e-6。一条异常合并了三种情况，因此原栈不能判断究竟是NaN/Inf还是有限值下降。

`FutureODEFunc`采用稳定计算的非负截断正态期望作为累计状态导数。导数非负不等于任意数值求解输出都严格单调。torchdiffeq的[FAQ](https://github.com/rtqichen/torchdiffeq/blob/master/FAQ.md)说明自适应步长按误差估计及rtol/atol调整；源码在输出时刻使用[插值](https://github.com/rtqichen/torchdiffeq/blob/master/torchdiffeq/_impl/rk_common.py)。有限轨迹的小幅下降可能涉及求解误差/插值，但在没有具体降幅和非有限计数之前不能将其认定为根因。误差容差也不是轨迹单调性的保证或严格全局误差上界。

本次仅增强诊断：正常求解及返回值不改；dopri5、容差、负差阈值、速率公式、采样次序、模型权重布局和损失均不改。不截平/累积最大化轨迹，不跳过坏batch，不自动缩小学习率、调整batch或切换求解器。

## 新增的失败记录与隔离复现

- `CumulativeODEError`仍是`FloatingPointError`子类，附带非有限计数/位置、有限累计值范围、最小差分、下降示例及失败ODE快照。
- 正式训练在这种异常下写`ode_failure_epoch*_step*.json`及同名`.pt`，文件名唯一，不覆盖旧报告。JSON包含epoch/step/级联ID及具体异常；PT只含未来ODE网络参数、当次采样初态及求解配置，不保存整套训练权重或原始图数据。
- 快照**不是训练检查点**，不能传给`--resume`。若记录落盘失败，打印原因并保留原始数值异常，不用保存异常替换原异常。
- `--log-every`默认25，每轮第1步、每25步及末步打印进度，0关闭。日志参数不进入严格训练配置，因此可对已有检查点增加日志而不改变其采样/优化器配置。
- `tools/inspect_ode_failure.py`仅对这一份未来ODE分别运行原精度、较严容差和较严float64三次前向，输出JSON到终端；不加载图缓存/GNN/BERT，不更新权重、不执行任务训练，也不自动把诊断精度用于正式训练。精度对照通过不能单独证明反向和后续训练稳定。

## 服务器顺序

先拉取代码，在现有环境执行累计ODE相关测试。新增的两项诊断检查需无skip通过，其他已有神经检查也不应跳过：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
python -B -m unittest discover -s tests -p 'test_cumulative_ode.py' -v
```

将TT_FAILED_RUN设为本次实际失败目录，先只读检查，不能指向38条样例或其他轮次：

```bash
export TT_FAILED_RUN=/替换为本次失败训练目录
python -B - <<'PY'
import json, os
from pathlib import Path
import torch
folder = Path(os.environ['TT_FAILED_RUN'])
for name in ('last.pth', 'best.pth'):
    saved = torch.load(folder/name, map_location='cpu', weights_only=True)
    print(name, json.dumps({key: saved[key] for key in (
        'epoch', 'best_epoch', 'best_pop', 'device', 'training_config')}, ensure_ascii=False))
PY
```

确认last确为epoch=2、配置与原运行一致后，沿用原启动命令，将`--output`替换为`--resume "$TT_FAILED_RUN/last.pth"`，设`--epochs 4 --skip-test --log-every 25`，其余配置保持原样。最多重做第4轮以获取具体故障，暂不自动续跑到50轮；若该轮通过，只说明本次未复现，并非问题已修复。此恢复命令只在用户服务器手动执行。

若再次失败，日志会打印JSON和PT路径。对日志给出的**实际PT**做隔离对照，不要使用best/last作为snapshot：

```bash
python -B -u tools/inspect_ode_failure.py \
  --snapshot /替换为日志打印的ode_failure快照.pt
```

默认使用原设备，保持原设备有助于基线对照。回传失败JSON和这次对照输出即可，不需要先上传整个训练模型。若出现solver异常而非本项目轨迹检查，报告会区分`SOLVER_ERROR`；不把它当作轨迹检查通过。

## 图片下载回传

用户回传成功106115、跳过0、失败55196。按这两项计数合计161311，成功65.7829%、失败34.2171%。这是原下载器的文件/副本计数，不是唯一图片数、级联覆盖率或已解码有效率；原下载器任务异常计数和存在文件跳过仍有此前已说明的限制。本次没有重下图片或声称下载结果已验收。

当前运行仍用无图缓存，下载完成不会自动改变模型输入；没有证据把本次后验ODE异常归因于这次图片下载。未来有图对照需独立图片核验与新特征缓存，不覆盖当前无图缓存。

## 验证状态

本地全套88项：63项通过、25项因缺少神经依赖跳过，新增两项诊断数值/快照检查也尚未本地执行。来源/语法检查通过，77份Python文件解析；原MMCas图编码AST、ConCat字节及VNOIP网络构造保持原样。隔离工具`--help`通过。本轮没有读取真实检查点或运行服务器复现，因此根因和修复方案仍待失败数值对照，不宣称ODE已修复。
