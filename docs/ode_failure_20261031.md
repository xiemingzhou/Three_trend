# A版无图训练：前三轮记录与未来ODE异常定位

定位实现提交：`7085d03`。这是诊断补丁，不是已经确认根因后的数值修复。

2026-10-31最新进展：用户已回传同一故障PT的三组前向对照，原float32容差精确复现故障，收紧容差的float32和高精度参考均通过。下方“根因待数值对照”的文字保留为当时状态；当前采用本页末尾的精度调整及重新运行步骤。单次快照通过不等于长期训练或反向检查已通过。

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

## 同一快照的数值对照与此次调整

用户回传的PT对照来自`ode_failure_epoch3_step160_a583c960.pt`，torch=2.7.1+cu128、cuda:0。原容差下的故障精确复现，隐状态和累计状态非有限计数均为0；批内sample_index=19，即级联`1534901786540130306`，从根帖0到3小时的累计log值变为-0.0021432293578982353。

| 对照 | dtype | rtol / atol | 全批最小采样增量 | 结果 |
|---|---|---|---:|---|
| 原精度 | float32 | 1e-3 / 1e-4 | -0.00214322936 | REJECTED |
| 收紧容差 | float32 | 1e-5 / 1e-7 | 0.00710892957 | VALID |
| 高精度参考 | float64 | 1e-7 / 1e-9 | 0.00711047256 | VALID |

收紧容差的float32在全部输出点上相对高精度参考最大绝对差为3.420738935666634e-5。本报告来自用户粘贴的对照JSON，未声称本地直接读取或运行服务器PT。该结果强烈支持此故障受数值求解精度影响；不把全批最小值冒充该级联在新精度下的具体值，也不扩大为所有批次已稳定。

原VNOIP快照`tools/reference_vnoip.py`在训练后验、训练先验及预测三处显式使用dopri5、rtol=1e-3、atol=1e-4；本项目原容差确实继承该源码，而非误用库默认值。原源码没有当前累计轨迹的非有限/单调性保护，故“不报同样错误”不能证明原输出严格单调。原增长率含phi/(1-Phi+1e-6)，本项目使用此前已记录的稳定尾部计算，两者不声称逐浮点值完全相同。

本次用户授权基于上述对照调整未来累计ODE：

- 默认改为float32下rtol=1e-5、atol=1e-7，覆盖底层积分、标量head、完整model和生产构造器。训练入口可用`--future-ode-rtol`及`--future-ode-atol`显式配置；仅调整未来ODE，不改ConCat观测ODE。
- 模型结构、速率公式、后验/先验机制、损失系数及批次保持原样。该精度变化会影响数值求解和梯度，不声称与旧数值结果逐位相同；耗时变化需实测。
- 启动日志/run_config/report记录model_config中的rtol/atol和model_dtype；checkpoint按实际head配置记录精度，不会只记录工厂默认值。
- 未记录精度的历史正式v2 checkpoint按旧rtol=1e-3、atol=1e-4解释。严格resume要求精度一致，因此新默认精度拒绝直接续训旧检查点；旧精度可用显式旧参数重现。新精度使用新运行目录，保留旧best/last和缓存，不混用旧精度的best验证分数。
- `--check-backward`让隔离工具对每个有效前向结果检查初态及ODE参数的有限梯度，无优化器更新。明确区分FINITE、NONFINITE、MISSING_GRADIENT、ERROR及轨迹无效时不运行反向，不把“前向VALID”当作反向已通过。
- 单调性阈值仍为1e-6，NaN/Inf和轨迹保护仍保留。若新精度仍触发有限小幅回退，再依据降幅、频率和高精度重算结果评估告警/重算/终止策略；本次不提前关闭保护，不截平轨迹或跳过坏batch。

服务器先运行相关回归检查及实际快照反向对照：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
python -B -m unittest discover -s tests -p 'test_training_config.py' -v
python -B -m unittest discover -s tests -p 'test_cumulative_ode.py' -v
python -B -m unittest discover -s tests -p 'test_popularity_training.py' -v
python -B -u tools/inspect_ode_failure.py \
  --snapshot outputs/twitter_A_no_images_bs64_20261030_181704/ode_failure_epoch3_step160_a583c960.pt \
  --check-backward
```

原容差original仍REJECTED是工具有意保留的基线复现；重点要求tighter为VALID且backward.status为FINITE。float64只是对照，正式训练仍为float32。服务器神经测试不能有skip；若反向ERROR或NONFINITE，先回传结果，不直接开始长训练。

用户当前目标是恢复包含图片的完整框架训练，而非图片收益消融。有图预处理成功后，沿用现有完整训练命令并显式加入`--future-ode-rtol 1e-5 --future-ode-atol 1e-7`，使用新输出目录，不传旧`--resume`。现有同源raw/图/粉丝/K=7标签缓存可复用，不因未来ODE精度变化重做预处理。有图缓存应位于`data/twitter_A_images/`，与旧无图缓存分开；完整有图训练是否完成仍以服务器回传为准。

本次修改本地全套91项：65项通过，26项因缺少神经依赖跳过；新默认精度反向测试、真实快照反向及长期训练均待服务器。77份Python语法及来源对照通过，隔离工具help通过；保留既有GraphWave Python-2例外及ResourceWarning。不能把此前的前向对照或本地纯配置检查写成反向/完整训练已通过。
