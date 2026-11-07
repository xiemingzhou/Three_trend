# 完整变分ODE路线：VNOIP优化协议对齐

日期：2026-11-07。从main `e7b1985`新建`feat/vnoip-training-protocol`。初次提交c98a34f交付实现与可执行验证；随后服务器尝试遇到设备布局问题，回传及修复见第7节。目前尚未获得整体验收PASS或本轮新正式训练结果，不能声称指标改善。

## 1. 已确认范围

用户选定：betas=(0.9,0.98)、初始LR=0.002、逐更新cosine、关闭梯度裁剪；保留50轮、patience=10、batch64、seed7。先比较原3小时→24小时任务，避免与新72小时任务同时改变。

GNN、ConCat、粉丝TCN、三路门控、CurveEncoder、先验/后验、未来ODE、预测器、损失公式及权重、数据划分和指标均不改。观测ODE能量正则仍为0.1，未来ODE容差仍为rtol=1e-5、atol=1e-7。TPP似然、EMA评价、动态事件预算采样和非零warmup不加入。

这是一组优化协议组合对照，不是逐因素消融，也不是完整复现原VNOIP训练流程。不能将差异单独归因于cosine或裁剪，更不预设对齐后一定改善。

## 2. 来源审查：实际生效与未生效代码

来源：同级`VNOIP-main/VNOIP-main/train.py`、`model/utils/utils.py`、`README.md`。下方行号对应本次本地源码。

| 项目 | 原版代码实际行为 | main原行为 | 本轮处理 | 依据／检查点影响 |
|---|---|---|---|---|
| 参数组 | 按self_attns名称分两组，但两组没有不同超参；模型源码没有该属性名，静态预计匹配0 | 单组 | 单组完整覆盖；检查遗漏、重复和self_attns实际数量 | train.py:96–107；不复制空组或重命名模块 |
| AdamW | betas=(0.9,0.98)，weight_decay默认1e-6，eps未显式设置 | 默认betas=(0.9,0.999) | 显式betas和eps=1e-8；decay不变 | train.py:104–107、325；协议差异拒绝续训 |
| 初始LR | README各示例和parser均为0.002 | 正式实验0.001 | 新协议默认0.002 | README:34–50、train.py:287 |
| 调度 | 每步按0基itr计算；backward后、optimizer.step前设LR | 固定LR | 来源cosine公式，counter仅在成功step后增加 | train.py:133–167、utils.py:276–300；新增调度状态 |
| warmup | 默认0，README未覆盖；支持不等于实际启用非零warmup | 无 | 固定0并记录，无非零warmup CLI | train.py:323；不用额外warmup阶段 |
| 裁剪 | gradclip仅parser声明，训练循环不调用 | clip=5 | 新协议默认0；不缩放梯度，保留有限性检查及总范数 | train.py:160–167、326；不新增任意有限范数阈值 |
| EMA | 每步更新影子，但验证在线模型，swap注释；apply(0)实际仍取默认0.999 | 无 | 不迁入无评价作用的影子状态，不新增EMA评价 | train.py:169–173、202–225；utils.py:139–158 |
| 轮数／早停 | 默认100轮，patience>15即第16轮无改善停止 | 正式50轮、patience10 | 按用户决定保留50和10 | train.py:251、294；不是来源预算完全对齐 |
| 评价／选模 | 每epoch验证并测试，以验证MSLE保存best | 每epoch验证，选best后最终测试 | 保留项目规则 | train.py:202–225；不恢复每轮测试 |
| 恢复 | 保存itr、模型、优化器和EMA影子；resume参数未被加载，未保存完整随机状态 | epoch边界保存模型、优化器、完整RNG | 保留可靠恢复，增补协议及调度状态 | train.py:215–220、331；新v3拒绝混用旧协议 |

eps及AdamW默认值核对：[PyTorch 2.7 AdamW文档](https://docs.pytorch.org/docs/2.7/generated/torch.optim.AdamW.html)。本地没有torch，因此未实例化原VNOIP统计named_parameters；静态0匹配和服务器生产模型的实际覆盖统计分别记录，不混称为已运行原模型。

来源疑点（仅说明，不修改来源工程）：

- EMA的`decay = decay or self.decay`使`apply(decay=0.0)`仍使用0.999；该影子没有用于本地train.py的评价／选模。
- train.py导入`model.spatiotempora_neural`，本地文件为`spatiotemporal_neural.py`，拼写不一致。
- mse_beta声明为int，README传0.5等小数；不能声称所给入口和示例已原样运行通过。

来源文件SHA256：

```text
train.py                 11f095f066c06500ee8bb536c70984da324d8857d7d6c396fe10211d1f5295d4
model/utils/utils.py     0d38f1b3fba42418e1720aae8917a838268724538684d0e46cc573a25636bc4e
README.md                75b160b26a152a49069b0ff3c0b3fd0f91972eafd4f35a3aeba1bd681d3f5516
```

## 3. 接口、步号与检查点

`tools/train_trends.py`新增`--training-protocol legacy_fixed|vnoip_cosine`，默认legacy_fixed。未显式传LR和clip时按协议解析；显式覆盖记录在resolved protocol中，两者eps=1e-8、weight_decay默认1e-6。

| 协议 | 默认LR | betas | 默认clip | 调度 | 新写检查点 |
|---|---:|---|---:|---|---|
| legacy_fixed | 0.001 | (0.9,0.999) | 5 | 固定 | v2 |
| vnoip_cosine | 0.002 | (0.9,0.98) | 0，关闭 | 按更新步cosine | v3 |

warmup_steps固定0，EMA关闭。两个协议均使用单组AdamW；运行配置记录实际组数、参数张量数、元素数、self_attns匹配数量、betas、eps、decay及LR。训练日志记录成功完成的global_step与本次实际LR，每轮history记录首／末／最小／最大LR。

run_config的initial_optimizer_summary、initial_scheduler_state是启动／恢复时快照；最终report另写final_optimizer_summary、final_scheduler_state和实际global_step，检查点中的scheduler_state则为该保存时刻的状态。

设每轮步数B=ceil(17248/64)=270，T=50B=13500。第s次更新（s从0开始）使用`base_lr * 0.5 * (1+cos(pi*s/T))`。第一步使用base；s=T−1仍为正，第T次的零端点不作为额外更新执行。早停不改变T。实现手写公式，不引入PyTorch scheduler初始step偏移。

T=8、base=0.002的独立预期：s=0为0.002，s=1约0.0019238795，s=4为0.001，s=7约0.0000761205，函数在s=8为0但实际更新只有0–7。单测同时提取本地原来源函数对照；服务器没有来源目录时只跳过该项，独立公式检查仍运行。

恢复规则：

- 历史v2缺少training_protocol时，只能按legacy_fixed解释；更新数由history核对恢复，允许原有的固定LR延长轮数行为。
- 新cosine写`trend_popularity_training_v3`，必须含training_protocol、scheduler_state和global_step。旧main的v2 loader将明确拒绝v3；新loader支持两者，旧评价工具使用此公共loader，不改预测逻辑。
- 新旧协议不能互续；LR、裁剪、betas等resolved protocol不同也拒绝恢复。cosine的T冻结，不能将50轮检查点改为100轮继续衰减。batch、数据、模型、损失、设备和原输出目录检查继续保留。
- 保存模型、优化器、所有既有RNG、调度器和已完成步数；恢复后使用下一步的LR，不重复最后一步。范数非有限或optimizer.step失败，不提交调度步数。
- 检查点仍只在epoch边界保存。中途失败从last.pth恢复，会重做该epoch尚未保存的更新；ODE失败快照不是续训检查点。

## 4. 本地检查与服务器最小验证

本地新增15项：12项通过，3项因缺torch／PyG／torchdiffeq跳过。全套121项中85项通过、36项跳过。来源／AST检查通过，模型与损失源码对main无差异；保留既有GraphWave Python2语法例外、invalid escape与pickle读取句柄警告。本地没有可运行Bash，后台脚本需在服务器先做`bash -n`。

覆盖：独立LR预期与来源函数、更新顺序和预算、协议默认／覆盖值、实际训练循环的patience10与严格选best、最终测试顺序、参数覆盖、旧v2恢复、新v3拒绝缺状态和混协议／预算、旧main loader拒绝v3。3项神经测试另检查未裁剪梯度／非有限拒绝、固定噪声前向损失、旧协议更新一致及新协议磁盘恢复（含实际DataLoader顺序）。尚未执行的神经测试不计为通过。

服务器（使用原环境，不重装依赖；按机器实际挂载替换cd路径）：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch feat/vnoip-training-protocol
git pull --ff-only origin feat/vnoip-training-protocol
conda activate xmz_concat
bash -n tools/launch_training_protocol.sh
bash tools/launch_training_protocol.sh check
```

check已后台运行，输出日志／PID。它先运行协议单测，再只加载TRAIN缓存、挑选最短和最长两条，核对生产模型前向／损失一致；新协议执行一次更新后保存临时检查点，比较连续与恢复后的下一次更新（B=2与B=1）。核对模型、优化器、调度和Python／NumPy／Torch／CUDA／DataLoader随机状态，FP32容差atol=rtol=2e-5。只更新独立诊断模型，不读取验证／测试样本、不跑完整epoch，临时权重删除。

成功标记：`PASS: training protocol real-cache preflight`，具体证据在该输出目录的report.json。必须看真实PASS后再启动正式训练；本地跳过不等于服务器验收通过。

## 5. 正式新训练、对照及恢复

两条均使用同一3小时→24小时Twitter A图片缓存、固定划分、完整三路变分模型、seed7、batch64、50轮、patience10、KL0.4、重构0.5、能量正则0.1。旧24小时标签保持；本分支不混入时间设置分支。

新协议：

```bash
bash tools/launch_training_protocol.sh train vnoip_cosine
```

旧协议对照（可保留已有main有图双向seed7历史结果；若重跑，用新目录）：

```bash
bash tools/launch_training_protocol.sh train legacy_fixed
```

每次调用都使用nohup后台运行，打印输出目录／日志、PID、查看和停止命令。两条训练顺序运行，不在同卡同时启动。按同一验证指标选best，选模后只做一次最终测试；比较时报告计划T、实际完成更新数、最佳epoch及耗时，不只比较最后一行训练损失。

查看与停止使用启动时打印的精确命令：`tail -n 50 -f ...log`、`ps -p PID -o pid,etime,args`、`kill -TERM PID`。Ctrl+C退出tail不停止后台任务。

新协议恢复示例（替换真实last.pth，仍保持50轮和原配置）：

```bash
bash tools/launch_training_protocol.sh train vnoip_cosine \
  /完整输出目录/last.pth
```

旧协议恢复相应传legacy_fixed。脚本会在检查点原目录内继续写history和检查点，新生成的日志／PID前缀另行打印。不要跨协议加载best/last，也不要为了续训改动cosine总预算。

## 6. 本轮交付和后续

本轮按已确认计划提交协议实现、测试与命令，推送后停止。第二次提交仅在用户指令及服务器回传后记录真实验收和对照；若遇到问题，先说明证据和修复范围。没有提前声明GPU验收通过、完整训练完成或结果提升。

## 7. 服务器回传：CUDA恢复设备布局修复

2026-11-07用户在`/mnt/share/personal_space/xiemingzhou/projects/three_trend_3`回传：验证运行到优化器状态逐张量比较时报`device cuda:0 != cpu`，原行号135；本轮未得到整体PASS。所附nvidia-smi快照显示GPU0约24GiB、占用1MiB，GPU2另有Python进程。该设备属性断言不是显存不足，不能据此判断需要升级驱动或更换GPU。

原因与处理：

- 原公共loader使用`torch.load(..., map_location=device)`，对CUDA请求会将CPU计数器等所有张量一并重定位到CUDA。
- 普通AdamW（非capturable、非fused）刻意把`step`计数器放CPU，moment张量跟随参数设备；optimizer加载策略对普通step保留输入位置。因此统一CUDA映射会令恢复后的状态布局偏离连续路径。依据：[Adam初始化策略](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/optim/adam.py)、[Optimizer加载策略](https://github.com/pytorch/pytorch/blob/v2.7.1/torch/optim/optimizer.py)。原失败日志未包含字段名，新检查会补充该诊断。
- loader改为统一先在CPU反序列化，再由`model.load_state_dict`复制权重、由`optimizer.load_state_dict`按参数及capturable/fused策略放置状态；保留device调用参数及检查点原训练设备元数据。不是将训练切换到CPU。
- 保留严格设备、dtype和数值比较及原2e-5容差，不增加check_device=False或把两边统一.cpu()后绕过设备检查。验证日志/report增加step、exp_avg、exp_avg_sq等状态的连续／恢复设备摘要，失败时标出参数与字段。
- 本次不改优化协议、调度、裁剪、模型、损失或数据。修复同时用于真实恢复和验收，避免只修改测试掩盖问题。

新增一个无神经依赖的真实loader回归（CPU及cuda:0/cuda:3请求均检查CPU反序列化），以及一个CUDA回归（分别覆盖legacy和cosine，检查CPU step、CUDA moment和恢复后下一次更新）。本地协议测试17项：13通过、4缺运行依赖跳过；全套123项：86通过、37跳过。CUDA回归和完整服务器check尚待执行，未将本地跳过视为已通过。

在用户这次实际服务器目录重跑，自动生成新验证目录，保留失败现场：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/three_trend_3
git switch feat/vnoip-training-protocol
git pull --ff-only origin feat/vnoip-training-protocol
conda activate /mnt/share/personal_space/xiemingzhou/envs/xmz_concat
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 TT_DEVICE=cuda:0 \
  bash tools/launch_training_protocol.sh check
```

上述命令按PCI顺序选择截图中的0号GPU，程序内逻辑设备为cuda:0；没有杀掉2号卡已有进程。日志应显示两条路径的设备布局一致：普通AdamW通常为step=cpu、exp_avg/exp_avg_sq=cuda:0；最终仍必须出现`PASS: training protocol real-cache preflight`后才启动正式训练。无需重新预编码，也无需删除失败验证目录。
