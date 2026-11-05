# 图摘要拼接与main上层直接监督：两组新增消融

两组均从已完成的第三组`ablation/h-obs-integral-follower`（`5c88d9b`）继续。main保持`e7b1985`，不在main上实施修改。原三个分支、缓存、日志与检查点保留。

## 1. 实验定义

| 分支 | 固定读出 | 预测头输入 | 参数量 |
|---|---|---:|---:|
| 原第三组 | h_obs64＋log1p积分1＋FollowerTCN64 | 129 | 235302 |
| `ablation/h-obs-integral-follower-graph` | 原第三组后直接拼接原始图摘要40 | 169 | 240422 |
| `ablation/main-upper-direct` | main的ThreeTrendEncoder产生条件c | 64 | 234409 |

新增两组的代码相同，只用`training/observed_config.py::BRANCH_READOUT`固定当前分支；CLI不提供切换读出的参数。入口仍是`tools/train_observed.py`，服务器脚本仍是`tools/launch_observed.sh`。

### 图摘要拼接

```text
同一套两级SuperGAT → 逐事件表示 → ConCat → h_obs64、积分1
                    └→ 有效事件均值池化 → graph_z40
完整观测粉丝统计6×3 → 原FollowerTCN → z_f64
concat(h_obs, log1p(integral), z_f, graph_z)169 → 128 → 64 → 1 → Softplus
```

在第三组基础上增加图摘要的直达读出通道。使用已有`graph_z`，不重复执行GNN、不增加图投影、不引入门控。输入扩宽只增加第一层5120个权重；预测头隐藏宽度仍为128/64。

### main上层直接监督

```text
原main上层：
graph_z40 → Linear＋GELU → g64
[h_obs64, log1p积分1] → Linear＋GELU → o64
完整观测粉丝统计6×3 → FollowerTCN → f64
concat(g,o,f)192 → Linear(192,3) → Softmax → 三路加权求和c64
c64 → 128 → 64 → 1 → Softplus
```

直接复用未修改的`model/trends.py::build_upper_encoder(include_follower=True)`和`ThreeTrendEncoder/ThreeTrendFusion`，不重写其投影、TCN或门控。main的粉丝分支没有额外独立的线性投影，保持其原始实现。移出并复用骨干原有64维标量头，不在骨干留下未执行的预测头；不构建CurveEncoder、先验/后验、采样或FutureODEFunc，也不执行未来轨迹求解。

## 2. 计算与监督边界

- 两组均执行GNN→ConCat、计算并使用观测积分、执行FollowerTCN，并使用图摘要；不是“从无GNN到有GNN”。
- 拼接组不用main的图/观测投影和门控；门控组全部按main上层执行，Softmax权重和为1，无关闭分支后的固定缩放。
- 显式目标仍只有完整3–24小时新增总量的`log2(1+count)` MSLE；观测ODE隐式能量正则0.1保留，rtol=atol=1e-6。不增加TPP NLL、图attention辅助损失或gate辅助损失，不计算未来重构、KL和终态对齐。
- 保持固定Twitter A、17248/3696/3695精确划分和原缓存指纹；图输入原始位置i<100且在0–3小时内，包含根帖；粉丝统计及标签继续用完整对应事件。粉丝三通道为log1p粉丝和、log1p事件数和属性已知比例，不是作者粉丝历史。
- 正式前向只接受观测输入；未来总量/七箱标签只进入损失或指标，观测累计曲线也不进入本模型。
- seed7、batch64、lr0.001、AdamW betas=(0.9,0.999)、weight_decay1e-6、clip5、50轮上限、patience10、固定学习率及验证选模方式保持前三组配方。

## 3. 能解释什么

第三组对比图拼接组，检验图摘要直达通道是否有额外收益。图拼接组对比main上层组，比较两套观测融合方案；二者同时涉及投影、拼接/加权求和和预测头输入宽度，不能把差异全部归因于门控。

骨干同seed初始权重一致；扩宽预测头和不同的模块构造顺序会改变读出、TCN初始化及后续随机轨迹，不声称跨组逐位相同。当前新两组参数量也不同，均记录在run_config。不要用单seed微小差异证明图信息无效或门控必然有益。

## 4. 必要诊断

每轮仍只记录首batch模块参数梯度和末batch总裁剪前范数。新增`graph_summary_feature`梯度：该池化张量不作为ConCat输入，其梯度单独核对图摘要直达预测路径是否接通。门控组另记录图投影、观测投影、gate与TCN的参数梯度。

门控组在每轮完整验证中汇总`gate_summary`：graph/observed/follower顺序的均值、标准差、最小/最大值和平均熵。逐条预测文件不转储权重，不逐batch写诊断。它们用于观察权重偏置或接近常量的现象，非零梯度/大权重本身不证明预测收益。

run_config记录实际图摘要、投影、门控、积分、TCN及未来模块执行状态。preflight使用最短/最长TRAIN样本完成B=2/B=1前反向、未来标签隔离、缺图mask隔离、图直达梯度及门控归一化检查；失败不进入训练。预检后丢弃模型/优化器、重置seed，再初始化正式模型。

## 5. 服务器手动运行

在已有Three_trend服务器项目中操作，沿用前三组的实际Python环境，不重装依赖。常用项目路径为`/mnt/share/personal_space/xiemingzhou/projects/Three_trend`；158共享挂载通常为`/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend`，按真实路径选择。158若环境未按名称注册，可使用已有共享前缀`conda activate /mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat`。

先运行图拼接组：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch ablation/h-obs-integral-follower-graph
git pull --ff-only origin ablation/h-obs-integral-follower-graph
# 此处先激活前三组实际使用的环境，再执行检查
bash tools/launch_observed.sh check
```

检查任务由nohup后台启动，脚本打印输出目录、日志、PID、查看/停止命令。等待日志`CHECK_PASSED_NOT_TRAINED`，并检查`preflight.json`图摘要已使用、门控未执行、各必要组梯度非零后，单独启动：

```bash
bash tools/launch_observed.sh train
```

完成后切换第二分支，以相同环境、GPU和训练参数运行：

```bash
git switch ablation/main-upper-direct
git pull --ff-only origin ablation/main-upper-direct
bash tools/launch_observed.sh check
```

确认检查通过，图摘要、TCN和门控均执行，再单独启动：

```bash
  bash tools/launch_observed.sh train
```

不要在check未结束时直接启动train；建议两组串行，避免资源争用。脚本自动按读出/check或train/seed/时间建立新目录，不复用旧三组输出；统一传`--skip-test`，测试集留待固定方案后统一报告，不根据测试结果改配方。

查看与停止请替换为脚本打印的真实路径和PID：

```bash
tail -n 60 -f outputs/实际运行目录.log
ps -p 实际PID -o pid,etime,args
```

Ctrl+C只退出tail。确认任务身份后按需停止：

```bash
kill -TERM 实际PID
```

恢复需回到原分支、原提交，使用本次自己的last.pth，不跨模式或跨提交续训。恢复参数与原任务完全一致：

```bash
TT_RESUME='outputs/实际运行目录'
nohup python -B -u tools/train_observed.py \
  --resume "$TT_RESUME/last.pth" --epochs 50 --skip-test \
  > "${TT_RESUME}.resume.log" 2>&1 < /dev/null &
echo $! > "${TT_RESUME}.resume.pid"
tail -n 60 -f "${TT_RESUME}.resume.log"
```

如原任务设置不同seed/device或其他参数，逐项原样传回。回传run_config、preflight、history、report、valid_predictions及完整日志即可，权重可保留服务器。

## 6. 本地验证边界

合成CPU测试覆盖五种读出的真实GNN/ConCat前反向、缺图与未来隔离、图特征准确拼接、图直达梯度、main上层参数和前向逐项等价、门控权重汇总、原三组冻结源码对照、同seed骨干初始化及检查点恢复。原有main训练入口和核心模块未改动。执行版本、结果与源码摘要见`observed_graph_validation_20261105.json`。

本地检查不代表服务器真实A检查或完整训练通过。没有在服务器启动任务，也没有重新下载/预编码/预处理数据。

## 7. 2026-11-06：门控组check的浮点容差修正

门控组服务器截图在未来标签隔离断言处失败：2条预测中1条相差`5.960464477539063e-08`，原断言`atol=rtol=0`要求逐位相等。该差值处于FP32舍入量级；截图本身不能确定具体哪个CUDA算子产生差异，也不能据此认定发生标签泄漏。

本次仅在`ablation/main-upper-direct`修正预检的重复预测比较：未来标签隔离及未执行粉丝分支的隔离使用`atol=rtol=1e-6`，不舍入、不改写预测；实际最大绝对差与容差存入`preflight.json::isolation_checks`。未来标签输入禁令、缺图检查、有效梯度检查仍保留。模型结构、损失、训练更新、评估与选模计算未修改；图拼接分支及main未更新。

本地回归增加FP32单ULP差异、门控真实模型重复预测扰动，以及故意注入未来标签依赖的负向检查：舍入差可通过，明显预测依赖仍应失败。检查证据另存`observed_preflight_validation_20261106.json`；旧118项记录保留。本机没有重现158真实GPU执行，服务器仍需重新check。

更新门控分支后重新运行check，脚本自动创建新目录，保留失败日志，不对失败的check目录执行resume：

```bash
git switch ablation/main-upper-direct
git pull --ff-only origin ablation/main-upper-direct
bash tools/launch_observed.sh check
```

确认日志`CHECK_PASSED_NOT_TRAINED`、`preflight.json`隔离差值和梯度检查正常后，再单独启动原训练命令：

```bash
bash tools/launch_observed.sh train
```
