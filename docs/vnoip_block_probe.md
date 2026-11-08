# 冻结 VNOIP 表示块诊断

`tools/diagnose_vnoip_blocks.py` 只解释冻结 checkpoint 已缓存表示的可读性、条件增量与噪声稳定性。它不训练主模型，不读 test，不重新跑 encoder，不创建优化器。`q` 使用未来标签构成 posterior，属于 oracle 分析，不能部署。所有报告的机制解释保持“待审读”，单个 checkpoint/seed 的线性探针不能证明 ODE 或 CurveEncoder 是根因。

## 三阶段输入与输出

每阶段都要求一个全新输出目录，报告和失败报告保存在 `diagnostic_report.json`，另有 `diagnostic_summary.md`。输出不得放入任何输入 run 目录。

使用带诊断工具的新独立代码副本；不要切换或修改原训练 checkout。特征和源 checkpoint 保持在之前回传位置：

```bash
PROJECT=/mnt/share/personal_space/xiemingzhou/projects/three_trend_block_probe
FEATURE_ROOT=/mnt/share/personal_space/xiemingzhou/projects/three_trend_probe
FEATURES="$FEATURE_ROOT/outputs/vnoip_feature_probe_20261108_171509_3525164/features"
SOURCE=/mnt/share/personal_space/xiemingzhou/projects/three_trend_3/outputs/twitter_A_protocol_train_vnoip_cosine_seed7_20261107_170000_3339079
git clone --branch diag/vnoip-block-ridge --single-branch https://github.com/xiemingzhou/Three_trend.git "$PROJECT"
cd "$PROJECT"
conda activate xmz_concat
python -B -m unittest discover -s tests -p test_vnoip_block_probe.py -v
```

运行前确认已有回传和源 checkpoint：

```bash
test -f "$FEATURES/feature_manifest.json"
test -f "$FEATURES/folds.json"
test -f "$FEATURES/train_features.npz"
test -f "$FEATURES/valid_features.npz"
test -f "$SOURCE/best.pth"
```

### 1. Block Ridge

```bash
cd "$PROJECT"
OUT="$PROJECT/outputs/vnoip_block_probe_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$OUT"
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
nohup python -B -u tools/diagnose_vnoip_blocks.py --phase blocks \
  --features "$FEATURES" --output "$OUT/blocks" >"$OUT/blocks.log" 2>&1 </dev/null &
echo $! > "$OUT/blocks.pid"
```

检查 `diagnostic_report.json` 中 `status=COMPLETE`，并保留其 `cv_selection.json`、train OOF 与 valid ID 对齐预测文件。block 集合包括 p/q 的 mu、scale、distribution、h_all、h_summary、八个单时点、distribution+h_all、distribution+h_summary；每组有 block-only 和 c+block，再加 c-only，共61组。raw 是主要口径，log1p 是辅助口径。每个fold只用该fold的训练样本拟合标准化器；SVD 在该特征/fold复用于两种目标及全部 alpha。验证特征只在全部选择和模型hash锁定后读取。

### 2. 冻结状态轨迹

```bash
nvidia-smi
CUDA_VISIBLE_DEVICES=0 nohup python -B -u tools/diagnose_vnoip_blocks.py --phase states \
  --features "$FEATURES" --run-dir "$SOURCE" --blocks-dir "$OUT/blocks" \
  --device cuda:0 --output "$OUT/states" >"$OUT/states.log" 2>&1 </dev/null &
echo $! > "$OUT/states.pid"
```

完整加载并严格校验 checkpoint 的模型权重，随后冻结所有参数，只用缓存 p/q 的 mu、scale、c 调用 head 的 `_solve` 和 `readout`。按缓存ID和原batch64顺序生成 epsilon0..4；`z=mu+scale*epsilon`，det 使用 `z=mu` 且不生成 epsilon。epsilon0 必须与缓存的 h、log、readout 逐项匹配（atol=1e-6、rtol=1e-5），原 valid readout MSLE 必须匹配既有基线（1e-6）。失败报告保留 split/path/draw/ID 的问题信息；依赖缺失时不安装依赖。

只有 `blocks` 阶段的 train OOF 触发规则满足时才运行此阶段；未触发时保留 blocks 输出并停止，不为 valid 结果启动 states 分支。

### 3. 状态稳定性

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
nohup python -B -u tools/diagnose_vnoip_blocks.py --phase stability \
  --features "$FEATURES" --blocks-dir "$OUT/blocks" --states-dir "$OUT/states" \
  --output "$OUT/stability" >"$OUT/stability.log" 2>&1 </dev/null &
echo $! > "$OUT/stability.pid"
```

对 p/q 的 h_all、h_summary，各评估 block-only、c+block、c+distribution+block。epsilon0复用 blocks 阶段的 Ridge/scaler，并核验模型、选择锁、fold和特征manifest哈希；det及epsilon1..4各自使用相同 alpha 网格和五折重新选参。每个状态口径在选择记录锁定后才读取 valid。冻结 epsilon0 模型/scaler 另应用于 det/epsilon1..4，以观察跨噪声泛化。报告不挑最佳draw，保留每draw指标、OOF/valid预测、相对条件基线的配对delta与CI，以及epsilon间 mean/std/min/max 和 h/readout变化。

## 记录与停止

查看进度和错误：

```bash
tail -f "$OUT/blocks.log"
cat "$OUT/blocks.pid"
```

先核实PID仍属于该阶段，再请求停止：

```bash
ps -fp "$(cat "$OUT/blocks.pid")"
kill -TERM "$(cat "$OUT/blocks.pid")"
```

将 `blocks` 替换为 `states` 或 `stability`。SIGTERM不保证Python执行清理逻辑；若状态仍为 `RUNNING` 或报告缺失，视作未完成并保留目录。重跑需使用新的输出目录。

## 本地测试

```powershell
& 'C:\Users\XMZ\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' -X utf8 -B -m unittest discover -s tests -p test_vnoip_block_probe.py -v
```

合成数据测试覆盖 block 列顺序/shape、fold scaler/SVD隔离、paired delta方向、valid锁前不读取及模型hash篡改拒绝。Torch/source neural runtime未安装时，head/epsilon单元测试会明确 skip；这些单元测试使用轻量测试head，不代表真实checkpoint已验收。服务器须确认新增测试无失败且神经运行库测试实际执行；真实checkpoint和ODE复现由states阶段验证。本机不运行完整数据probe。

本次本地全套回归共152项：110项通过、42项因依赖缺失跳过，无失败。服务器完整数据诊断尚未执行。

## 计算与限制

- Block 阶段为61组×2目标×7 alpha×5 folds，即4,270个 Ridge fold fits；每组/fold只分解一次SVD（305次），另有122个最终refit。模型只在完成训练五折选择后落盘，valid不会参与选参。
- Stability 阶段为12组×5个新状态（det及epsilon1..4）×2目标×7 alpha×5 folds，即4,200个fold fits，并有120个新refit；epsilon0直接复用blocks阶段的24个口径模型（12组×2目标）。
- Block/stability为CPU工作，要求 `threadpoolctl` 限制四线程。高维 SVD（h_all 512维、distribution+h_all 640维）是主要资源消耗；先确保磁盘有足够空间存储输入解压、输出模型和逐ID预测。
- bootstrap只描述本valid样本的配对不确定性，不涵盖重新训练/换seed不确定性，没有多重比较校正。states触发阈值是选择后续分析的资源规则，不是显著性结论。
- 不重新读取图缓存或原始数据集；states仅从源run读取config与checkpoint，并核对缓存manifest中记录的源身份/缓存指纹。test不读取。
