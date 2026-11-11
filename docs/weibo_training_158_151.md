# main统一数据入口：Weibo在158和151的准备、训练与回传

更新于2026-11-11。两组Weibo任务共用一次审计产出的去重文件。下述服务器命令由用户分阶段启动。

## 1. 实验定义与已完成检查

| 项目 | 固定设置 |
|---|---|
| 原始数据 | 当前Three_trend中的Weibo，5603条级联，398496883字节 |
| SHA256 | `40b583fb1caed2ff0861f45208f25622bcaaf127cd9f49c2c5817b81e2832bbf` |
| 158任务 | 观测0—1800秒，预测(1800,86400]新增转发 |
| 151任务 | 观测0—3600秒，预测(3600,86400]新增转发 |
| 标签 | 用去重后的完整事件列表计数，根帖不计标签，零标签保留，未来7个等宽箱 |
| 粉丝 | 6个观测箱，根帖及重复用户按原事件规则计入；缺失值使用原规则 |
| 模态 | 用户、文本、结构；图片disabled，保留槽位和缺图mask |
| 划分 | 原预处理seed=0；两个窗口冻结相同ID；预计train/valid/test=3923/840/840 |
| 模型 | 完整GNN、ConCat、粉丝TCN、三路融合和变分未来ODE，属性图双向 |
| 训练 | batch64、max_seq100、seed7、最多50轮、patience10 |
| 优化器 | 原AdamW，betas=(0.9,0.999)、eps=1e-8、固定LR=0.001、weight_decay=1e-6、clip=5 |
| 损失与精度 | KL=0.4、重构=0.5、观测正则0.1、未来ODE rtol=1e-5/atol=1e-7 |
| 评价 | 验证集选best；训练结束加载best，单次固定ID噪声先验完成一次最终测试 |

两组窗口长度参照Jing等《Modeling Multimodal Information Cascade on Social Media with Interpretable Mixture of Experts》第5.2.1节，PDF第6页、印刷页9762。学生上手指南没有给出Weibo专用时间配置。实验沿用pickle保存的相对秒数及时间零点。已查阅的生成脚本以第一条有效转发或替代根节点的转发为零点，实验结果按当前文件的时间起点报告。

训练配方参照Twitter 1h→72h的`adebb93`。本次没有修改`model/`、`training/`或`tools/train_trends.py`；变化在数据读取、准备工具、测试和本页。现有Twitter命令继续有效，原模型权重文件仍按原提交和配置解释。

本地运行142项测试，109项通过，33项因缺少神经运行依赖跳过。测试核对了重复ID按原位置保留最后一条、根帖ID冲突、两个窗口共用去重文件、观测与未来计数、来源指纹校验和Twitter审计行为。真实全量审计、缓存准备及CUDA前向由服务器分阶段验证。

服务器单元测试回传后修正：图片测试的Twitter假数据现在显式选择Twitter格式，避免父目录`Three_trend_weibo`触发历史路径推断；真实写出函数读取原始pickle后立即关闭文件句柄，避免异常清理期间仍持有源文件。新增含weibo父目录的两种图片模式测试及编码器异常后的句柄释放测试。该修复不改变模型、损失、标签或预编码结果；真实服务器复测待用户执行。

Weibo用用户主页链接查找用户属性和粉丝数，例如`https://weibo.com/u/3081653031`。全局图用链接识别用户，再映射为连续整数行号交给结构编码器。事件去重按同一级联内的转发事件ID处理，用户链接和级联ID原样保留。

## 2. 两台服务器的公共准备

从本机分别登录，所有SSH使用BatchMode：

```bash
ssh -o BatchMode=yes gpu-158
# 需要在151执行时，另开终端使用：
# ssh -o BatchMode=yes gpu-151
```

仅在158设置以下前缀：

```bash
export TT_PERSONAL=/mnt/network_data/personal_space/xiemingzhou
```

仅在151设置以下前缀：

```bash
export TT_PERSONAL=/mnt/share/personal_space/xiemingzhou
```

然后两台都使用下面的公共变量。两种前缀指向共享项目，不是两个独立副本：

```bash
export TT_PROJECTS="$TT_PERSONAL/projects"
export TT_CODE="$TT_PROJECTS/Three_trend_weibo"
export TT_RAW="$TT_PROJECTS/Three_trend/data/weibo/datasets.pkl"
export TT_PREDICTION=86400
export TT_DEVICE=cuda:0
```

### 2.1 只在158首次建立独立服务器代码目录

原`Three_trend`保留原训练目录。本次只克隆main一次；151复用这个共享目录，不再次克隆。

```bash
export CLONE_LOG="$TT_PROJECTS/Three_trend_weibo_clone_$(date +%Y%m%d_%H%M%S).log"
if [ ! -e "$TT_CODE" ]; then
  git clone --branch main --single-branch \
    https://github.com/xiemingzhou/Three_trend.git "$TT_CODE" > "$CLONE_LOG" 2>&1
  CLONE_EXIT=$?
  cat "$CLONE_LOG"
  printf 'clone exit=%s\n' "$CLONE_EXIT"
else
  echo "复用已存在目录：$TT_CODE；不自动pull或切分支"
fi
```

日志是`$CLONE_LOG`。clone失败时先处理错误；若目录已存在，先核对HEAD确为本次交付提交。两台准备和训练期间均不更新或切换这个共享目录。

### 2.2 激活共享Three_trend环境并记录检查日志

```bash
cd "$TT_CODE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$TT_PERSONAL/envs/xmz_concat"
export PYTHON_BIN="$TT_PERSONAL/envs/xmz_concat/bin/python"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TT_CODE/outputs"
export SETUP_LOG="$TT_CODE/outputs/setup_$(date +%Y%m%d_%H%M%S)_$$.log"

{
  git status --short --branch
  git rev-parse HEAD
  "$PYTHON_BIN" -B -c 'import sys,torch,importlib.metadata as m; print(sys.executable); print(sys.version); print({k:m.version(k) for k in ("torch","torch-geometric","torchdiffeq","numpy")}); print("CUDA available:",torch.cuda.is_available())'
  nvidia-smi
} > "$SETUP_LOG" 2>&1
cat "$SETUP_LOG"
```

日志是`$SETUP_LOG`。确认main、干净工作区和同一个交付提交。prepare/validate/train会检查Torch=2.7.1+cu128、PyG=2.7.0、torchdiffeq=0.2.3、NumPy=1.26.4及原AdamW默认betas/eps。版本不同会报错，不自动安装或升级；本轮使用Three_trend共享环境，不使用PyG 2.3.1的新版MMCas专用环境。

GPU每次启动前重新查看。158选择空闲4090；151优先选择空闲24GB 3090。以下卡号仅为示例，物理卡映射后程序内保持`cuda:0`：

```bash
# 158示例：确认物理3号卡可用后执行
export CUDA_VISIBLE_DEVICES=3
# 151示例：确认物理5号3090可用后执行
# export CUDA_VISIBLE_DEVICES=5
```

### 2.3 服务器单元测试，后台执行

```bash
export TEST_LOG="$TT_CODE/outputs/unit_tests_$(date +%Y%m%d_%H%M%S)_$$.log"
setsid nohup "$PYTHON_BIN" -B -m unittest discover -s tests -v \
  > "$TEST_LOG" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$TEST_LOG.pid"
echo "TEST_LOG=$TEST_LOG"
tail -n 60 -f "$TEST_LOG"
```

日志是`$TEST_LOG`，PID为`$TEST_LOG.pid`。查看末尾的Ran/OK及跳过原因；出现ERROR或FAIL时先保留日志处理，不启动正式训练。`tail -f`中Ctrl+C只退出查看。

## 3. 在158审计并生成一份去重文件，再分别准备两个窗口

以下inspect和prepare都在158执行。长任务均后台运行；每次只启动一个阶段，完成后再执行下一段。

### 3.1 审计原始文件并保存去重副本

```bash
bash tools/launch_dataset.sh inspect weibo
```

启动器打印本次`OUTPUT`、`LOG`和`PID`。日志为：

```text
$TT_CODE/outputs/weibo_oall_p86400_inspect_seed7_时间戳_PID.log
```

按打印的实际路径查看：

```bash
tail -n 60 -f /粘贴本次LOG完整路径
```

出现`INSPECT_COMPLETE`后设置实际报告路径：

```bash
export TT_AUDIT_REPORT="/粘贴本次OUTPUT完整路径/report.json"
cat "$TT_AUDIT_REPORT"
```

报告需为PASS且级联数为5603。审计按同一级联内的转发事件ID去重，保留原列表中最后出现的记录。例如下标49、50、51重复时保留51，保留记录仍按原顺序排列。根帖保留。转发ID与根帖ID冲突、无效时间、保留图的父节点缺失或不兼容字段会中止审计。

`report.json`记录原始指纹`original_source`和去重文件指纹`source`。`deduplication`列出受影响级联数、重复ID组数、删除记录数和两个窗口各自减少的观测转发数及未来转发数。同目录的`weibo_deduplicated.pkl`供两次prepare使用。保留报告和去重文件，两个窗口都指向同一个`TT_AUDIT_REPORT`。报告中的计数覆盖文件提供的记录。

### 3.2 准备半小时缓存

```bash
export TT_CACHE="$TT_CODE/data/weibo_o1800_p86400"
bash tools/launch_dataset.sh prepare weibo 1800
```

日志是启动时打印的`weibo_o1800_p86400_prepare_…log`。出现`PREPARE_COMPLETE`后：

```bash
cat "$TT_CACHE/dataset_preparation.json"
```

缓存内包含图/global、粉丝、完整未来标签、图片模式记录和`frozen_split_ids.json`。两组缓存的`datasets.pkl`均以相对符号链接指向同一个审计产出的`weibo_deduplicated.pkl`，两台服务器可通过各自的挂载前缀读取。准备、验证和训练记录同时保留原始及去重后的来源指纹。图片模式为disabled，BERT使用本机缓存，缺权重时停止。

### 3.3 半小时准备完成后，再准备一小时缓存

```bash
export TT_CACHE="$TT_CODE/data/weibo_o3600_p86400"
bash tools/launch_dataset.sh prepare weibo 3600
```

日志是启动时打印的`weibo_o3600_p86400_prepare_…log`。完成后检查：

```bash
cat "$TT_CACHE/dataset_preparation.json"
```

每个缓存目录必须全新。失败留下部分文件时保留目录和日志，先判断原因，不通过删除现场或覆盖缓存绕过检查。

## 4. 两台分别验证，再分别正式训练

### 4.1 158：半小时窗口

保留第2节环境变量，恢复半小时缓存变量：

```bash
export TT_CACHE="$TT_CODE/data/weibo_o1800_p86400"
bash tools/launch_dataset.sh validate weibo 1800
```

验证日志为打印的`weibo_o1800_p86400_validate_…log`。验证会重新核对指纹、全部ID/标签/时间前缀/无图mask，使用原数据加载器检查三个split；只在训练数据初始化ActNorm，再对两个验证batch做原模型先验前向，无优化器更新。

出现`VALIDATE_COMPLETE`后：

```bash
export TT_VALIDATION_REPORT="/粘贴本次validate的OUTPUT完整路径/report.json"
cat "$TT_VALIDATION_REPORT"
bash tools/launch_dataset.sh train weibo 1800
```

正式日志是启动器打印的`weibo_o1800_p86400_train_…log`。正式训练目录是打印的OUTPUT；环境记录在旁边的`OUTPUT.environment.json`，包含物理GPU清单、CUDA_VISIBLE_DEVICES、软件版本、提交及完整训练命令。

### 4.2 151：一小时窗口

在151重新执行第2节的公共变量、环境激活和GPU选择。复用158准备好的共享代码、缓存；不要重新克隆、预编码或改划分。

```bash
cd "$TT_CODE"
export TT_CACHE="$TT_CODE/data/weibo_o3600_p86400"
bash tools/launch_dataset.sh validate weibo 3600
```

验证日志是打印的`weibo_o3600_p86400_validate_…log`。出现`VALIDATE_COMPLETE`后：

```bash
export TT_VALIDATION_REPORT="/粘贴151本次validate的OUTPUT完整路径/report.json"
cat "$TT_VALIDATION_REPORT"
bash tools/launch_dataset.sh train weibo 3600
```

正式日志是打印的`weibo_o3600_p86400_train_…log`。验证PASS必须对应同一代码、缓存、数据集和时间窗口；不通过跨任务报告或修改超参绕过。

两组均自动沿用原训练器的验证选模和训练结束最终测试流程，不传`--skip-test`。预期每轮62次训练更新；测试集预计840条，不是Twitter的3695条。模型不重新设计，也不改为cosine协议。

## 5. 查看日志、停止及最终指标回传

任何阶段均按启动器打印的完整前缀恢复变量：

```bash
export JOB_PREFIX="/粘贴该阶段OUTPUT完整路径"
tail -n 60 -f "$JOB_PREFIX.log"
ps -p "$(cat "$JOB_PREFIX.pid")" -o pid,pgid,etime,args
```

需要停止时先确认PID、命令及PGID属于该任务，且PGID等于保存的PID，再终止整个进程组，避免留下预处理子进程：

```bash
JOB_PID=$(cat "$JOB_PREFIX.pid")
kill -TERM -- "-$JOB_PID"
```

训练完成标记是`TRAIN_AND_TEST_COMPLETE`。保留原训练目录，再单独汇总结果，不重新评价或挑选best：

```bash
export TT_RUN_DIR="/粘贴本组train的OUTPUT完整路径"
# 158半小时组，确保TT_CACHE仍对应1800秒：
bash tools/launch_dataset.sh summarize weibo 1800
# 151一小时组，确保TT_CACHE对应3600秒时使用：
# bash tools/launch_dataset.sh summarize weibo 3600
```

汇总日志是打印的`weibo_o…_summarize_…log`。出现`SUMMARY_COMPLETE`后，在本次汇总OUTPUT目录查看`comparison_metrics.json`和`comparison_metrics.md`。汇总重新核对测试ID、标签和原配方，按逐样本float64计算六列指标，原训练文件不覆盖。

每组回传：

- 共同的inspect报告，以及对应缓存的dataset_preparation、frozen_split_ids、图片模式记录和validate报告。去重pickle保留在服务器供两个缓存读取。
- 原训练目录的run_config、report、history.jsonl、test_predictions；best/last权重可以留服务器。
- 训练目录旁的environment.json、各阶段完整log和PID文件。
- 汇总目录的comparison_metrics.json及Markdown表。

结果表包含valid/test MSLE、test log MAPE、原始MAE/RMSE/R²、best epoch、实际轮数和更新数。MSLE使用log2(1+数量)，log MAPE使用log2(数量+2)，R²在原始数量尺度；未定义R²保存null。

两组分别由158、151运行，记录硬件差异，不把不同时间任务的分数差异解释为服务器效应。回传后再更新完整实验汇总与服务器差异记录。

## 6. main中的Twitter兼容入口

旧的`tools/launch_time_settings.sh`继续可用，原命令不变。新入口使用`--dataset twitter`和独立配置，对应原Twitter A身份；prepare需要原`--reference-data`、原始文件和成功的inspect报告。

- 原3h→24h：在新缓存目录通过相对链接引用原图/global特征，生成同口径标签/粉丝缓存，不重新编码或更改原文件。
- 1h→72h、3h→72h：调用已合入main的原时间准备工具，保留原冻结ID和特征复用规则。
- 直接使用`tools/train_trends.py`及原缓存训练、恢复的行为保持不变。新入口为新增能力，不要求旧实验迁移或重新运行。

原`gen_emb.py`新增可选`--dataset=twitter|weibo`；不指定时仍按原路径逻辑判断数据格式。新入口显式指定Weibo格式，使缓存路径命名不再决定Weibo用户属性读取方式。
