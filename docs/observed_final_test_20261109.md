# 六组已完成消融的测试集补测

本分支 `eval/observed-ablations-test` 从 main 的 `e7b1985f9e08d128adab7aaf2003917f4f11d42f` 建立，只增加评估工具、测试和本指南。模型、损失、训练器、缓存与已有实验文件均沿用原版本。

## 评估对象

六组都使用 Twitter A 固定划分，观测 0–3 小时、预测 3–24 小时新增转发。训练时已经用验证集选定 best，补测固定使用原 `best.pth`。

| 编号 | 读出 | 原训练提交 | best epoch，从0编号 | 原选模验证 MSLE |
|---|---|---|---:|---:|
| A1 | h_obs | 8048c956d33582f4722888aa2becd03eb4ab329c | 7 | 0.860112139 |
| A2 | h_obs_integral | f66a3a4c8d36703f29129d84b3030067c7cff553 | 5 | 0.869748535 |
| A3 | h_obs_integral_follower | 5c88d9ba79f7744d38572d8106142ef306390712 | 8 | 0.865376643 |
| A4 | h_obs_integral_follower_graph | fa5065de4059bc7d133ffde4910c24c347052bd8 | 5 | 0.874690204 |
| A5 | main_upper | e7f426738330c70abee005b91f7056ff06a60be1 | 21 | 0.845378547 |
| A6 | main_upper_no_graph_gate | 3241eb1799406e0e55068787ab42fca912ead73e | 11 | 0.862193209 |

运行目录全名固定在 `tools/evaluate_observed_ablations.py` 的 `RUNS` 中。A1–A5 在158服务器的 `Three_trend/outputs/`，A6 在 `Three_trend_2/outputs/`；已通过只读检查定位。目录如有迁移，可重复传入 `--run-root` 指定各个 outputs，或用 `--run-dir A6=/完整实验目录` 指定单组。多个同名副本会报错，需明确选择来源。

## 为什么不用反复切分支

当前分支提供评估调度器。每组使用 `git archive 原训练提交` 导出独立源码快照，在单独的 Python 子进程中导入原模型、数据加载器和评估器，再严格加载原 best。六组不共用 Python 模块缓存，也不切换已有训练目录的分支。

模型输入、掩码、ConCat 容差、batch64、FP32和指标计算都采用各自原代码。没有优化器或反向传播；加载后的所有参数及缓冲区在评估前后必须逐值相同，包括 ActNorm。未来标签由原评估器在预测完成后读取，不进入正式预测输入。

第一阶段逐样本复现3696条验证预测，核对级联ID顺序和标签。允许的数值误差为 `abs(new-old) <= 1e-6 + 1e-6*abs(old)`，验证 MSLE 与原 report 中 best 重载结果的绝对差不超过 `1e-6`。六组全部通过后，第二阶段才运行3695条测试预测。验证阶段会对测试缓存做文件指纹核对，但不加载测试图或进行测试预测。

每阶段核对七份缓存的 SHA256 和字节数，并在全部评估后复核；核对六组训练记录、原选模最小值、检查点元数据、原始数据指纹及输入文件指纹。PyTorch必须与原训练报告的 `2.7.1+cu128` 一致；其他依赖版本记录到报告，数值兼容性由验证集逐样本复现确认。两阶段必须使用同一评估提交、同一数据根目录、同一GPU和完整运行环境。

## 158：准备独立评估目录

下面操作在158服务器执行。已有 `Three_trend` 和 `Three_trend_2` 只提供只读输入。新 clone 在允许的个人工作区内，无需创建 worktree，也无需切换已有训练目录的分支。

```bash
cd /mnt/network_data/personal_space/xiemingzhou/projects
git clone --branch eval/observed-ablations-test \
  https://github.com/xiemingzhou/Three_trend.git Three_trend_ablation_eval
cd Three_trend_ablation_eval
git fetch origin
git status --short --branch

export TT_EVAL_ROOT=/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_ablation_eval
export TT_DATA_ROOT=/mnt/network_data/personal_space/xiemingzhou/projects/Three_trend
export TT_PYTHON=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
export CUDA_VISIBLE_DEVICES=0

"$TT_PYTHON" -c 'import torch, torch_geometric, torchdiffeq; print(torch.__version__); print(torch_geometric.__version__); print(torchdiffeq.__version__); print(torch.cuda.is_available())'
nvidia-smi
```

选择空闲GPU，并在两个阶段保持 `CUDA_VISIBLE_DEVICES` 一致；脚本内始终使用逻辑 `cuda:0`。使用现有环境，不重新预处理或安装依赖。新 clone 若已存在，先查看它的分支、提交、Git状态和已有评估结果，再决定使用哪个目录；不覆盖现有目录。

## 第一阶段：后台复现六组验证集

```bash
cd "$TT_EVAL_ROOT"
mkdir -p outputs
TT_STAMP=$(date +%Y%m%d_%H%M%S)
TT_VALIDATION="$TT_EVAL_ROOT/outputs/observed_replay_$TT_STAMP"
printf '%s\n' "$TT_VALIDATION" > outputs/observed_validation_path.txt

setsid nohup env PYTHONDONTWRITEBYTECODE=1 "$TT_PYTHON" -B -u \
  tools/evaluate_observed_ablations.py \
  --phase validate \
  --run-root "$TT_DATA_ROOT/outputs" \
  --run-root /mnt/network_data/personal_space/xiemingzhou/projects/Three_trend_2/outputs \
  --data-root "$TT_DATA_ROOT" --device cuda:0 \
  --output "$TT_VALIDATION" \
  > "$TT_VALIDATION.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "$TT_VALIDATION.pid"
echo "PID=$TT_PID"
echo "OUTPUT=$TT_VALIDATION"
echo "LOG=$TT_VALIDATION.log"
```

查看进度、每组日志和最终状态：

```bash
TT_VALIDATION=$(cat "$TT_EVAL_ROOT/outputs/observed_validation_path.txt")
tail -n 60 "$TT_VALIDATION.log"
tail -n 40 "$TT_VALIDATION/A1/worker.log"
test ! -f "$TT_VALIDATION/report.json" || "$TT_PYTHON" -c \
  'import json,sys; r=json.load(open(sys.argv[1])); print(r["status"]); print(list(r["results"]))' \
  "$TT_VALIDATION/report.json"
```

子进程依次运行 A1–A6，可将 worker.log 路径中的 A1 换成当前组。父日志在一组完成后进入下一组；缓存指纹核对会读取约GB级文件。成功状态必须为 `ALL_VALIDATION_MATCHED_NOT_TESTED`，并有六组结果。

## 第二阶段：后台补齐六组测试集

只使用第一阶段成功的目录。不要在两阶段之间更新评估分支、环境或GPU；不要用测试结果更换 best 或调参。

```bash
cd "$TT_EVAL_ROOT"
TT_VALIDATION=$(cat outputs/observed_validation_path.txt)
"$TT_PYTHON" -c \
  'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"]=="ALL_VALIDATION_MATCHED_NOT_TESTED"; print(r["status"])' \
  "$TT_VALIDATION/report.json"
```

确认上述命令成功后启动：

```bash
TT_STAMP=$(date +%Y%m%d_%H%M%S)
TT_TEST="$TT_EVAL_ROOT/outputs/observed_final_test_$TT_STAMP"
printf '%s\n' "$TT_TEST" > outputs/observed_test_path.txt

setsid nohup env PYTHONDONTWRITEBYTECODE=1 "$TT_PYTHON" -B -u \
  tools/evaluate_observed_ablations.py \
  --phase test --validation-dir "$TT_VALIDATION" \
  --data-root "$TT_DATA_ROOT" --device cuda:0 \
  --output "$TT_TEST" \
  > "$TT_TEST.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "$TT_TEST.pid"
echo "PID=$TT_PID"
echo "OUTPUT=$TT_TEST"
echo "LOG=$TT_TEST.log"
```

测试阶段从验证报告读取六个原目录，不重新发现其他检查点。全部成功的状态是 `ALL_TESTS_COMPLETE`。产物：

- `summary.md`：六组测试MSLE、log MAPE、raw MAE、raw RMSE、raw R²和best epoch。
- `report.json`：完整精度指标、数据与检查点指纹、原训练提交、环境、验证复现结果、零训练更新记录。
- `A1/` 至 `A6/`：各自的 `test_predictions.json`、`result.json`、`runtime.json`、`worker.log` 和 `original_source/`。

MSLE是 `log2(1+数量)` 的误差；汇总表采用全测试集float64重算值，原float32按batch累计值保留在 `metrics.pop`。log MAPE沿用 `log2(数量+2)` 口径并额外保存未四舍五入值；raw R²与log尺度R²分别记录。

原训练文件夹及其中report、best和last均不写入。补测结果集中放在新clone的outputs下，之后据此补充实验文档。

## 查看和停止后台任务

```bash
TT_TEST=$(cat "$TT_EVAL_ROOT/outputs/observed_test_path.txt")
tail -n 60 "$TT_TEST.log"
TT_PID=$(cat "$TT_TEST.pid")
ps -o pid,pgid,args -p "$TT_PID"
```

需要停止时，确认上面显示的PGID等于所保存的PID，再停止该评估进程组，包括正在运行的worker：

```bash
kill -TERM -- "-$TT_PID"
```

验证阶段将 `TT_TEST` 和对应的路径文件替换为 `TT_VALIDATION`。`setsid`创建独立进程组，停止操作只针对本次评估。终止后保留已有文件用于核查。

脚本为六个best建立一次性测试登记，位于新clone的 `outputs/observed_final_test_registry/`。同一clone重复测试会停止。中断或报错时，先查看总report和失败组worker.log，判断哪些组已完成、哪些尚未预测，再安排恢复；本版没有自动恢复功能，不应直接删登记重跑六组。登记作用域是本评估clone，不是跨所有clone的全局锁。

## 本地已完成的验证

2026-11-09：用现有 `xmz_concat_local` CPU环境运行116项测试，全部通过，包括10项新增的路径、best身份、验证复现门槛和源码快照检查。

另外逐组导出上述六个原提交，严格加载本地真实best；参数量分别为189222、189350、235302、240422、234409、231464，与原报告一致。各模型通过原测试fixture的两个不同长度、含缺图样本的前向检查；参数及缓冲区不变，梯度为空，优化器更新0次。具体记录见 `observed_final_test_local_validation.json`。

CPU检查没有读取真实训练、验证或测试缓存，也没有生成正式评估指标。CUDA验证复现与测试补测由用户按上述命令启动；本次没有自动启动服务器任务。
