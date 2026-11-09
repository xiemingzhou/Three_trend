# 六组已完成消融的测试集补测（139服务器）

当前用户采用逐分支手动补测，操作见 [139服务器逐分支加载best补测指南](observed_manual_test_139_20261109.md)。本页保留之前的统一调度流程及失败记录。

本分支 `eval/observed-ablations-test` 从 main 的 `e7b1985f9e08d128adab7aaf2003917f4f11d42f` 建立，只增加评估工具、测试和本指南。模型、损失、训练器、缓存与已有实验文件均沿用原版本。

2026-11-09更新：改为在139服务器完成两个评估阶段。沿用原训练所在服务器、现有环境和共享缓存，保留评估脚本及数值检查阈值。本次仅修改本地指南，服务器检查均为只读；未启动任务、安装依赖或修改服务器文件。

139的个人目录前缀是 `/mnt/share/personal_space/xiemingzhou`，158是 `/mnt/network_data/personal_space/xiemingzhou`。用户当前给助手的服务器写入范围仅为后者，助手没有在139写入。下列139命令供用户手动执行，其中更新评估仓库和生成评估输出会写入139的 `/mnt/share/.../Three_trend_ablation_eval`。

## 158本次失败的原因与处理

失败目录是 `outputs/observed_replay_20261109_142517`。A1已经完成3696条验证预测，失败在逐样本数值核对。数据缓存指纹检查通过，级联ID顺序与标签全部一致，参数及缓冲区检查通过。

| A1核对项目 | 结果 |
|---|---:|
| 超过原逐样本误差阈值的预测 | 159 / 3696 |
| 最大预测绝对差，原始数量尺度 | 0.000087738037109375 |
| 平均预测绝对差 | 0.000001497128725130498 |
| 原验证预测重算MSLE，float64 | 0.8601121355568945 |
| 158验证预测重算MSLE，float64 | 0.8601121356673056 |
| 两份预测重算MSLE的绝对差 | 约1.10e-10 |

只读检查发现：158此次使用 RTX 4090，139当前使用 NVIDIA RTX PRO 6000 Blackwell Server Edition；两边当前Python均为3.10.22、PyTorch均为2.7.1+cu128、PyG均为2.7.0、torchdiffeq均为0.2.3、NumPy均为1.26.4。原训练报告没有记录GPU型号，不能据此确定训练当时的型号。本次回到原训练所在139服务器重放，仍由完整验证检查判定是否复现。

保留158失败目录，不修改其report或预测文件，不将其作为第二阶段输入。139重新运行第一阶段，使用独立的新输出目录；两个阶段都在139完成。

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

运行目录全名固定在 `tools/evaluate_observed_ablations.py` 的 `RUNS` 中。A1–A5 使用139的 `/mnt/share/personal_space/xiemingzhou/projects/Three_trend/outputs/`，A6使用 `/mnt/share/personal_space/xiemingzhou/projects/Three_trend_2/outputs/`。只读检查已确认139能看到现有评估仓库、验证图缓存、A1和A6检查点及原Python环境。目录如有迁移，可重复传入 `--run-root` 指定各个 outputs，或用 `--run-dir A6=/完整实验目录` 指定单组。多个同名副本会报错，需明确选择来源。

## 为什么不用反复切分支

当前分支提供评估调度器。每组使用 `git archive 原训练提交` 导出独立源码快照，在单独的 Python 子进程中导入原模型、数据加载器和评估器，再严格加载原 best。六组不共用 Python 模块缓存，也不切换已有训练目录的分支。

模型输入、掩码、ConCat 容差、batch64、FP32和指标计算都采用各自原代码。没有优化器或反向传播；加载后的所有参数及缓冲区在评估前后必须逐值相同，包括 ActNorm。未来标签由原评估器在预测完成后读取，不进入正式预测输入。

第一阶段逐样本复现3696条验证预测，核对级联ID顺序和标签。允许的数值误差为 `abs(new-old) <= 1e-6 + 1e-6*abs(old)`，验证 MSLE 与原 report 中 best 重载结果的绝对差不超过 `1e-6`。六组全部通过后，第二阶段才运行3695条测试预测。验证阶段会对测试缓存做文件指纹核对，但不加载测试图或进行测试预测。

每阶段核对七份缓存的 SHA256 和字节数，并在全部评估后复核；核对六组训练记录、原选模最小值、检查点元数据、原始数据指纹及输入文件指纹。PyTorch必须与原训练报告的 `2.7.1+cu128` 一致；其他依赖版本记录到报告，数值兼容性由验证集逐样本复现确认。两阶段必须使用同一评估提交、同一数据根目录、同一GPU和完整运行环境。

## 139：使用已有独立评估目录

在本机通过OpenSSH登录139：

```bash
ssh -o BatchMode=yes gpu-139
```

以下均在139执行。共享盘上的 `Three_trend_ablation_eval` 已存在，当前分支是 `eval/observed-ablations-test`，无需再clone。先查看Git状态，确认分支正确、工作区干净，再执行更新。不要同时在158更新这个共享评估仓库。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend_ablation_eval
git status --short --branch
git branch --show-current
git pull --ff-only origin eval/observed-ablations-test

export TT_EVAL_ROOT=/mnt/share/personal_space/xiemingzhou/projects/Three_trend_ablation_eval
export TT_DATA_ROOT=/mnt/share/personal_space/xiemingzhou/projects/Three_trend
export TT_PYTHON=/home/xiemingzhou/.conda/envs/xmz_concat/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1

"$TT_PYTHON" -B -c 'import torch, torch_geometric, torchdiffeq; print(torch.__version__); print(torch_geometric.__version__); print(torchdiffeq.__version__); print(torch.cuda.is_available())'
nvidia-smi
```

只读检查时139有一张GPU，使用物理0号卡，脚本内为逻辑 `cuda:0`；确认显存和计算资源足够后启动。使用现有环境，不重新预处理或安装依赖。已有 `Three_trend` 和 `Three_trend_2` 提供只读缓存与检查点，不切换它们的分支。

两个阶段必须在139的同一GPU和环境执行，保持上述环境变量一致。若重新登录，重新设置这些变量。验证成功后至测试完成前，不再更新评估仓库。

## 第一阶段：后台复现六组验证集

```bash
cd "$TT_EVAL_ROOT"
mkdir -p outputs
TT_STAMP=$(date +%Y%m%d_%H%M%S)
TT_VALIDATION="$TT_EVAL_ROOT/outputs/observed_replay_139_$TT_STAMP"
printf '%s\n' "$TT_VALIDATION" > outputs/observed_validation_139_path.txt

setsid nohup env PYTHONDONTWRITEBYTECODE=1 "$TT_PYTHON" -B -u \
  tools/evaluate_observed_ablations.py \
  --phase validate \
  --run-root "$TT_DATA_ROOT/outputs" \
  --run-root /mnt/share/personal_space/xiemingzhou/projects/Three_trend_2/outputs \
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
TT_VALIDATION=$(cat "$TT_EVAL_ROOT/outputs/observed_validation_139_path.txt")
tail -n 60 "$TT_VALIDATION.log"
tail -n 40 "$TT_VALIDATION/A1/worker.log"
test ! -f "$TT_VALIDATION/report.json" || "$TT_PYTHON" -c \
  'import json,sys; r=json.load(open(sys.argv[1])); print(r["status"]); print(list(r["results"]))' \
  "$TT_VALIDATION/report.json"
```

子进程依次运行 A1–A6，可将 worker.log 路径中的 A1 换成当前组。父日志在一组完成后进入下一组；缓存指纹核对会读取约GB级文件。成功状态必须为 `ALL_VALIDATION_MATCHED_NOT_TESTED`，并有六组结果。若再次失败，回传失败组的worker.log；不修改阈值或report来进入第二阶段。

## 第二阶段：后台补齐六组测试集

只使用第一阶段成功的目录。不要在两阶段之间更新评估分支、环境或GPU；不要用测试结果更换 best 或调参。

```bash
cd "$TT_EVAL_ROOT"
TT_VALIDATION=$(cat outputs/observed_validation_139_path.txt)
"$TT_PYTHON" -c \
  'import json,sys; r=json.load(open(sys.argv[1])); assert r["status"]=="ALL_VALIDATION_MATCHED_NOT_TESTED"; print(r["status"])' \
  "$TT_VALIDATION/report.json"
```

确认上述命令成功后启动：

```bash
TT_STAMP=$(date +%Y%m%d_%H%M%S)
TT_TEST="$TT_EVAL_ROOT/outputs/observed_final_test_139_$TT_STAMP"
printf '%s\n' "$TT_TEST" > outputs/observed_test_139_path.txt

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
TT_TEST=$(cat "$TT_EVAL_ROOT/outputs/observed_test_139_path.txt")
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
