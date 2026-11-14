# Hashtag 有图训练

使用 `ablation/full-no-graph-gate` 分支。Hashtag 入口显式选择 `observed-follower`。GNN 和图片节点继续构造逐事件表示并输入 ConCat。最终门控融合 ConCat 和粉丝 TCN 的输出。

沿用已清洗的 88,108 条级联。按新版 MMCas 的时间设置，分别观测 1 天和 3 天，预测截止第 28 天。每组先筛选观测期至少有 9 条转发的级联，分别得到 4,293 和 9,157 条，再各用 seed=0 做 70/15/15 划分。图输入按原记录位置最多保留 100 个事件（含根帖）。未来标签统计完整记录的 `(观测截止, 第28天]` 新增转发。两组分别生成缓存。

图库使用原版 `download.py` 的 `photos/<级联ID>/<用户ID>/<序号>.<扩展名>`。按根帖、转发的顺序累计同一用户的有效 HTTP(S) URL，重建文件编号。仅给入选的观测事件加载图片。图片缺失或无法解码时对应 mask 为 0，事件仍保留。

## 在 151 准备

在检出本分支的服务器代码目录执行。下列 `TT_INPUT` 始终指向原始共享项目的数据目录，即使使用独立代码目录也不需要移动数据。如果要更新原共享 checkout，先确认该目录下的作业已经结束。

```bash
export TT_PERSONAL=/mnt/share/personal_space/xiemingzhou
export TT_INPUT="$TT_PERSONAL/projects/Three_trend/data"
export TT_RAW="$TT_INPUT/hashtag_cleaned_20261113_053954_2173262/datasets.pkl"
export TT_PHOTOS="$TT_INPUT/hashtag_cleaned_20261113_053954_2173262_user_gallery/photos"
export TT_PREDICTION=2419200
export TT_OUTPUT_BASE="$PWD/outputs"
export TT_DEVICE=cuda:0

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$TT_PERSONAL/envs/xmz_concat"
export PYTHON_BIN="$CONDA_PREFIX/bin/python"
git status --short --branch
git rev-parse --short HEAD

bash tools/launch_dataset.sh inspect hashtag
```

用启动器打印的 `tail` 命令查看日志。出现 `INSPECT_COMPLETE` 后，把该阶段的 `OUTPUT/report.json` 路径填入下面的命令。报告中有两组的数据划分、粉丝字段覆盖、观测图槽位匹配数和抽样解码数。

## 按窗口预处理、验证和训练

先执行 1 天组。开始 3 天组时把 `OBS` 改为 `259200`，另用其新缓存和验证报告。预编码需要当前环境的 BERT 和 CLIP 离线模型。

```bash
read -r -p '粘贴 inspect 阶段的 OUTPUT 目录: ' AUDIT_DIR
export TT_AUDIT_REPORT="$AUDIT_DIR/report.json"
OBS=86400
export TT_CACHE="$PWD/data/hashtag_o${OBS}_p${TT_PREDICTION}"
bash tools/launch_dataset.sh prepare hashtag "$OBS"
```

等到日志出现 `PREPARE_COMPLETE`，再运行验证。

```bash
nvidia-smi
read -r -p '输入可用的物理 GPU 编号: ' CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES
bash tools/launch_dataset.sh validate hashtag "$OBS"
```

等到 `VALIDATE_COMPLETE`，再启动正式训练。

```bash
read -r -p '粘贴 validate 阶段的 OUTPUT 目录: ' VALIDATE_DIR
export TT_VALIDATION_REPORT="$VALIDATE_DIR/report.json"
bash tools/launch_dataset.sh train hashtag "$OBS"
```

所有阶段用 `nohup`，启动器打印 `OUTPUT`、`LOG`、PID 和日志查看命令。在 `tail -f` 按 Ctrl+C 可以退出查看。训练结束自动加载验证集选出的 best 做最终测试。看到 `TRAIN_AND_TEST_COMPLETE` 后，训练输出目录内的 `report.json` 和 `test_predictions.json` 分别记录指标和逐级联预测。
