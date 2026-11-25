# ConCat 和 VNOIP 原版训练入口的六窗口实验

每个模型跑六个任务，共 12 组。沿用 Three_trend 的原始级联 ID、固定 train/valid/test 划分和 `(To,Tp]` 新增转发数。此前 3h→24h 的独立适配结果仍对应原来的时间窗口。本次运行目录含模型、任务和时间戳。

## 任务与作者配置

| 任务 | 数据与窗口 | 训练／验证／测试 | 作者设置来源 | ConCat `max_events / tpp_hdims / lr` | VNOIP `max_events / tpp_hdims / K / timesteps / KL / MSE` |
| --- | --- | --- | --- | --- | --- | --- |
| TW1 | Twitter A 1h→72h | 17248／3696／3695 | Twitter 1 天 | 10000 / 32 / 0.002 | 10000 / 64 / 12 / 1000 / 0.4 / 0.5 |
| TW3 | Twitter A 3h→72h | 17248／3696／3695 | Twitter 1 天 | 10000 / 32 / 0.002 | 10000 / 64 / 12 / 1000 / 0.4 / 0.5 |
| WB05 | Weibo 0.5h→24h | 3923／840／840 | Weibo 0.5 小时 | 10000 / 64 / 0.002 | 10000 / 128 / 4 / 1500 / 0.6 / 0.1 |
| WB1 | Weibo 1h→24h | 3923／840／840 | Weibo 1 小时 | 40000 / 128 / 0.0015 | 15000 / 128 / 32 / 1500 / 0.4 / 0.5 |
| HT1 | Hashtag 1d→28d | 3006／644／643 | Twitter 1 天 | 10000 / 32 / 0.002 | 10000 / 64 / 12 / 1000 / 0.4 / 0.5 |
| HT3 | Hashtag 3d→28d | 6410／1374／1373 | Twitter 2 天 | 10000 / 16 / 0.002 | 15000 / 128 / 32 / 1000 / 0.2 / 0.1 |

取值依据是作者快照中的 ConCat `run.sh` 和 VNOIP `README.md`。Twitter A 两组使用同一套参数，便于比较观测时长。作者未提供 Hashtag 专用配方，两个窗口分别借用最接近的 Twitter 观测时长配置。VNOIP 六组学习率均为 0.002。两模型均沿用原入口默认 seed 0、最多 100 轮和按验证集 MSLE 选最佳。ConCat `run.sh` 中微博 1 小时的 `-lr` 按原训练入口写为 `--lr`。VNOIP README 中微博 1 小时的损失权重续行合并至同一条命令。

## 数据接入位置

- `tools/prepare_native_baseline.py` 校验原始数据指纹、冻结目标配置和划分，输出原生 `train/val/test` 的级联文件。根帖先写入，随后写入按时间排序的保留事件，最多 100 行事件（含根帖）。重复转发用户按事件保留，目标按完整原始记录统计。`cascade_ids.json` 记录原始 ID、原入口读入的整数 ID 和标签。
- 两边均调用各自的 `gen_emb.py`，沿用原来的 GraphWave 和 NetSMF 计算。全局无向图沿用原预处理的 train/val/test 保留观测边范围。接入改动保留小数秒、纳入恰好发生在 `To` 的事件，显式保留孤立根节点。`To` 处的局部边权按原公式为零。NetSMF 参数仍用原脚本的维数、窗口、轮数和 worker 数。旧 CogDL 对 `np.int` 的兼容仅在预处理进程生效。
- VNOIP 在原始时间戳上重新分箱，使用表中作者参数 `K`，输出原加载器期望的 `[观测计数含根帖, 未来箱计数…]`。观测截止归观测，未来箱内部边界归前箱，预测截止归最后一箱。逐箱和严格等于固定标量标签。Three_trend 的 K=7 目标只用来核对固定窗口、划分和目标。
- 训练直接调用各自的 `train.py`。ConCat 使用既有分支中已恢复的 ODE 依赖源码。VNOIP 保留既有的模块名拼写修复、`mse_beta` 浮点参数解析及 CUDA 设备参数。沿用作者的 batch sampler、前向、归约、优化和评价代码，也沿用 VNOIP 原入口的 padding 行为。

## 服务器操作

每个挂载上在终端先执行一次初始化。下面用新目录。脚本自动尝试 `/mnt/network_data` 和 `/mnt/share`。不同的挂载布局可先指定 `PERSONAL`，不同环境可指定解释器绝对路径 `PY`。已有签名一致的预处理结果可以复用。

```bash
for mount in /mnt/network_data /mnt/share; do
  candidate="$mount/personal_space/xiemingzhou"
  if [ -d "$candidate/projects" ] && [ -x "$candidate/envs/xmz_concat/bin/python" ]; then
    export PERSONAL="$candidate"
    break
  fi
done
: "${PERSONAL:?请设置当前服务器的个人目录}"
PROJECTS="$PERSONAL/projects"
ADAPTER="$PROJECTS/Three_trend_native_baselines"
git clone --branch feat/native-concat-vnoip-baselines --single-branch \
  https://github.com/xiemingzhou/Three_trend.git "$ADAPTER"
git clone --branch feat/three-trend-native-baselines --single-branch \
  https://github.com/xiemingzhou/concat_personal.git "$PROJECTS/ConCat_three_trend_native"
git clone --branch feat/three-trend-native-baselines --single-branch \
  https://github.com/xiemingzhou/vnoip_personal.git "$PROJECTS/VNOIP_three_trend_native"
```

每个终端选一组和一张空闲卡。最后一个参数是 `nvidia-smi` 中的 GPU 编号。

```bash
bash "$ADAPTER/tools/run_native_baseline.sh" concat TW3 0
bash "$ADAPTER/tools/run_native_baseline.sh" vnoip TW3 1
```

`concat` 和 `vnoip` 均接受 `TW1 TW3 WB05 WB1 HT1 HT3`。首次运行会在模型目录编译原版 Cython batch sampler。预处理文件写到 `data/three_trend_<任务>_o<To>_p<Tp>/`。可加 `PREPARE_ONLY=1` 先生成数据。当前机器上的数据路径和文档不同，可用 `SOURCE_CACHE`、`SOURCE_RAW` 指定相同冻结缓存和原始文件。脚本会拒绝文件指纹、标签或划分不一致的输入。

每次正式运行生成独立的 `outputs_three_trend/` 子目录，保存原版 `model.pth`、`prediction.csv`、日志、数据身份和实际命令。`status.txt` 标记原入口成功退出并生成最佳模型和预测。验证和测试的最佳 MSLE 对应同一次验证集最佳更新，记录在原训练日志中。需要完整精度的测试 MSLE 时可用 `prediction.csv` 的 `label` 和 `pred` 按 `log2(1 + count)` 复算。
