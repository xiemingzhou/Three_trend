# Twitter A两组观测时间：仅改变时间窗口

用户2026-11-06确认完整对齐发表版MMCas的Twitter时间设置，其他沿用main实验；同日再次明确本分支与main唯一实验差异是时间。分支从main的e7b1985创建：`feat/twitter-observation-settings`。

## 范围与不变项

| 设置 | To | Tp | 预测新增转发区间 |
|---|---:|---:|---|
| Twitter 1h | 3,600秒 | 259,200秒 | (1小时,72小时] |
| Twitter 3h | 10,800秒 | 259,200秒 | (3小时,72小时] |

依据：Jing等WWW2026论文第5.2.1节（PDF第6页、印刷页9762）。本分支仅新增缓存准备、校验、后台启动及测试说明，不修改main的任何既有模型／训练／预处理实现。

- 保留A版原始指纹和全部24,639条级联；原train/valid/test固定17248/3696/3695条，逐raw ID和internal ID校验，不重新划分，不按未来转发筛选，不切换论文的7,205条数据。
- 使用main完整三路＋双向属性图＋变分ODE。固定seed7、batch64、lr0.001、weight_decay1e-6、clip5、epochs50、patience10、KL0.4、重构0.5及原AdamW配方。
- 观测能量正则沿用main默认0.1，观测容差1e-6；未来ODErtol=1e-5、atol=1e-7。不引入0.0001正则实验、先验标量监督或TPP NLL。后者需独立分支，不能混入本次时间对照。
- 粉丝L=6、未来K=7、max_seq=100均保留。1小时组的6箱自然成为每箱10分钟；3小时组仍每箱30分钟。未来K=7网格根据新的To/Tp生成。
- 3小时组保留全部原图、文本、图片、用户和时间特征，仅更新graph/global中冗余的旧标签以及独立72小时目标；粉丝统计从同一原始数据按原规则生成。1小时组调用未修改的gen_emb.py重建观测图与选图。
- 原gen_emb.py对Twitter A的seed=0划分可复现；工具在编码前核对它将生成的raw/internal ID与split是否等于旧划分，编码后再次核对。任何不一致终止，不悄悄接受新划分。
- 所有新缓存写独立目录；旧24小时缓存／日志／模型不覆盖。72小时任务从头训练，不恢复24小时权重。

## 前置与本地验证边界

服务器必须仍有`data/twitter_A_images/datasets.pkl`、完整3小时旧缓存及COMPLETE图像元数据；1小时重新编码还需要`photos/`，3小时复用特征不要求重新读取图片文件。使用原xmz_concat环境。新工具校验原始A SHA256，打印72小时目标统计及24小时后有记录的级联数。若全库没有24小时后的事件，拒绝准备72小时训练。存在晚期事件仍不能证明每条级联采集完整；采集覆盖说明继续保留为未记录。

本地纯数据测试验证了新To/Tp下的标签、精确划分拒绝条件、图缓存只替换标签且其余11部分逐对象保留，以及错误ID／split／旧标签拒绝。未在本地执行全量原始A、真实1小时BERT/CLIP/NetSMF提取或GPU训练。3小时复用路径无需重新加载预训练编码器。

2026-11-07完成本地核对：新增6项纯数据测试通过；全套112项中79项通过、33项缺少torch等运行依赖而跳过；来源／语法检查通过（保留历史GraphWave Python2语法例外及既有invalid escape警告）。本机无可运行Bash，因此后台脚本未在本地做Bash语法／进程验收，下方先在服务器运行`bash -n`；脚本内两个Python检查段在本地单独编译和核对。相对main没有改动任何已有文件。

## 服务器命令

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
# 若该机器实际使用/mnt/network_data挂载，替换上面项目路径。
git fetch origin
git switch feat/twitter-observation-settings
git pull --ff-only origin feat/twitter-observation-settings
conda activate xmz_concat

python -B -m unittest discover -s tests -p 'test_observation_setting.py' -v
bash -n tools/launch_time_settings.sh
```

先准备3小时组（复用已有特征），命令会后台运行，同时打印日志和PID：

```bash
bash tools/launch_time_settings.sh prepare 10800
```

日志末尾出现`PREPARE_AND_VALIDATE_COMPLETE`，并存在`data/twitter_A_images_o10800_p259200/time_setting_validation.json`的PASS后，才启动训练：

```bash
bash tools/launch_time_settings.sh train 10800
```

1小时组需要重新编码，准备和训练分开调用：

```bash
bash tools/launch_time_settings.sh prepare 3600
# 等PREPARE_AND_VALIDATE_COMPLETE后再执行：
bash tools/launch_time_settings.sh train 3600
```

不要把prepare和train直接连续粘贴当作同步执行；prepare已后台启动，不会阻塞终端。建议两组顺序执行，避免同卡并发训练及预处理内存竞争。任何阶段失败停止并保留日志和目录，不自动删目录或重新启动。已有IN_PROGRESS目录不可直接重跑覆盖。

### 进度、停止和恢复

每次启动打印精确的`tail -n 50 -f ...log`与`ps`命令。Ctrl+C退出tail只停止看日志；训练停止使用打印的`kill -TERM PID`。训练worker用exec替换为Python，因此PID就是训练进程。

准备阶段含编码子进程，停止时先`pstree -ap PID`确认本任务Python子进程，先TERM子进程再TERM包装进程；不按python名称批量结束其他实验。

恢复训练仍用main的`--resume /完整输出目录/last.pth`入口，并传入与原运行完全一致的参数与该组新缓存。启动脚本的train仅启动新运行，不自动恢复；失败快照不是恢复检查点。需要恢复时根据实际输出目录给出准确命令，避免混用两组或24小时权重。

正式命令仍会按main规则在验证集选best后执行测试。TPP NLL尚未加入，所以本轮是时间设置对照，不称为含TPP监督的完整新方案。
