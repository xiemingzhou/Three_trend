# 冻结VNOIP特征Probe：分组五折与独立验证比较

来源：协议分支`bcd6da287159dd16e0d8ebdb2b1d0b9a65d28ddc`。新分支`diag/vnoip-feature-probe`不合入诊断分支，原main／协议分支／diag-vnoip-chain保持不变。本轮只新增两个工具、定向测试和本文档。

## 范围与进程隔离

`tools/extract_vnoip_probe_features.py`读取指定epoch6 best及run_config，冻结主模型，eval/no_grad，无优化器、无反向传播。先valid再train；每次特征计算只编码一次c，通过现有head.variational_terms构造一次真实future后验并求p/q。valid使用原predict入口复现历史MSLE=0.8581547551340871，容差1e-6。p/q共用ID固定噪声seed7/sample_index0，q是oracle，不可部署。

`tools/fit_vnoip_feature_probes.py`是另一个CPU进程，只读特征数组，不导入或加载主模型。只有独立probe MLP有Adam优化器。它不读取best、不修改源模型，不读取test。不会修改模型、训练器、损失、ODE、预处理，不加入TPP、截断、prior监督或alignment删除。

指定best SHA256：`e22ece0cb9ab8fa35f68c7f707b09eab46370b459ee0492fbcba6c8d1e4463aa`。同时核对run_config/checkpoint配置、实际train/valid/global/follower/target/image元数据文件SHA；不读test图。原始datasets.pkl仅核对来源元信息，不声称重读了原文件。提取前后检查best文件SHA、主模型参数/buffer逐位不变、requires_grad=false及grad=None。

共享global／target／follower文件本身包含多个split的记录；test_read=false表示不实例化test数据集、不提取test特征、不算test指标，也不以test选择probe，不表示共享文件中没有test元信息。

## 数组与列定义

N分别为17248/3696；时点为3、6、9、12、15、18、21、24小时。

| 数组 | Shape／列定义 |
|---|---|
| raw_cascade_id | [N] Unicode原始字符串，不转浮点／整数；所有数组共享该行顺序 |
| c | [N,64] condition |
| p_mu/p_scale、q_mu/q_scale | 各[N,64] |
| p_log/q_log | 各[N,8]，log2(1+累计转发数) |
| p_seq/q_seq | 各[N,8]，冻结seq_feature输出 |
| p_h/q_h | 各[N,8,64]，To至Tp状态；不包含ODE零时刻 |
| p_summary/q_summary | 各[N,392]，mu、scale、首、末、均值、末减首各64维，随后8个时点L2范数 |
| observed_context | [N,68]：curve有效点数、log2(1+n_obs)、最后转发秒数/10800、h_obs64、log1p(interval_integrals)1；无转发的最后时间为0 |
| target、observed_length | 各[N]，整数未来新增转发数、完整观测转发数；不进入特征矩阵 |
| p_readout/q_readout | 各[N]，冻结原标量头的参考预测 |

float特征保存float32；ID、计数保持精确。summary供复核，不额外增加本轮CV。latent块640列固定为mu[0:64]、scale[64:128]、h按时间优先展平[128:640]，即列128+t*64+j对应h[t,j]。

| 特征集（共15组） | 维度 |
|---|---:|
| c_only | 64 |
| p_raw_only / q_raw_only | 8 |
| p_seq_only / q_seq_only | 8 |
| p_latent_only / q_latent_only | 640 |
| c_p_raw / c_q_raw | 72 |
| c_p_seq / c_q_seq | 72 |
| c_p_latent / c_q_latent | 704 |
| pq_all（每路raw8+seq8+latent640） | 1312 |
| c_observed | 132 |

包含q的7组标为oracle=true/deployment_eligible=false。其余组仅用观测信息及固定噪声。标签与分组键独立保存，按特征白名单组矩阵，不能自动把所有数值列作为输入。

## 五折、拟合及选择冻结

原train内部使用StratifiedGroupKFold(5, shuffle=True, random_state=7)。group为raw_cascade_id，互斥分层为0、1–3、4–7、8–15、16–63、>=64。按ID保存fold与SHA，所有特征/目标/probe复用。每类不足5个group明确失败，不合并类别。原数据本应唯一级联ID；group不能识别不同ID但内容相似的样本。

每折scaler仅在fold-train拟合；常数列变0。最终scaler在全train拟合。Ridge带截距，以中心化SVD求解；同一折的分解供两种目标和所有alpha复用，避免重复SVD。该实现由独立正规方程测试核对。

- 主目标raw：拟合整数计数。辅助log1p：拟合自然对数log1p(y)。二者单独展示，不按valid挑目标口径。
- Ridge alpha=0.001/0.01/0.1/1/10/100/1000。
- MLP：一隐藏层ReLU，宽度32/64，学习率0.001/0.003，线性输出、无dropout。
- 仅probe使用Adam，betas=(0.9,0.999)、weight_decay=1e-4，CPU4线程、seed7，batch512。
- CV最多100轮，fold-val MSLE降低至少1e-5时保留best并重置patience；10轮未改善停止。触顶显式记录。
- raw输出在评价时clip到非负；log输出先clip到非负再expm1。反变换溢出是失败，不人为限制极大预测。
- 用五折平均MSLE选参，报告各折train/held指标、std(ddof=1)、pooled OOF。1e-8内并列时Ridge优先大alpha；MLP优先小width，再小lr。
- 完整train refit：Ridge按所选alpha；MLP使用所选候选五折best epoch中位数，固定轮数，不再早停。

共有1050次Ridge CV、600次MLP CV，以及60次refit。候选某折失败后不再具有选择资格；错误保留。必需组合没有获选模型时整体未完成，不打开valid，不静默少跑模型。

**所有CV选择和refit完成后，先落盘cv_selection.json及模型文件SHA，再打开valid特征/标签。** 每个锁定probe仅预测valid一次；所有CI只重采样已保存预测。不按valid回调超参、容量或epoch。这里的valid此前已参与主模型best选择和诊断，不能重新称为从未使用的holdout。

## 统计与输出

输出采用新根目录，其下features/和fit/分别创建，互不覆盖。

- features/：valid_features.npz、train_features.npz、folds.json、feature_manifest.json，含shape、列定义、输入路径/指纹、版本、seed、共同噪声定义、完整性检查、GPU峰值。
- fit/：probe_results.json、cv_selection.json、models/*.npz、cv_events.jsonl、valid_predictions.jsonl、probe_summary.md。
- 中途失败保留已输出数据、模型和日志；FAILED/PARTIAL_FAILURE/RUNNING都不是验收完成。

指标为log2-MSLE、raw MAE/RMSE/R²。总体和目标规模0/1–3/4–7/8–15/>=16/>=64给出1000次percentile bootstrap 95% CI；>=16与>=64是重叠报告组。少于20条标记sparse；常数真值R²为null。观测长度额外按0–9/10–29/30–99/100–299/>=300报告。

Bootstrap seed7，同一验证ID顺序、同一重采样索引用于所有模型和配对比较；分组内重采样也对所有模型固定。CI不含checkpoint/训练seed变化，也未作多重比较校正，不当作确认性检验。

统一delta=MSLE(A)-MSLE(B)，正值表示B改善；comparisons按raw/log1p和ridge/mlp分别存储：delta_msle、ci95、relative_improvement、effect_gt_0p005、positive_ci、increment_supported、b_noninferior_to_a_margin_0p005、no_supported_gain_of_0p005。

| 问题 | 预声明比较与证据 |
|---|---|
| p是否在c之外有增量 | c_only_vs_c_p_raw/seq/latent：delta>0.005且CI下界>0 |
| p是否可独立替代c | c_only_vs_p_*_only：delta CI下界>=-0.005；不等于有条件增量 |
| 没有实用改善 | c_only_vs_c_p_*：CI上界<=0.005；不宣称严格相等 |
| q是否更可读 | p_*_only_vs_q_*_only：delta>0.005且CI下界>0；q为oracle |
| 哪种表示可读 | 同目标、同probe的raw/seq/latent配对，全部报告 |
| p/q都弱 | 联合上述差距和增量；只限本表示／probe容量，不直接定位ODE或CurveEncoder |

原始均值/中位数、expm1(mean(log1p(train_y)))、p/q自然增量、原模型readout作为参考。结论先“待审读”，返回后分别给支持/不支持/证据不足及唯一下一步建议；不自动训练或改模型。

## 服务器准备：独立副本

不切换现有three_trend_3或three_trend_diag。TT_PROBE必须不存在；只链接已有缓存，不生成新缓存。按本次源运行设置路径，如实际位置不同，调整TT_SOURCE/TT_RUN。

```bash
set -euo pipefail
TT_SOURCE=/mnt/share/personal_space/xiemingzhou/projects/three_trend_3
TT_PROBE=/mnt/share/personal_space/xiemingzhou/projects/three_trend_probe
git clone --single-branch --branch diag/vnoip-feature-probe https://github.com/xiemingzhou/Three_trend.git "$TT_PROBE"
cd "$TT_PROBE"
mkdir -p data outputs
for TT_NAME in twitter twitter_A_images twitter_A_no_images; do
  test -d "$TT_SOURCE/data/$TT_NAME" || { echo "缺缓存: $TT_NAME"; exit 1; }
  test ! -e "data/$TT_NAME" && test ! -L "data/$TT_NAME" || { echo "目标存在: $TT_NAME"; exit 1; }
  ln -s "$TT_SOURCE/data/$TT_NAME" "data/$TT_NAME"
done
conda activate /mnt/share/personal_space/xiemingzhou/envs/xmz_concat
TT_RUN="$TT_SOURCE/outputs/twitter_A_protocol_train_vnoip_cosine_seed7_20261107_170000_3339079"
python -B -m unittest discover -s tests -p test_vnoip_feature_probe.py -v
nvidia-smi
```

先确认19项测试无失败无skip，并确认GPU 0可用。不要与其他GPU任务冲突；需换卡时明确设置CUDA_VISIBLE_DEVICES并记录，不自动换卡。

### 两批重复提取与显存预检

```bash
TT_SMOKE="outputs/vnoip_probe_smoke_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
nohup env CUDA_VISIBLE_DEVICES=0 python -B -u tools/extract_vnoip_probe_features.py \
  --run-dir "$TT_RUN" --device cuda:0 --smoke --output "$TT_SMOKE" \
  > "${TT_SMOKE}.log" 2>&1 < /dev/null &
TT_SMOKE_PID=$!
printf '%s\n' "$TT_SMOKE_PID" > "${TT_SMOKE}.pid"
echo "$TT_SMOKE"
tail -n 40 -f "${TT_SMOKE}.log"
```

预期PARTIAL_FEATURES，每个split128条，首两批各重复提取一次。所有模型状态/hash检查为true。baseline.passed=null是预期：子集不能与全量基线比较。该输出不生成五折，不允许fit。

### 正式特征提取（GPU）

```bash
TT_JOB="outputs/vnoip_feature_probe_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
mkdir "$TT_JOB"
nohup env CUDA_VISIBLE_DEVICES=0 python -B -u tools/extract_vnoip_probe_features.py \
  --run-dir "$TT_RUN" --device cuda:0 --output "$TT_JOB/features" \
  > "$TT_JOB/extract.log" 2>&1 < /dev/null &
TT_EXTRACT_PID=$!
printf '%s\n' "$TT_EXTRACT_PID" > "$TT_JOB/extract.pid"
echo "$TT_JOB"
tail -n 40 -f "$TT_JOB/extract.log"
```

等待FEATURES_COMPLETE、baseline.passed=true、valid3696/train17248和完整性检查通过后，才手动启动下一进程。特征计算每次只编码一次；首两批为重现性检查另重复计算一次，报告最大差。整个提取进程结束后释放GPU。

### 五折、refit与bootstrap（CPU）

```bash
nohup env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  python -B -u tools/fit_vnoip_feature_probes.py \
  --features "$TT_JOB/features" --output "$TT_JOB/fit" \
  > "$TT_JOB/fit.log" 2>&1 < /dev/null &
TT_FIT_PID=$!
printf '%s\n' "$TT_FIT_PID" > "$TT_JOB/fit.pid"
tail -n 40 -f "$TT_JOB/fit.log"
```

这些变量在同一shell有效；换终端时将TT_JOB重新设为已完成提取的目录。重复启动fit必须使用新输出目录，不覆盖旧fit。查看/停止：

```bash
ps -p "$TT_EXTRACT_PID" -o pid,etime,args
ps -p "$TT_FIT_PID" -o pid,etime,args
# 确认PID仍对应本次任务后，按需要停止其中一个：
kill -TERM "$TT_EXTRACT_PID"
kill -TERM "$TT_FIT_PID"
```

耗时规划（未benchmark）：提取15–40分钟；CPU CV/refit30–120分钟或更久；bootstrap1–10分钟。不是几分钟或已经实测的承诺。显存粗估2–6GB，16GB卡建议预留>=8GB；内存按4–8GB规划，真实GPU峰值看smoke。不会自动减batch、删特征、减fold或缩网格。

## 验收与回传

正式feature_manifest状态FEATURES_COMPLETE、原权重SHA不变、模型状态不变、无梯度、baseline误差<=1e-6；折分组不跨fold，feature和fold指纹可复核。fit状态COMPLETE、60个必需probe、15组特征都齐全；cv_selection在valid打开前锁定，test_read=false，valid每模型预测一次。candidate错误显式保留，缺必需结果不宣称完成。

回传整个fit目录、feature_manifest.json、folds.json及extract.log/fit.log。无需上传约数百MB的特征NPZ，除非后续需要独立复算特征。先验表示和oracle表示的结论分开；看valid后再调整probe的额外运行只能算探索性，不覆盖本次结果。

本地缺Torch、sklearn等运行依赖时明确skip。本地验证不代表真实检查点、CUDA提取、MLP或服务器五折已通过。中文提交并推送后停止，用户按上述后台命令运行；回传后再审读。

本次本地全套142项测试中102项通过、40项因依赖缺失跳过。新增19项中16项通过，分组五折运行、源head提取和probe MLP的3项运行测试待服务器；并未运行真实train/valid提取或1650次CV拟合。合成数据完整流程测试核对了60个模型锁定后才读valid、预测文件及JSON可序列化；该测试替代了重型拟合，不冒充真实CV运行。
