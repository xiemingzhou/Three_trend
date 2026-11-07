# VNOIP预测链路只读诊断

基线：`feat/vnoip-training-protocol`的`bcd6da2`。诊断分支：`diag/vnoip-chain`。

本轮仅新增诊断脚本、测试和本文档。模型、训练器、损失、数据预处理保持不变。不训练、不执行backward、不创建优化器，不加入TPP、不截断观测曲线、不删除terminal alignment。正式运行仅使用验证图，不加载训练／测试图。

## 指定输入与校验

- 输入运行：`twitter_A_protocol_train_vnoip_cosine_seed7_20261107_170000_3339079`中的`best.pth`和`run_config.json`。
- 检查点：来源提交`bcd6da2`，epoch=best_epoch=6；任务3小时到24小时、K=7、seed7、batch64、图片启用、属性图双向、粉丝启用、观测正则0.1。
- 实际缓存：`data/twitter_A_images/global_10800.pkl`、`valid_t10800_s100.pkl`、`image_preprocessing.json`；`data/twitter/follower_to10800_l6_v1.pkl`；`data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl`。
- 实际读取缓存按run_config的data_identity计算SHA256和字节数，并与检查点身份、来源元信息及逐ID目标／观测事件对齐检查共同验证。不要求读取训练／测试图，不把未读文件写成“已校验”。原始datasets.pkl只核对缓存中的来源元信息，不重新读取930MB原始文件。
- 正式验证3696条、58个原顺序batch（末批48条）。通过原`model.predict`入口得到预测及其返回的c，每批仍只编码一次；再用同一个c重放拆分head路径。基线使用原评价器的Torch逐batch样本加权MSLE，应复现`0.8581547551340871`，绝对容差`1e-5`。另存float64复算和重放结果。不匹配即FAILED，停止正式干预。
- 新输出目录必须不存在，且不能位于原运行目录内。错误保存在report.json／summary.md；中途完成的JSONL仍保留。异常不得作为完成结果使用。

## 比较定义

全程eval与no_grad，模型参数和buffer运行前后逐位检查，参数grad必须保持None。每批GNN／ConCat／粉丝融合编码只运行一次；后续复用同一个c，不重新编码图。p/q和所有成对干预复用相同ID的epsilon；这是诊断的共同噪声耦合，与原训练中p/q独立抽样不同。

每批按seed7和该批ID列表生成固定随机环，确保供体没有自身映射。不跨batch重排，不改变batch组成。JSONL保存每个供体ID、future实际变化标记；report另外汇总真正改变future的子集，防止大量相同标签稀释敏感度。

| 诊断 | 实际操作 |
|---|---|
| future打乱／置零 | 改变传给后验构造的整行7维future增量；接收样本的观测计数、c、时间点与epsilon不变。所有评价仍用原真实标签；同时断言p的mu/scale/z/轨迹/预测保持一致 |
| latent扰动 | p、q分别使用mu+sigma*epsilon、mu、mu+2*sigma*epsilon，保持各自分布参数和c不变 |
| trend打乱 | 读出用供体trend；接收样本自身的latent／物理轨迹不变 |
| c打乱 | 仅替换标量读出的c；不重新求先验／后验或ODE |
| trend置零 | 将读出用log_trend置零，再经过seq_feature，保留网络偏置 |
| feature置零 | 直接把seq_feature输出置零；不等于trend置零 |
| 逐点重构 | p/q在3、6、9、12、15、18、21、24小时对真实累计log标签的MSE；To贡献=To_MSE/8，future贡献=7*future_MSE/8 |
| 对齐 | 仅记录原对称softmax KL、乘0.4后的值和原始latent终态差；不删除、不反向传播，也不据小数值宣判无效 |

临时hook只观察真实attention输入与CurveEncoder输出；用相同Q/K权重、head排列、mask及`sqrt(d_k)+1e-6`缩放重建attention权重，不替换任何前向方法。每次后验诊断记录未来7点的逐head总权重、相对`7/(观测曲线点数+7)`的比值、combined与observed embedding差异、future扰动相对真实combined embedding的变化。hook在正常／异常路径均移除。

观测转发数不含根帖；完整曲线通常为n+2点，最后一次事件正好在To时为n+1点。长度阶段只用sidecar统计全库；full阶段补充完整验证集统计。报告同时提供n>100、n+1>100及原始事件position>=100的实际图截断比例，不混淆图截断与完整曲线。

按观测转发数分组：0–9、10–29、30–99、100–299、>=300；空组保留null，少于20条标记稀疏。敏感度、attention给出分组及与观测长度的Spearman相关；单纯相关不代表“未来点稀释”的因果证明。

先验评价保持既有算法：fixed_single、latent_mean、mc_raw_mean、mc_log_mean，共用同一c。MC固定4次，样本0就是历史固定单次噪声，其余按现有sample_index=1..3算法生成。提供原始／log尺度指标、未来规模分组及观测长度分组。decode计时在CUDA上同步，复用的策略成本不能相加；它不含加载、先验context、平均聚合和JSON写入。

## 输出与审读

- `report.json`：输入指纹、运行环境、基线、统计、配对敏感度、attention、逐点重构、四种先验评价以及完成状态。
- `per_sample.jsonl`：逐ID原始标签、打乱供体、p/q基线与各干预预测、8点累计曲线和变化量、配对MSLE／MAE变化。mu/scale/z/latent的变化保留L2、相对L2、平均及最大绝对差，latent另报8点L2；不导出完整64维latent轨迹。读出干预的物理轨迹与实际读出输入分开记录。
- `baseline_predictions.jsonl`：在历史基线校验前逐批保存原入口预测、同c重放预测、真实标签及mu/scale/latent/数量轨迹的最大绝对差；即使复现失败也保留。report补充GPU型号、CUDA／库版本、TF32、确定性和线程配置，只记录环境，不修改这些开关。
- `summary.md`：简表与证据边界。2.1—2.6暂列“待审读”，next_recommendation=null；没有阈值自动判死模块。

返回三份文件及console后，再分别给出支持／不支持／证据不足及**唯一下一步建议**。终态对齐的训练作用无法仅靠此单检查点诊断确认。小规模输出为PARTIAL_DIAGNOSTIC，不做全验证基线通过声明。

## 服务器准备：不切换现有训练目录

在服务器创建独立诊断副本，只把已有数据目录链接进来；不切换仍在运行任务的共享目录。下面按本次运行所在的`three_trend_3`填写，若实际存放位置不同，只调整TT_SOURCE和TT_RUN。TT_DIAG必须是尚不存在的目录。

```bash
set -euo pipefail
TT_SOURCE=/mnt/share/personal_space/xiemingzhou/projects/three_trend_3
TT_DIAG=/mnt/share/personal_space/xiemingzhou/projects/three_trend_diag
git clone --single-branch --branch diag/vnoip-chain https://github.com/xiemingzhou/Three_trend.git "$TT_DIAG"
cd "$TT_DIAG"
mkdir -p data outputs
for TT_NAME in twitter twitter_A_images twitter_A_no_images; do
  test -d "$TT_SOURCE/data/$TT_NAME" || { echo "缺缓存目录: $TT_NAME"; exit 1; }
  test ! -e "data/$TT_NAME" && test ! -L "data/$TT_NAME" || { echo "目标已存在: $TT_NAME"; exit 1; }
  ln -s "$TT_SOURCE/data/$TT_NAME" "data/$TT_NAME"
done
conda activate /mnt/share/personal_space/xiemingzhou/envs/xmz_concat
TT_RUN="$TT_SOURCE/outputs/twitter_A_protocol_train_vnoip_cosine_seed7_20261107_170000_3339079"
test -f "$TT_RUN/best.pth" && test -f "$TT_RUN/run_config.json"
python -B -m unittest discover -s tests -p test_vnoip_chain_diagnostics.py -v
```

服务器应运行全部14项测试，无skip。缺少依赖或有失败时，先回传测试错误，不启动正式诊断。脚本不安装任何依赖。

### 小规模验收：两个原batch，128条

```bash
TT_OUT="outputs/vnoip_chain_smoke_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -B -u tools/diagnose_vnoip_chain.py \
  --run-dir "$TT_RUN" --device cuda:0 --max-batches 2 --output "$TT_OUT" \
  > "${TT_OUT}.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "${TT_OUT}.pid"
printf '输出=%s\nPID=%s\n' "$TT_OUT" "$TT_PID"
tail -n 40 -f "${TT_OUT}.log"
```

小规模结果须为PARTIAL_DIAGNOSTIC、128条、model_state_unchanged=true、parameter_gradients_absent=true、optimizer_updates=0，且无异常。baseline_check.passed=null是预期行为：128条不能与完整验证MSLE比较。

### 正式诊断：3696条完整验证集

小规模验收完成后手动启动；不需要重新训练或修改任何缓存。

```bash
TT_OUT="outputs/vnoip_chain_full_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -B -u tools/diagnose_vnoip_chain.py \
  --run-dir "$TT_RUN" --device cuda:0 --output "$TT_OUT" \
  > "${TT_OUT}.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "${TT_OUT}.pid"
printf '输出=%s\nPID=%s\n' "$TT_OUT" "$TT_PID"
tail -n 40 -f "${TT_OUT}.log"
```

同一shell中的查看／停止命令：

```bash
ps -p "$TT_PID" -o pid,etime,args
tail -n 60 "${TT_OUT}.log"
kill -TERM "$TT_PID"
```

正式验收：status=COMPLETE、baseline_check.passed=true、diagnosed_cascades=3696、progress.batches=58、全部ID恰好一次、模型状态不变且零优化器更新。报告保留原始浮点结果，不自动判断哪种策略获胜。

如先只看全库观测长度，可运行以下短命令；不会导入Torch或加载权重，不能替代完整诊断：

```bash
python -B tools/diagnose_vnoip_chain.py --run-dir "$TT_RUN" --phase lengths \
  --output "outputs/vnoip_lengths_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
```

## 本地验证状态

新增诊断测试共14项：8项纯逻辑／CLI检查可在本地执行，6项神经运行测试待服务器。首次交付时全套135项中93项通过、42项因依赖缺失跳过。长度CLI已在禁止Torch导入的子进程中执行，验证无需Torch；错误身份、原目录保护、失败报告、随机映射与统计分解检查通过。来源路径允许迁移，数据身份比较SHA256和字节数，而不是路径字符串。

本地未加载真实best.pth、未读取服务器Twitter A缓存，未执行CUDA、真实基线复现或正式诊断。服务器验收结果待回传，不提前宣布通过或给出性能结论。

## 2026-11-08：基线微小偏差的复现追踪

回传`vnoip_chain_full_20261107_193754_1846764/report.json`：旧脚本float64复算MSLE=0.8581799247368529，历史值0.8581547551340871，差2.5169603e-5。best.pth、run_config及各缓存指纹吻合，Torch同为2.7.1+cu128，模型状态未变。该报告没有逐样本基线或GPU型号，尚不足以确认偏差来自拆分路径、运行环境还是数值敏感性；不能直接归因于浮点舍入或放宽阈值。

此次只增强诊断工具：改用正式predict入口和原Torch指标定义作为基线，同c重放拆分路径并保存逐样本中间差异；历史阈值仍为1e-5，分解路径一致性仍为atol1e-6/rtol1e-5。新增`--baseline-only`可只跑复现追踪，不执行干预。若历史比较仍失败，状态仍为FAILED；通过时为BASELINE_ONLY。

本次本地全套137项测试中94项通过、43项因缺少依赖跳过；新增诊断测试14项中8项通过、6项神经检查待服务器。真实原入口是否复现历史值、GPU环境及同c重放一致性尚未在本地执行。

先在独立的`three_trend_diag`更新本分支，再执行下面的后台复现命令。无需更新正在训练的`three_trend_3`目录。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/three_trend_diag
git pull --ff-only origin diag/vnoip-chain
conda activate /mnt/share/personal_space/xiemingzhou/envs/xmz_concat
python -B -m unittest discover -s tests -p test_vnoip_chain_diagnostics.py -v
TT_RUN=/mnt/share/personal_space/xiemingzhou/projects/three_trend_3/outputs/twitter_A_protocol_train_vnoip_cosine_seed7_20261107_170000_3339079
TT_OUT="outputs/vnoip_chain_baseline_trace_$(date +%Y%m%d_%H%M%S)_${BASHPID}"
nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -B -u tools/diagnose_vnoip_chain.py \
  --run-dir "$TT_RUN" --device cuda:0 --baseline-only --output "$TT_OUT" \
  > "${TT_OUT}.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "${TT_OUT}.pid"
printf '输出=%s\nPID=%s\n' "$TT_OUT" "$TT_PID"
tail -n 40 -f "${TT_OUT}.log"
```

返回report.json、baseline_predictions.jsonl和本次.log；不复用或覆盖失败目录。若原入口与拆分路径一致但仍偏离历史值，需要继续核对环境／重复运行结果；若二者不一致，则根据逐阶段差异定位。两种情况都不能自动宣称根因已经修复。

这份回传还显示验证集观测转发p50=3、p90=8、p99≈29、max=278，超过100条仅5/3696（0.135%）。全sidecar为31/24639（0.126%）。因此“大量超长观测曲线普遍稀释未来点”的分布前提缺乏支持；attention及后验实际敏感度仍待完整诊断。
