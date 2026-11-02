# 优化方案对应关系与E1推理对照

后续状态：E1真实有图验证对照已回传；先验标量监督已在独立分支实现，详见[先验监督说明](prior_scalar_supervision.md)。本页保留第一次推理工具提交的范围、命令和验证状态。

依据：用户提供的 `E:\澳大\research\9-mttcas\优化方案.docx`，标题为《传播趋势预测模型首轮实验问题诊断与后续优化方案》，日期2026年11月2日。用户要求以此方案为主，并保留现有图、ConCat、粉丝三路编码与门控融合。本次实现E1及其评价工具；E2/E3暂未修改训练目标。

总优化范围覆盖E1–E4，用户允许按依赖关系分批提交，不要求一次全部改完。E1比较既有权重的推理策略；E2增加先验标量监督；E3在E2上独立增加原始尺度Huber；E4先分析三划分分布和观察覆盖，再按证据决定是否比较更长序列。E2/E3可以共用配置与日志改造，但保留各自权重开关和独立对照；本轮仅提交推理与指标部分。提交标题与正文直接描述改动，不使用实验编号。

## 本次修改对应哪些章节

| 方案章节 | 方案要求 | 本次实现位置与行为 |
|---|---|---|
| 3.4 固定采样能够复现结果但不能代表完整预测分布 | 对照单次采样、潜变量均值和少量采样，区分点预测与不确定性 | `training/prior_evaluation.py`执行四种先验策略；多采样只报告点预测，不宣称校准预测区间 |
| 4.5 潜变量均值与少量采样集成 | 零噪声均值解码；4次采样的原始平均及对数平均；复用编码结果 | 每批只调用一次原上层编码器、观察曲线编码及先验分布网络；顺序求解未来ODE；原始/对数平均共用4份解码结果；单次策略复用第0份采样 |
| 5.2 E1先验推理策略 | 复现最佳权重的原验证结果；噪声由种子、ID和采样序号决定；记录成本 | `tools/compare_prior_inference.py`只读加载既有best；默认valid；核对实际使用缓存的指纹与时间配置，检查单采样MSLE是否复现；`training/engine.py`扩展噪声索引，第0份严格保留历史算法 |
| 5.6 统一评价与模型选择 | 保留log2-MSLE，增加原始误差、总量偏差和固定分组 | `training/metrics.py::scalar_prediction_metrics`新增原始MAE/RMSE/R2/PCC/WAPE、总量及偏差、低估率；分组为0、1–3、4–7、8–15、>=16，补充>=64；各组保存误差和以核验总体分解 |
| 6.1 推荐实施顺序 | 新训练前先完成E1，再进入E2/E3 | 当前入口不训练、不更新优化器、不重建缓存；服务器先回传E1验证结果，下一步再实施先验监督 |
| 6.2 最小代码修改范围与检查 | 检查零噪声、跨批次稳定、未来标签隔离及分组守恒 | 新增/扩展定向测试；验证后验网络不参与E1、目标改变不影响预测、编码只运行一次、4次采样仅需4次采样解码、评估后恢复模式且权重不变 |

本次没有实现4.1/5.3中的先验标量权重0.25，也没有实现4.2/5.4中的训练集P90归一化Huber权重0.05。4.3加权、4.4回归校正、5.5扩大序列等仍按原方案作为后续独立对照，不与E1混合。

## 三路结构与运行基线

`model/`目录、图预处理、粉丝分箱、ConCat、门控融合、未来ODE、预测器及原训练入口均未改动。唯一既有训练工具的改动是`fixed_prior_noise`新增可选`sample_index`，默认0与旧版本逐位一致；原`evaluate`仍只执行一次先验采样。既有检查点格式、参数名、训练目标及默认训练行为保持原样。

方案正文的统计来自旧无图`1031`。当前默认先对最近已完成的有图运行执行同一E1流程：

| 项目 | 无图1031 | 有图1031_image |
|---|---:|---:|
| best epoch（从0开始） | 5 | 5 |
| 最佳验证log2-MSLE | 0.877522104230278 | 0.8576001465578615 |
| 测试log2-MSLE | 0.8848343253 | 0.8855496060 |
| 原始MAE | 3.1985915098 | 3.1713132174 |
| 原始RMSE | 9.0901125778 | 9.1123673404 |
| 总量相对偏差 | -30.8493% | -33.0709% |

这些表内数值是既有预测的float64复算，不是E1新结果。原方案中的高值误差结论在有图结果上仍然成立；两种图缓存的全局特征指纹不同，不把两次运行当作只改变图片的严格消融。数据仍为A版，To=10800、Tp=86400、K=7，现有有图、粉丝、标签缓存全部复用。

## 服务器运行E1

只读使用正式best.pth；不传last.pth，不对现有训练目录写入。入口要求checkpoint的epoch等于best_epoch。默认继承检查点种子和batch size，按检查点容差构造原模型并严格加载权重。输出目录必须不存在。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git pull --ff-only
python -B -m unittest discover -s tests -p 'test_scalar_metrics.py' -v
python -B -m unittest discover -s tests -p 'test_popularity_training.py' -v

python -B -u tools/compare_prior_inference.py \
  --checkpoint outputs/twitter_A_images_bs64_20261031_184940/best.pth \
  --graph-data twitter_A_images \
  --global-cache data/twitter_A_images/global_10800.pkl \
  --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
  --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
  --device cuda:0 --split valid --samples 4 \
  --output "outputs/e1_images_valid_$(date +%Y%m%d_%H%M%S)"
```

先确认神经测试无skip，再运行真实E1。程序输出`report.json`及每种策略各自的逐级联预测。报告中：

- `baseline_check.passed`必须为true；默认绝对容差1e-5，单采样应复现该best的原验证MSLE。失败会保留报告、标记`BASELINE_MISMATCH`并以非零状态退出，不能用不匹配结果选策略。
- `fixed_single`为历史单次先验；`latent_mean`严格使用零噪声；`mc_raw_mean`平均原始预测；`mc_log_mean`等价于平均log2(1+预测)后反变换。
- MC第0份与历史单采样共享同一噪声；索引1及以后独立按种子/ID/索引生成，不改变全局随机数状态。默认4份，有实际收益后可再运行`--samples 8`。
- 各策略耗时分为共享编码/先验和本策略未来解码，以便比较推理成本。它不含数据加载、指标和JSON时间；CUDA峰值显存属于整组比较，不冒充各策略独立运行的峰值。
- WAPE、总量偏差和低估率均为比率，例如0.64表示64%；R2/PCC常量样本等未定义值为null。分组不是筛选，所有级联均保留。
- 不自动根据测试集选择策略，也不自动声明获胜者。默认只运行valid；若在验证后确定最终策略，test必须明确指定一种`--strategy`，拒绝test+all。

## 验证状态与后续

本地全套101项，71项通过，30项因缺少torch/torchdiffeq/PyG跳过。原图编码来源AST、ConCat字节、粉丝残差块、未来ODE网络及预测器来源检查通过；80份Python解析通过，保留原GraphWave Python-2例外和既有警告。用新增纯指标函数复算两份现有测试预测，与报告及方案首轮统计一致。CLI help及test候选限制通过。

真实best的E1、CUDA计时与新增神经检查均待用户服务器执行。本地没有启动完整训练或预处理；没有修改原DOCX、`trend`副本、既有日志或检查点。按协作约定，本轮中文分步提交并推送后停止，等用户回传E1再推进E2。
