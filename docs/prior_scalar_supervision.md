# 先验最终数量监督的实现与运行

后续图修正：当前新训练默认使用双向属性图。本页原先验监督对照命令明确指定`outward`以保留单独变量；双向与先验监督共同启用的命令见[双向属性图说明](bidirectional_attribute_graph.md)。

本轮按用户《优化方案》第4.1、5.3节实施先验标量监督，位于独立分支`feat/prior-popularity-supervision`，基于`fa3f9e8`。仅推送该分支，不合并main。总优化范围仍为E1–E4；本轮只完成E2，Huber、重平衡和输入长度调整不混入本次对照。

## 修改与方案章节对应

| 方案章节 | 本次修改 | 文件 |
|---|---|---|
| 3.2、4.1 先验最终标量直接监督 | 在已有prior_path上复用共享readout，新增prior_popularity；保留posterior popularity主输出。新增prior_pop的log2-MSLE，实验权重0.25，默认0 | model/variational_popularity.py、model/objectives.py |
| 4.1、5.3 日志及同口径诊断 | 训练历史记录pop和prior_pop；可选在同一验证batch、eval模式、相同固定噪声下计算先后验标量MSLE、曲线重建、KL、终态对齐及数量输出差 | training/engine.py、tools/train_trends.py |
| 5.3 匹配对照 | 保持相同初始化规则、seed=7、batch=64、lr=0.001、重建0.5、KL0.4、早停10和固定先验单次评价；以原始先验验证MSLE选best | tools/train_trends.py |
| 5.6 统一评价 | 每轮验证及最终测试增加原始MAE/RMSE/R2/PCC/WAPE、总量偏差和0、1–3、4–7、8–15、>=16分组，补充>=64；原指标不替换 | training/engine.py复用training/metrics.py |
| 6.2 配置及检查 | prior_pop_beta记录在run/checkpoint；旧正式检查点缺该字段按0解释；检查零权重值/梯度等价、先验直接梯度、两次ODE复用、推理标签隔离及诊断不改变正式预测/RNG | training/config.py、tests/及tools/validate_framework.py |

新增目标为：

```text
L = posterior_MSLE
    + prior_pop_beta * prior_MSLE
    + 0.5 * (posterior_reconstruction + prior_reconstruction)
    + 0.4 * (gaussian_KL + terminal_alignment)
```

prior_pop_beta默认0。为0时不向原总损失追加零权重运算，历史目标及梯度维持原口径；仍可记录prior_pop供观察。启用0.25时，最终新增数量误差可直接到达先验分布、未来ODE、共享预测头及观测编码器。没有新网络参数、没有第三次训练ODE求解，后验仍保留原有监督。

未修改GNN、ConCat、粉丝TCN、三路门控、原始数据筛选、未来标签、max_seq、ODE速率/容差或单调性保护。预测仍只接收观测输入。新增训练输出是已有先验轨迹的共享头读取，不把真实未来输入先验或部署预测。

## 推理对照回传及本次基线

`three-trend-log/优化e1`回传report和运行日志，CUDA上已完成有图best的3696条验证对照。权重SHA256与本地有图best一致，缓存指纹与有图运行一致，固定单次验证MSLE仅相差2.1014e-8；报告内分组样本数及误差和守恒。未回传各策略逐样本文件或单元测试输出，不把报告核验写成逐条预测复算或全部神经测试通过。

| 策略 | 验证log2-MSLE | 原始RMSE | >=16组MAE | 本策略推理秒/条 |
|---|---:|---:|---:|---:|
| 固定单次 | 0.857600168 | 16.089540 | 30.332951 | 0.018318 |
| 潜变量均值 | 0.854454383 | 16.084571 | 30.327549 | 0.018446 |
| 4次原始平均 | 0.857069933 | 16.090196 | 30.338718 | 0.028997 |
| 4次对数平均 | 0.857224215 | 16.090334 | 30.339310 | 0.028997 |

均值的MSLE改善约0.37%，4次采样成本约增加58%，高值误差没有实质改善。本轮训练比较继续固定单次评价，以区分监督变化与推理策略变化，不把均值设为新默认。

## 诊断与恢复边界

- `train.pop`是后验标量MSLE，`train.prior_pop`是同一训练前向中的先验标量MSLE；它们来自train模式。
- `validation.pop`继续是正式的先验固定单次验证MSLE，也是唯一best/早停依据；`validation.diagnostics`增加原始尺度及分组指标。
- `--diagnose-posterior-valid`只对验证额外计算`validation.posterior_diagnostic`。其中`means.pop`和`means.prior_pop`分别是同批次eval模式下的后验与先验MSLE，使用相同固定噪声；同时记录重建项、KL和absolute_prediction_gap。
- 后验诊断显式标记`uses_future_labels=true`、`used_for_selection=false`。它读取验证标签，属于分析结果，不是正式预测能力；最终测试不启用后验诊断。
- 该诊断增加验证前向/ODE开销，不增加训练更新或改变训练随机序列。默认关闭，推荐本轮显式开启以检查先后验差距。
- 历史v2检查点未记录prior_pop_beta时按0解释，原KL/重建权重必须存在。权重不一致时拒绝resume；0.25实验从头使用新目录，保留旧best和记录。新参数布局不变，旧权重仍可严格加载用于原推理对照。

## 服务器命令

先切换新分支并运行测试。本地只具备纯数据依赖，服务器神经检查不能skip。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch feat/prior-popularity-supervision
git pull --ff-only origin feat/prior-popularity-supervision
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
python -B -m unittest discover -s tests -v
```

测试通过后，手动启动有图、先验监督权重0.25的匹配训练：

```bash
set -o pipefail
TT_PRIOR_RUN="outputs/twitter_A_images_prior025_$(date +%Y%m%d_%H%M%S)"
python -B -u tools/train_trends.py \
  --route variational --graph-data twitter_A_images \
  --global-cache data/twitter_A_images/global_10800.pkl \
  --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
  --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
  --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
  --lr 0.001 --weight-decay 0.000001 --clip-norm 5 \
  --kl-beta 0.4 --mse-beta 0.5 --prior-pop-beta 0.25 \
  --attribute-graph-direction outward \
  --seed 7 --device cuda:0 --log-every 25 \
  --future-ode-rtol 1e-5 --future-ode-atol 1e-7 \
  --diagnose-posterior-valid --output "$TT_PRIOR_RUN" \
  2>&1 | tee "${TT_PRIOR_RUN}.log"
```

复用原缓存，不重新预编码，不从旧无先验监督的last/best续训。若补跑匹配的零权重对照，仅将`--prior-pop-beta`改为0，并使用另一个新目录；其他设置一致。回传run_config、history、report、test_predictions及终端日志。待结果支持先验监督后，再进入Huber对照。

## 本轮验证

本地106项检查中73项通过、33项因缺少神经依赖跳过。纯配置兼容、目标组合解释检查通过；主干来源和语法检查通过。旧结构检查只放行新增的一个prior_popularity共享readout字段，其他原有语句和返回字段仍要求与来源一致。新梯度、零权重数值/梯度等价、验证诊断不改变RNG以及真实训练均待服务器验证；未启动预处理或完整训练，不宣称预测已改善。
