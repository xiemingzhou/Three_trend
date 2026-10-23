# ⑬监督、变分损失与独立训练入口

## 当前验收结论与保留模型的训练方式（2026-10-23）

第6步用户回传已复核通过，源码05b89ac27453c5a45009591cf38c9591cf9c9538。当前七步迁移完成；本次第7步只归档回传并同步文档/索引，未修改模型、训练或学长指南原件。下方分阶段记录中的“待服务器”描述保留为当时状态，以本节为准。

### 回传、复核与结论

原始报告由用户控制台附件提取，字段原样保存在[scalar_framework_validation_20261023.json](scalar_framework_validation_20261023.json)，原服务器位置为`outputs/framework_validation_f67ly0_a/report.json`。本地没有SSH读取服务器checkpoint。报告在CPU/torch2.7.1+cu128下耗时59.160982秒。

- 原38条全记录独立重数、27/6/5全部join通过，完整观测转发250，未来转发602，Tp后197；未来七箱合计为[201,129,54,40,59,65,54]。训练/验证/测试未来总量465/92/45与旧global标签逐条一致。
- 两条真实训练级联图长度1/26，分别做B=2与B=1更新。16组参数均在两步中测到非零梯度及实际更新；有梯度不等于每种模态语义均有效，也没有分离普通任务与ConCat隐式正则各自贡献。
- v2模型、优化器及随机状态保存后，继续一步与恢复后继续一步一致；先验重复预测及改变未来标签不影响预测均通过。这是小步恢复数值对照，加上后述epoch恢复执行，不声称完整两轮不中断/中断逐参数对照已完成。
- 正式CLI先训练1轮且skip-test，再恢复到累计2轮，每轮14次更新，共28次。验证pop从1.5962707798到1.3152858714，best_epoch=1（第二轮）。测试在验证选best后仅用先验单次样本，不参与选模。
- 5条测试预测的原始MAE=3.0183177948，未舍入MSLE=0.2580023825。MMCas口径：MSLE=0.2580，MALE=0.4484，PCC=0.2212，MAPE=0.1266，SMAPE=0.1198，R²=-0.0871；旧get_smape=0.1266272992，与Metric.smape分开记录。
- 本地独立手算MSLE=0.2580023654，与torch报告相差约1.71e-8；MAE一致，六项四位小数指标一致，五条目标与本地原始计数一致。损失权重算术和验证best选择也已核对。

它证明新版在原样例上的工程闭环。两轮、五条测试不构成效果或最优性结论；本次没有训练MMCas基线，属性图问题仍未修复。日志中的末批裁剪前范数16.83/29.82不是裁剪失效证明。NumPy数组列表转Tensor警告属于性能提示。

验收程序已清理临时训练目录和checkpoint，只持久化一个报告JSON以及K=7输入sidecar。因此当前没有从这次验收保留下来的best.pth供后续训练。无需为本次文档提交重跑已通过的验收。

### 需要保存权重时的正式训练命令

以下是后续正式训练的用法，不是本次需要追加执行的任务。使用现有xmz_concat环境和同源mmcas_Twitter缓存，选择尚不存在的输出目录；K从目标sidecar读取。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -u tools/train_trends.py \
  --target-cache data/mmcas_Twitter/future_to10800_tp86400_k7_v1.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --epochs 2 --batch-size 2 --seed 7 --device cpu \
  --mse-beta 0.5 --kl-beta 0.4 \
  --output outputs/popularity_run_01 --skip-test
```

上述命令只训练和验证并保留best/last；去掉--skip-test可在验证选模完成后执行一次最终测试。正式实验应在选模和参数配置结束后才决定测试，不反复查看测试结果调参。续训时用相同数据、设备、模型及超参数，将--output替换为`--resume outputs/popularity_run_01/last.pth`，--epochs表示期望累计总轮数。v1分箱checkpoint拒绝加载；v2恢复仅承诺已记录的epoch边界条件，不恢复任意批中间位置。历史异常中断日志重复问题仍在审查台账中。

当前调用关系和损失完整定义见[接口约定](requirements_and_interfaces.md)，来源边界见[移植记录](migration_manifest.md)。以下保留第6步验收命令及历次提交过程，历史状态不覆盖本节结论。

## 2026-10-23分阶段修订：第6/7步真实图缓存集成验收入口

本次收到用户附件回传：fae15d2d399b9a87b5ee3d16ec06a995e2e906c7，61项全部通过、无skip，耗时10.340秒。包括清理前后同权重、同输入、同噪声的先验/后验结果、损失、梯度和v2严格加载对照；第4步训练机制回归也全部通过。PyG distributed和原utils的正则转义弃用提示保留，不改原始基线。该结果完成第5步验收，但没有使用真实图缓存执行完整新框架训练。

第6步新增项目级入口`tools/validate_framework.py`，复用原生产训练器，不写第二套训练算法或每轮临时辅助脚本。模型、数据定义、损失权重、评价公式、优化器和原MMCas训练脚本均不修改。新增6项纯报告核查测试在`tests/test_framework_validation.py`，防止集成入口错误接受漏批次、错误损失组合、错误选模或旧预测字段。

### 它实际执行什么

1. **真实数据接入。** 要求To=10800、Tp=86400、K=7。若指定目标sidecar不存在，调用既有prepare_future_labels.py生成新文件并核对global旧总量；已有文件只校验，不覆盖，也不将K=6文件改名当K=7。对原始全记录独立重数，使用已有graph_join检查train/valid/test全部原始ID、来源、时间、计数及model_inputs隔离，沿用既有数据划分。该测试集步骤只是数据一致性审计，不进行测试预测或选模。
2. **真实模型更新。** 在实际train图缓存中选最短/最长两条，初始化TRAIN观测ActNorm，按真实任务损失分别执行B=2与B=1更新。检查local projection、两级GNN、图读出、ConCat、粉丝、三路投影/门控、曲线编码、先验/后验、ODE隐状态/速率、趋势特征和预测器。每组要求在两步中至少一次有非零梯度及参数变化，不要求每个参数或每个batch都更新。分组更新不能证明每种模态均有效；原属性图消息方向疑点保持原状。
3. **真实模型恢复。** 保存第2步后的v2模型、AdamW和随机状态，在不中断模型上继续一步，再在严格恢复的模型上执行对应一步；比较损失、参数、优化器状态和Python/NumPy/torch/loader随机序列。另对真实训练样例执行只先验预测，重复评价、禁止后验网络被调用、修改未来标签后核对预测不变。该段两步训练外，两个恢复对照分支各执行一步；不读取验证/测试样例做诊断更新。
4. **正式CLI闭环。** 直接启动tools/train_trends.py：先训练1轮并--skip-test，再从同目录last.pth恢复到累计2轮；仅验证集选best，严格加载best后执行一次先验测试。默认原样例预计27/6/5条，每轮batch_size=2时14次更新、包含最后B=1；实际计数以global映射审计为准。检查两轮历史、两系数的目标算术、best/last元数据、测试ID和标签，并从保存的标量预测独立手算MSLE/原始MAE/get_smape，对照原MMCas六项报告指标。复核测试指标使用已有预测文件，不再运行一遍测试模型。

与生产训练一致，默认AdamW lr=0.001、weight_decay=1e-6、clip_norm=5、seed=7、kl_beta=0.4、mse_beta=0.5；此处不调参，不比较预测效果，不重新训练原MMCas基线。新大Twitter粉丝文件不能与这套原样例图缓存混拼，仍使用同源mmcas_Twitter粉丝sidecar。

### 服务器命令

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -u tools/validate_framework.py \
  --raw /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl \
  --target-cache data/mmcas_Twitter/future_to10800_tp86400_k7_v1.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --device cpu
```

在现有xmz_concat环境运行。输出按[1/4]到[4/4]标明阶段；这次执行真实图训练、恢复及完整样例CLI，明显比上一轮单元测试更多，不把10.340秒当运行时间预估。某阶段失败会直接抛错，不打印最终PASS。

成功后只有一份持久化验收结果`outputs/framework_validation_*/report.json`，完整路径在末行打印。生产CLI的两个训练进程仍按原训练器写检查点和日志，但都放在临时目录中；核查后连同诊断检查点清理，不保留每轮辅助脚本或重复结果JSON。K=7数据sidecar作为后续训练输入保留。若需要长期保存训练模型，应另用正式train_trends入口；这个命令是验收模式，不提供可供后续训练的best.pth。

请回传这一个report.json的内容；若报错，回传当前阶段标记及完整Traceback。预期status=PASS，source/config指纹与原38条K=7任务一致，三类图/粉丝/目标join均通过，更新组有证据，optimizer_rng_continuation=true，正式CLI完成2轮、验证选模及单次先验测试。记录中明确baseline_training_performed=false、effectiveness_claim=false、attribute_graph_issue_fixed=false。

### 当前已经验证到哪里

本地全套67项：46项通过、21项因缺torch等依赖跳过；新增6项报告检查全部通过。新CLI的--help可在本地正常执行。只读来源检查通过，70份Python文件解析成功（保留原GraphWave Python-2例外），原网络/读出/ConCat来源证据未变。本地原38条数据在内存中构造K=7并完成独立重数，config SHA256仍为a13b45c0f0b2fc7aaed3e3dbfe1e39ba4d824b2e2897a9e8ff2daebe24513837；未写入额外缓存或本轮结果文件。

真实图更新、真实恢复对照和两轮生产CLI在本地尚未运行，必须等服务器本次结果，不能把纯报告单元测试或上一轮61项通过写成这次集成PASS。收到本次PASS后，才可认定“组会修订后的大框架在原样例上重新跑通”；第7步仍需统一整理文档/指南/状态索引，GNN与三类trend的合理性、数据协议和方法效果仍继续作为审查内容。

## 以下保留先前提交的阶段记录

2026-10-23更新：用户已回传48f159f的7项训练检查全部通过（6.742秒、无skip）。第5步清理旧头与分箱路径，不修改下述训练协议，详见[清理记录与回归命令](variational_runbook.md)。下方第4步文字保留当时的阶段状态。

## 2026-10-22分阶段修订：第4/7步切换标量训练与评价

本节说明当前新版入口；下方两路线、K=6、分箱损失、多采样与v1检查点内容均为历史记录，不能作为新版命令或验收结果。第5步仍将删除旧确定性头及旧分箱读出，第6步做真实图缓存整体集成；本次没有修改GNN、ConCat、粉丝TCN、融合或ODE动力学。

### 当前实际训练链与损失

`tools/train_trends.py → training.engine.build_model → build_variational_popularity_model → 三路编码得到c → 先验/后验曲线编码及分布 → q采样、p采样、q求解、p求解 → 后验趋势与c进入原来源预测器 → popularity[B] → task_objective → backward/AdamW`。

正式训练入口只支持variational；不增加新旧后端切换。真实未来标签只经训练专用variational_terms参数进入后验及重构，预测的model_inputs中继续拒绝cascade_label_data等标签字段。观测基数取粉丝sidecar的完整观测事件数减根帖，不取图mask的截断长度；真实未来分箱保持int64进入累计目标构造，之后才转浮点log尺度。

```text
L = MSLE_log2(popularity_q, y_future)
    + mse_beta × (reconstruction_q + reconstruction_p)
    + kl_beta × (KL(q||p) + terminal_alignment)
默认 mse_beta=0.5，kl_beta=0.4；主任务系数固定为1。
```

- `y_future`仍是(To,Tp]内新增转发数，读取已核验的future_increment标量；模型直接读出该popularity，不对预测分箱求和。
- MSLE为`mean((log2(1+pred)-log2(1+y))²)`，两个操作数都是[B]，标签detach。对应MMCas原model/utils/utils.py::get_msle的公式，避免其[B,1]标签展开与新[B]输出发生广播。
- 两条重构项各自对[B,K+1]所有元素取平均；K=7时都包含To至Tp的8个全程累计log数量点。两个mean相加再乘0.5，不再除以2。
- 高斯KL保留按隐维求和/按B平均；终态softmax对称KL保留按2B归约。主损失使用后验popularity，不新增先验popularity主损失或分箱损失，双方重构、KL不设固定教师detach。
- 两个配置项直接对应原VNOIP的mse_beta和kl_beta：来源tools/reference_vnoip.py中训练后验读出及两路重构、KL返回式（约233—237行）；原VNOIP README的Twitter示例也使用0.5/0.4。数值是本次已讨论确认的起点，不是调参最优结论。CLI为`--mse-beta`与`--kl-beta`，不再接受旧五个分项权重参数。
- 训练日志保留pop、两个重构、两个KL的未加权值及objective。ConCat已有0.1能量正则的反向机制继续保留；它并非本节额外加到打印标量objective上的损失项。不启用未验收的TPP似然。

### 单次先验评价、指标与恢复

每条级联在评价时只取一个先验样本，噪声形状[B,H]，由seed与原始级联ID固定生成，不依赖未来标签、批次分组或全局RNG。取消--eval-samples，不做样本均值。预测完成之后才读取targets算指标。验证集选择best仍使用未四舍五入的先验pop MSLE；测试只在验证选模完成并严格加载best后运行一次，--skip-test沿用。

评价报告的`mmcas`字段直接调用现有model/utils/utils.py的msle、male、pcc、mape、smape、r2，沿用其对数与四位小数规则，对整个split一起计算相关性/R²。单样本或常量导致未定义的相关性/R²用JSON null表示。另保留原始计数MAE与未取整pop MSLE；`legacy_get_smape`对应train.py调用get_smape的公式，它与Metric.smape不是同一指标。预测文件只写级联ID、popularity、target_popularity，不写预测bins、total或累计量。

检查点schema改为`trend_popularity_training_v2`。恢复与最终加载best均先核对schema，再核对既有route/task/model/data/训练设置；v1分箱检查点明确拒绝，不自动迁移。新v2保存模型、AdamW、Python/NumPy/torch/loader随机状态；已有epoch边界恢复机制保留，设备和实验设置仍须一致。

### 本次检查与服务器命令

收到上次专项修订的用户回传：test_variational_popularity.py的10项全部通过、无skip，耗时4.277秒。覆盖c直接输入、来源采样顺序以及先验/后验读出；它不是本次训练入口修改后的运行结果。

本地本次全套58项：38项通过、20项因缺torch等依赖跳过。新增tests/test_popularity_training.py的7项神经检查尚待服务器执行，覆盖：独立手算损失/解析梯度及系数、错误广播和先验主监督拒绝、新工厂与完整原始观测计数、按ID单次噪声、仅先验且改标签不改预测的评价、MMCas来源指标调用、模型/优化器/RNG磁盘恢复及旧schema拒绝。编码器使用小型诊断Linear，不能称真实GNN、ConCat、粉丝集成已通过。5项配置检查可在本地执行。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s tests -p 'test_popularity_training.py' -v
```

既有xmz_concat环境预期7项全部通过、无skip。也可用`python -B -m unittest discover -s tests -v`执行全套，预期58项全通过。本次回传完整终端结果，不另存辅助脚本或诊断JSON。新测试仅在临时目录写检查点并在结束后清理，不进行完整数据集训练。

目前先验/后验模型及训练入口已连接；旧tools/validate_training.py及旧确定性/分箱验收命令仍按原计划第5—6步清理和替换，本次不要用它们验收新模型，也不沿用历史--eval-samples或分项weight命令。正式真实缓存训练命令与整体结果留待第6步，以免把本次机制检查当作大框架已重新跑通。

## 历史实现与验收（下文保留原记录）

本轮接入真实⑫标签训练，复用已验收①—⑦/⑨—⑫。新增model/objectives.py、training/config.py、training/engine.py、tools/train_trends.py和tools/validate_training.py；原train.py仍为历史MMCas基线，既有模型/ODE/编码器不改。新Twitter全量图缓存尚未生成；以下均使用同源原38条样例及原27/6/5划分，沿用原传导式图设置，仅用于工程闭环，不构成预测效果结论。

2026-10-17小样例服务器验收已通过：用户回传731e4855f14b370b127d2f6c028009020e7da59d、torch 2.7.1+cu128、CPU，两路线各3步真实标签更新和1步续训对照PASS，6条验证只用先验，当时测试未评估。报告outputs/training_validation_z4d0ty8u/report.json；回传保存在training_small_validation_20261017.json。随后完整样例训练也已回传成功，见下节，无需重跑小样例验收。

## 完整样例框架服务器验收已完成

2026-10-17用户回传8392691340ca6f04bda74a7e2bd3a19090bc478d、torch 2.7.1+cu128、CPU。结果目录outputs/framework_c3u63O，两路线先训练1轮且跳过测试，再从各自last.pth恢复到累计2轮，并加载验证集选出的best完成测试。最终均status=COMPLETE、task_training=true、real_target_supervision_performed=true；每轮27条训练/14次更新，验证6条，最终测试5条且posterior_used=false、test_used_for_selection=false。两条路线任务配置及数据指纹一致。

| 路线 | 两轮验证总量log2 MSLE | 最佳轮次（日志从0计数） | 测试总量log2 MSLE | 测试分箱log2 MSE | 测试总量MAE |
|---|---|---|---|---|---|
| deterministic | 1.296606 → 1.356872 | 0 | 0.410297 | 0.894105 | 2.997238 |
| variational | 2.103054 → 1.654001 | 1 | 0.316115 | 0.987585 | 3.297692 |

已对回传JSON自动核查两轮/每轮步数、27/6/5划分、恢复路径、验证最优轮次、数据指纹、有限数值及按权重组合的训练目标。证据保存在training_framework_validation_20261017.json，包含最终报告和两轮日志。按已核对训练入口，完成测试报告前会严格加载best并写test_predictions.json；本次未独立访问服务器checkpoint或读取逐条预测文件，不额外声称已对它们重新执行数值审计。

本次达到“原38条样例上所选路线的大框架跑通”终点：①—⑦ → ⑨/⑩ → ⑪ → ⑫/⑬ → 验证选模 → 测试。按用户约定，下一步讨论代码语义、设计合理性和bug；不自动扩展数据或增加模块。2轮/5条测试不支持预测增益或两路线优劣结论。

待审查现象：变分路线训练平均gaussian_kl由0.321758升至59.516630，第二轮其加权贡献约0.059517；末批裁剪前梯度范数116.151680。默认裁剪阈值为5，日志是裁剪前值，因此超过5不代表裁剪失效；单个末批不能代表整轮梯度。当前没有NaN/Inf或异常中断，不能仅凭这两项判定实现bug。Dataset创建Tensor的性能警告仍存在，属于图缓存加载的性能问题。本次只记录证据，未据测试指标改模型或调参。

## 损失

⑩：L=pop+bin_weight*bins。pop=mean((log2(1+预测总量)-log2(1+真实总量))²)，bins为同样log2空间逐箱MSE，均与参考multitrend_reference.losses表达式AST一致。总量始终取分箱之和，不新增总量回归头；原get_msle不改。新损失要求总量双方[B]，拒绝[B,1]广播；标签保持原始整数计数，验证分箱/总量/累计一致后detach并转换为预测dtype/device。零标签合法。

⑨：在同一次variational_terms返回的prior_path上计算上述pop/bin，再加入gaussian_kl、terminal_alignment、posterior_reconstruction、prior_reconstruction四项。保留先验/后验重参数采样、KL(q||p)、终点对称softmax KL及双轨迹重构；不对只在训练可用的后验输出施加主预测任务损失，不重复编码或另采先验。训练每批各采一条先验/后验路径；评估仅先验，多次采样后取计数空间均值。

| CLI参数 | 默认 | 含义 |
|---|---|---|
| --bin-weight | 1 | 分箱log2 MSE |
| --gaussian-kl-weight | 0.001 | 高斯KL(q||p) |
| --terminal-alignment-weight | 0.001 | 终点隐状态对齐 |
| --posterior-reconstruction-weight | 1 | 后验log累计轨迹重构 |
| --prior-reconstruction-weight | 1 | 先验log累计轨迹重构 |

pop权重固定1。后四项仅用于⑨；所有权重允许有限非负值，0用于显式消融。默认只是工程起点，不是学长指定或调参结论。高斯KL保留按隐维度求和/按批平均的源尺度，重构为按元素平均；训练日志逐项报告未加权值，不能以各权重为1推断尺度平衡。暂不启用ConCat unvalidated_loglik/TPP NLL，不把零占位当真实似然。

## 训练与评价协议

当前任务从⑫sidecar读取To=10800/Tp=86400/K=6及等宽边界。模型和数据使用同一config，标签/粉丝SHA及原global总量继续核对。输入特征按旧验证方式转float32；目标只在损失或单独后验接口进入。ConCat的ActNorm首次统计从TRAIN观测样例初始化，避免首个验证批改变模型，也避免首次B=1的方差问题。

训练为单设备AdamW、固定学习率，默认lr=0.001/weight_decay=1e-6、梯度裁剪5、batch_size=2、epochs=2；全部为样例工程起点。原始batch大小可变，日志按样本数汇总，不丢弃最后B=1批。没有迁入旧test每epoch评估的流程。

每轮只评验证集，用先验总量log2 MSLE选择best和早停（默认patience=10）。评估另报告逐箱log2 MSE、原始总量MAE及pop+bin_weight*bins。⑨后验/变分训练目标不参与验证选模；先验噪声由seed和原始级联ID确定，与标签无关，跨轮复用同一采样以减少选模噪声。固定种子不保证跨硬件/批处理数值逐bit一致。测试集仅在选定best后评估一次，可用--skip-test跳过；禁止据测试结果调参。

## 先运行⑬数值验收

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_training.py \
  --target-cache data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --steps 3 --eval-samples 3 --device cpu
```

这次与之前平方诊断不同：两条路线实际读取真实标签、使用真实任务损失更新。只训练27条中选出的两条不等长样例，交替B=2/B=1；默认3步，再比较一次不中断/重加载的第4步。验收手算loss/解析梯度、参考目标同值、拒绝广播/坏标签、监督不反传入标签、各参数组更新；严格恢复模型+优化器+Python/NumPy/torch/loader RNG后比较续训loss、参数及优化器状态。随后对6条验证样例进行仅先验评估并重复检查、修改验证标签验证预测不变；不评测试集。

输出outputs/training_validation_*/report.json与两路线checkpoint。报告task_training=true、real_target_supervision_performed=true，但full_dataset_training=false、effectiveness_claim=false；真实标签训练检查不等于全量样例训练或模型效果已验证。验收采用默认权重，关闭所有生成项的消融不属于这条参数组更新断言的范围。

## 完整样例训练

### 当前下一步：把样例上的完整框架跑通

以下保留本次已成功运行的服务器命令。执行前⑬真实标签小样例更新已通过：两条路线各训练2条级联，做过3步更新及1步恢复对照。本次使用现有完整27/6/5划分，核查真正的逐epoch训练入口，无需重复小样例检查。

本轮终点是：①—⑦编码和融合 → ⑨/⑩预测 → ⑪输出汇总 → ⑫真实标签 → ⑬反向更新 → 验证集选best → 选定模型的测试输出，整段连续运行成功。每条路线先训练1轮且跳过测试，再从last.pth恢复至累计2轮，最后评估所选best一次。这样同时检查完整CLI的epoch边界恢复；此前小样例恢复对照已检查优化器/RNG数值一致性，本次不重复该对照。

在服务器已有xmz_concat环境中执行以下整段Bash。子shell中的set -e使任意一次失败就停止后续步骤；各次运行创建新目录，不覆盖已有结果。两条路线依次运行，每个子进程限制CPU线程数为1。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git status --short
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD

(
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  mkdir -p outputs
  run_root=$(mktemp -d outputs/framework_XXXXXX)
  printf '本次结果目录：%s\n' "$run_root"
  common_args=(
    --target-cache data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl
    --graph-data mmcas_Twitter
    --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl
    --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl
    --batch-size 2 --eval-samples 4 --device cpu
  )
  for route in deterministic variational; do
    python -u tools/train_trends.py --route "$route" "${common_args[@]}" \
      --epochs 1 --skip-test --output "$run_root/$route"
    python -u tools/train_trends.py --route "$route" "${common_args[@]}" \
      --epochs 2 --resume "$run_root/$route/last.pth"
  done
  printf '四次训练命令执行完成，请核查结果：%s\n' "$run_root"
  for route in deterministic variational; do
    printf '\n%s 最终报告与逐轮日志：\n' "$route"
    cat "$run_root/$route/report.json"
    printf '\n'
    cat "$run_root/$route/history.jsonl"
  done
)
```

回传上述最终报告和逐轮日志；若报错，先回传完整异常及打印的结果目录，不必重新开始整段。报告应显示两路线均COMPLETE、completed_epochs=2、train_cascades=27、valid_cascades=6，test非空且cascades=5；history应各有epoch=0和1两行，每轮optimizer_steps=14（B=2，末批B=1）。best_epoch应对应两轮中最低验证pop，测试不参与选模。还要检查best.pth、last.pth、test_predictions.json存在，预测分箱/总量/累计字段符合既定接口。数值指标是否改善不作为这次工程通过条件。

本段命令现已由用户执行并回传，核查结果见本页服务器验收记录，不必重跑。当前暂停增加模块和扩展数据，先讨论方法假设、损失权重、数据协议、源码适配，以及运行中暴露的bug。当前可称“原38条样例上的所选路线完整框架已跑通”，不能称新Twitter全量训练已完成或模型效果已验证。⑧CasFT未选择，不属于本次闭环终点。

验收通过后可分别训练原27条训练样例。建议先⑩再⑨；初次调试可加--skip-test，仅看训练/验证，配置确定后再做最终测试。以下使用Bash变量减少路径重复，不需要复制或重建数据。

```bash
target_path=data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl
follower_path=data/mmcas_Twitter/follower_to10800_l6_v1.pkl
global_path=/mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/train_trends.py --route deterministic \
  --target-cache "$target_path" --graph-data mmcas_Twitter \
  --follower-cache "$follower_path" --global-cache "$global_path" \
  --epochs 2 --batch-size 2 --eval-samples 4 --device cpu --skip-test

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/train_trends.py --route variational \
  --target-cache "$target_path" --graph-data mmcas_Twitter \
  --follower-cache "$follower_path" --global-cache "$global_path" \
  --epochs 2 --batch-size 2 --eval-samples 4 --device cpu --skip-test
```

新运行默认创建outputs/train_<route>_<随机ID>/，也可--output指定不存在的新目录，禁止覆盖已有目录。保存run_config.json、history.jsonl、best.pth、last.pth、report.json；不跳过测试时另存test_predictions.json。每轮log包含全部任务损失项、验证预测指标和最佳epoch。没有要求少量随机训练步必然降loss；检查通过也不表示有预测增益。

## 断点续训

--resume指向同次运行的last.pth，--epochs表示累计希望训练的轮数。例如原来2轮，改为--epochs 4并提供同一路线/数据参数。必须使用原输出目录（默认从last.pth父目录推断），保持batch/lr/decay/clip/seed/eval采样/权重、route/model/task/data SHA和设备一致；修改实验设置应新建运行。需要同目录best.pth。只支持epoch边界恢复，不声称恢复被中断的批次进度。

checkpoint保存模型、优化器、轮数、best/stale/history、任务与数据指纹、Python/NumPy/torch/loader RNG及使用的CUDA设备RNG；CPU不读取GPU RNG。继续训练时在模型/优化器恢复后恢复随机状态。未启用学习率调度，因此无遗漏的scheduler状态。best/last采用同目录临时文件原子替换，保留选择状态。跨设备续训不视为精确恢复，当前直接拒绝设备变化。

## 本地验证边界

本地31项纯数据/配置测试通过（原27项加4项权重/模型配置检查）。本地缺torch/PyG/torchdiffeq，未执行新增神经数值脚本；loss/真实小样例训练/优化器与RNG恢复的数值通过证据及完整样例训练成功证据均来自用户服务器回传。本地另核查了完整回传JSON的日志一致性。本次只更新文档和证据，无需重复模型测试。原38条只用于管线与拟合检查，不承担论文效果结论。
