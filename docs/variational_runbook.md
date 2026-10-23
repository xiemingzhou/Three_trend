# ⑨VNOIP未来轨迹适配与验收

最新进度（2026-10-23）：七步修订完成。第5步服务器61项回归全部通过；05b89ac第6步真实图缓存整体验收PASS，包括后验主任务训练、先验单次预测、v2恢复及验证选模。第7步归档[最终JSON](scalar_framework_validation_20261023.json)并同步文档。当前流程见[接口约定](requirements_and_interfaces.md)，命令与证据边界见[训练说明](training_runbook.md)。下方均按提交保留当时状态，旧工厂、分箱预测和多采样读出已删除，不能作为当前入口。

## 2026-10-23分阶段修订：第5/7步清理旧预测路径

收到用户服务器回传：提交48f159f2509b838da664e86628942ec1077cc357，tests/test_popularity_training.py的7项全部通过、无skip，耗时6.742秒。包括新工厂与完整观测计数、后验主损失及梯度、单次先验评价、MMCas指标、模型/优化器/RNG恢复和旧schema拒绝。PyG distributed与原utils正则字符串的弃用提示不是本次失败，不修改原始基线源码以消除提示。本次是结构清理，不重复改损失或模型算法。

### 删除、保留与调用关系

| 位置 | 本次处理 | 理由 |
|---|---|---|
| model/future.py | 删除 | 旧确定性K箱未来头及包装模型已不属于组会确定路线 |
| model/prediction.py | 删除 | 预测bins求和和逐段累计的total/cumulative_increment读出已取消 |
| model/variational.py | 保留共用曲线/ODE组件，删除旧VariationalFutureHead、旧包装与工厂 | 删除从To零初值生成未来增量、逆变换/差分、分箱与多样本均值的整条旧路径 |
| model/variational_popularity.py | 直接继承nn.Module，直接构造现有网络，迁入_context/_normal | 解除临时继承，不再构造后覆盖旧网络，也不保留Identity条件再投影占位 |
| tools/validate_deterministic.py、validate_prediction_summary.py、validate_variational.py、validate_training.py | 删除 | 原验收针对已删除的旧头/分箱目标，不能继续用于新版；历史结果保留在Git及原文档 |
| tools/check_local_sources.py | 移除旧头/求和/旧损失的失效断言，核对当前仍保留的来源计算；改为只读 | 不再依赖删除文件，也不再自动覆盖历史manifest或静态结果文件 |

保留的model/variational.py只含positive_integer、truncated_normal_mean、FutureODEFunc、MaskedCurveAttention、CurveEncoder和validate_curve；这些定义与第4步逐项AST一致。源码快照tools/reference_mmcas.py、reference_multitrend.py、reference_vnoip.py及vnoip_source原MLP/TransformerBlock均不修改。原MMCas的train.py和backbone历史forward仍保留为基线，不属于此次删除的确定性未来分箱头。

现在实际依赖为：

```text
training.engine
  → VariationalPopularityModel
    → 原三路编码器产生c
    → VariationalPopularityHead(nn.Module)
      → CurveEncoder / 原MLP先验与后验
      → cumulative_ode.integrate_cumulative_trend + FutureODEFunc
      → 原seq_feature / Predictor → popularity
```

真实未来bin标签、future_increment、future_cumulative及cumulative_log_targets中的真实计数前缀和保留；它们构造后验输入、累计轨迹监督和标量目标，不是被删除的预测分箱求和。K=7及To到Tp的8点网格、先验/后验语义、q采样→p采样→q求解→p求解、主损失/重构/KL权重和归约、单次先验评价均不改变。

### 检查点和数值边界

共用组件及_sample/_solve/readout/forward/predict/variational_terms的AST与48f159f一致；_normal一致，_context只去掉已为Identity的条件调用。构造器直接生成H+C输入的原MLP，不新增网络或约束。参数名与维度保持不变，移除的Identity本就无参数/缓冲区；v2检查点格式不升级，是否严格兼容还由服务器跨版本加载检查确认。

清理旧构造器会移除原先创建后丢弃网络时消耗的随机数，因此同一seed从头初始化的权重不承诺与清理前逐项相同；这是构造顺序变化，不新增概率分布或动力学。比较清理前后计算时应装入同一权重、使用同一输入/噪声，而不是以同一seed重新初始化代替同权重对照。

### 当前证据与服务器验收

本地全套61项：40项通过、21项因缺torch等运行依赖跳过。新增test_popularity_cleanup.py两项纯源码检查通过：保留组件/方法AST对照，删除路径存在性及全model/training/tools/tests的失效导入扫描。只读check_local_sources.py通过：68份Python文件解析；原GraphWave单份Python-2语法例外保留；图编码前缀、ConCat字节、粉丝残差块和VNOIP原始网络/读出来源核对通过。它没有执行神经计算，也没有重写历史manifest/结果。

新增一项神经跨版本检查待服务器执行：从Git读取48f159f的两个旧类定义，只在内存编译，装入同一组v2权重，覆盖C=H和C≠H；逐项对照先验预测、后验输出、两条轨迹、四项损失以及网络和c的梯度。前向要求完全一致，梯度容差1e-10。此测试依赖仓库中仍可读取48f159f；当前服务器已具有该提交，不另存旧源码副本或辅助脚本。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s tests -v
```

预期61项全部通过、无skip。全套检查会同时回归第4步训练及v2断点恢复；只新增的清理检查为3项，其中1项执行神经计算。回传完整终端输出即可，不生成本轮辅助脚本或诊断JSON。完整真实图缓存训练和新集成命令仍留待第6步；此时不声称清理后完整框架已重新跑通。旧文档/manifest中的旧路线叙述保留为历史，第7步统一整理。

## 2026-10-22专项修订：取消c再投影并对齐采样求解顺序

这是原计划第3步之后单独提交的来源对齐修订；第4步的训练工厂、损失、评价与检查点版本切换尚未开始。

### 依据、修改与边界

- 学生上手指南`../多模态级联与三类趋势建模_学生上手指南.md`第6.3节、329—333行定义了拼接或门控产生c，没有明确要求对已经融合的c再做一次线性投影。本次依用户确认，取消新版`VariationalPopularityHead`中的这层可学习投影；融合内部的各分支投影不在此次修改范围。
- 先验输入为`[观测曲线编码,c]`，后验输入为`[观测+真实未来曲线编码,c]`。为复用当前父类的_context方法，condition_project临时保留为无参数的Identity，不再变换c，state_dict中没有condition_project权重。旧head原实现没有修改，临时继承关系仍在原计划第5步整理。
- 默认曲线编码H=64、c为64维，两个分布MLP仍是原来源结构的128→128→128→128，激活不变；减少一层Linear(64,64)，即4,160个可学习参数。现有配置允许c宽度C与H不同，这时仅将分布MLP输入宽度设为H+C，隐藏/输出仍为2H，直接拼接c，不补另一层投影。最终popularity预测器仍读取原c与趋势特征。
- 原源码快照`tools/reference_vnoip.py`199—211行明确先后验rsample，再先验rsample，然后后验ODE、先验ODE。新版将采样与求解拆开，按**q采样→p采样→q求解→p求解**执行。预测入口仍为单次先验采样、单次求解。原来p先于q会改变同一随机种子下噪声分配给哪个分布；本次对齐调用顺序，不宣称两个不同结构模型的输出会完全相同。
- 此次仅修改新版head、对应测试和本笔记，不修改GNN、ConCat、粉丝、融合、累计ODE核心、标签、损失或训练入口。

### 检查与回传状态

收到第3步提交`87f654f1fda763d3aca45b2d7ebcd6fe1b1ffddf`的用户服务器回传：`test_variational_popularity.py`原8项全部通过、无skip，耗时4.303秒。该结果属于专项修订之前；不当作此次修改后的执行结果。

本次本地全套测试共50项：37项通过、13项因缺torch等运行依赖跳过。来源Predictor/seq_feature的AST对照仍通过。新增两个神经测试：

1. 记录真实先验、后验MLP输入，分别核对编码部分和原样c；覆盖C=H和C≠H，检查无再投影参数、默认分布MLP宽度。
2. 记录真实采样和求解的先后关系，并从相同随机数状态独立执行原顺序的两次Normal.rsample，核对q、p各自收到的初态。

本次神经前向、反向及新增检查仍待服务器执行。已有7项神经回归检查保留，不将来源AST检查替代数值和梯度执行。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s tests -p 'test_variational_popularity.py' -v
```

在既有xmz_concat环境运行，预期10项全部通过、无skip。回传完整终端输出即可，不新增辅助脚本或结果JSON。新版head不再包含旧投影参数，专项修订前的新版head state_dict不能直接strict加载；此前本来就未承诺恢复旧任务检查点。训练入口在第4步切换前仍使用旧实现。

## 2026-10-22分阶段修订：第3/7步后验训练与先验标量预测

新增`model/variational_popularity.py`，接通上一提交的累计趋势核心。当前可直接构造`VariationalPopularityHead`或`build_variational_popularity_model`检查新版模型；现有训练工厂及损失仍未切换，第4步才更新训练评价。这不是新的长期路线开关；旧分箱路径在第5步清理。GNN、ConCat、粉丝、融合及原ODE动力学保持不变。

### 新模型接口与来源

- `Predictor`复用原VNOIP的三层线性结构、第一层ReLU及末端Softplus，仅输入宽度改为`condition_hidden + K + 1`。`seq_feature`复用原三层结构。默认c为64维、K=7时，趋势为8维，先经8→16→16→8，再与c拼成72维，预测器72→144→72→1。输出原计数尺度`popularity[B]`，不取整、不逆对数，也不返回旧bins/total/cumulative_increment。
- `head.predict(condition, observed_curve, observed_valid, noise=None)`仅执行先验，train/eval模式都不调用后验；每次只解一条先验轨迹。显式噪声为[B,H]，不保留多采样轴或num_samples参数。eval关闭dropout，但不指定噪声时仍正常采样。
- `head.variational_terms(..., target_bins, observed_reposts=..., prior_noise=None, posterior_noise=None)`用于训练：从原始观测数量与未来箱计数构造累计目标，核对To数量与观测曲线一致；后验未来点直接使用该目标的未来部分，与观测曲线按实际长度拼接，To不重复。两条轨迹使用同一ODE；顶部`popularity`明确读取**后验**趋势并与同一个c拼接。还返回未加权的四个辅助项，权重与主损失组合留待第4步。
- 包装模型在训练时将observed_reposts作为单独已观测计数参数传给head；预测入口没有未来目标参数，编码入口拒绝全部未来标签字段。legacy backbone需要的cascade_label_data仅注入None占位，不接收真实标签。

来源对应原`spatiotemporal_neural.py`：Predictor类、103—110行seq_feature、233行训练后验读出、265行测试先验读出。本项目以融合c替代原观测首末状态，属于明确的输入适配。分布/曲线编码复用现有实现；本阶段暂通过继承旧head复用构造器、_context和_normal，生成、训练、预测方法全部覆写，不调用旧分箱读出。第5步清理旧路径时一并整理这项依赖，不另加编码器或动力学网络。

### 已有回传与本次检查范围

第2步收到用户服务器终端回传：`test_cumulative_ode.py`8项全部通过、无skip，耗时4.057秒；可解ODE及adjoint梯度、原正速率动力学、累计目标均通过。PyG distributed弃用提示不影响结果。该证据属于累计核心，不代替本次新读出检查。

本次本地全套测试共48项，37项通过、11项因缺神经运行依赖跳过。其中新增的纯AST检查确认Predictor线性层/激活及seq_feature构造与仓库原VNOIP快照一致，super调用的语法差异除外。未声称执行过本次神经前向或反向。

新增服务器检查放在`tests/test_variational_popularity.py`，共8项：原预测器同权重数值对照与72维输入、预测仅先验且只求解一次、后验曲线拼接及累计目标、改变未来目标不改变先验但改变后验、标量主损失经后验到ODE/诊断编码器的梯度且不进入先验分布头或标签、padding/B=1/严格state_dict重载、错误标签与噪声拒绝，以及来源AST核对。目标响应使用明确的曲线摘要夹具隔离数据依赖；梯度包装使用小型诊断编码器，不冒充真实GNN集成或真实任务训练。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s tests -p 'test_variational_popularity.py' -v
```

预期8项全部通过、无skip。回传完整终端结果；本命令不创建辅助脚本或额外结果文件。训练入口尚未切换，暂不运行旧train_trends命令来验收新版标量模型。

## 2026-10-22分阶段修订：第2/7步累计趋势核心

本节为当前迁移状态；下方旧K=6、未来新增量和分箱输出说明是历史实现记录，不能作为新方案的验收结论。

第1步已将标签默认网格改为K=7。本次新增`model/cumulative_ode.py`，供后续标量读出使用；现有`model/variational.py`、模型工厂、训练入口及损失均未切换。临时并存是为了按提交分阶段验证，第4步完成入口切换、第5步清理旧路径；不新增用户可选的双后端配置。GNN、ConCat、粉丝TCN和融合算法不变。

### 此提交的计算接口

- `data_processing.future_labels.cumulative_time_grid(future_edges, observation_fraction)`：把已有sidecar的未来tau右边界转换成原VNOIP的`t/Tp`求解时间，返回`[0, To/Tp, ...future times..., 1]`。K=7、To=3小时、Tp=24小时时，对应0、3、6、9、12、15、18、21、24小时。末点是1，只出现一次。
- `integrate_cumulative_trend(ode_func, initial_latent, ...)`：接收已经采样的初态[B,H]，以累计数量状态0从根帖时间0积分。调用已有`FutureODEFunc`作为共享动力学，不新增网络或改变速率公式。返回`log_cumulative[B,8]`和`latent_trajectory[B,8,H]`，只保留To至Tp的8点；不返回根帖初始点，不逆变换、差分或汇总成预测分箱。
- `cumulative_log_targets(observed_reposts, future_bin_counts, reference=...)`：从真实观测计数[B]和未来箱计数[B,7]构造`log2(1+全程累计数量)[B,8]`。To点保留观测基数，后续为观测基数加未来前缀和。使用原始计数，避免从观测log曲线逆变换恢复整数；标签detach后转换至reference的dtype/device。

例如观测10次、未来七箱[2,0,3,1,0,2,1]，重构计数目标为[10,12,12,15,16,16,18,19]，再取log2(1+count)。这是训练目标准备，不是被删除的预测求和/累计读出。

时间构造来源：原`VNOIP-main/VNOIP-main/model/utils/utils.py::get_t0_t1`；数量初态及轨迹截取来源：原`model/spatiotemporal_neural.py`约202—231行。本项目保留已确定的转发数量口径：根帖不计转发。原网络及此前尾部稳定计算、导数形状修复未修改。后验编码与主任务读出会在后续提交接线，本次没有声称已恢复整套VNOIP。

### 检查状态与服务器命令

本地`python -B -m unittest discover -s tests -v`：共40项，36项通过、4项因缺torch/torchdiffeq等运行依赖跳过。新增4项纯数据检查覆盖字面网格、K=1、不等宽网格、非法边界和时间精度塌缩。仅提取原`get_t0_t1`函数，在内存中执行其原始时间算术，K=1/6/7与新网格在1e-15内一致；这里只把tensor包装替换为列表，不冒充ODE或PyTorch执行。3份相关Python源码AST解析通过。

待服务器执行的4项神经检查已经放在`tests/test_cumulative_ode.py`：原始累计目标及标签detach、非法计数拒绝、B=1/2可解线性ODE及adjoint解析梯度、已有正速率动力学的半正态常速率对照。它们只验证累计核心，不读取真实图、不训练任务、不更新优化器。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -B -m unittest discover -s tests -p 'test_cumulative_ode.py' -v
```

服务器预期为8项全部通过、无skip；若显示skip，则神经检查尚未执行，不算完成验收。本命令不另生成辅助脚本或结果文件。回传完整终端输出即可；在收到实际执行结果前，只记录“神经检查待执行”。本次不运行下方旧版`validate_variational.py`来替代新累计核心检查。

## 历史实现与验收（下文保留原记录）

后续⑪接口更新：先验预测及内部先验/后验path新增total/cumulative_increment，同次采样还返回sample_total/sample_cumulative_increment；原分箱和ODE计算不变，state_dict结构不变。以下“⑪未实施”是⑨阶段历史范围，当前验收见prediction_summary_runbook.md。⑫真实标签已验收，真实任务训练仍未开始。

本轮实现⑨模块及与①—⑦的接入，保留⑩作为并列基线。没有构造⑫真实未来标签、没有实现⑬任务训练、没有新增⑪总量接口。variational_terms仅暴露⑨必要的分项损失，用合成标签检查后验机制和梯度，不表示真实预测任务已训练。train.py仍是历史MMCas基线。

2026-10-16服务器验收：用户回传dbb8bd430595a2f384a24d41ae687564ce3f8b53、torch 2.7.1+cu128、CPU，组件及真实图集成PASS；同源图对齐27条，神经检查2条。报告outputs/variational_validation_rdexmc1s/report.json。后验使用合成标签，real_future_labels=false、task_training=false。K=6/Tp=86400/等宽网格仍仅作验收配置。此次仅记录结果，无需重跑。

## 接口与数据流

```python
from model.variational import build_variational_model
from model.utils.observed_curve import collate_observed_curves

# 以下均为验收示例，不是正式未来任务配置。
model = build_variational_model(
    future_bins=6, future_edges=[i / 6 for i in range(1, 7)],
    observation_seconds=10800, prediction_seconds=86400)
curve, valid = collate_observed_curves(follower_rows, 10800)
model.eval()
out = model.predict(**observed_batch, observed_curve=curve,
                    observed_valid=valid, num_samples=4)
# bins[B,K]: 原始计数空间中的样本均值
# samples_bins[M,B,K]: 每条采样轨迹的非负分箱增量
```

K、future_edges、Tp必须显式提供。future_edges为未来tau右边界，严格递增、第一项>0、最后一项=1；也支持不等宽未来箱。时间截止Tp相对根帖，必须Tp>To。粉丝L、未来K不要求相等。示例K=6/Tp=86400/等宽划分仅作验收，不视为正式任务设置。

观测曲线observed_curve float[B,S,2]为(log2(1+观测累计转发数), t/To)，observed_valid bool[B,S]为非空前缀mask。起点(0,0)，必须有To终点；同时间多事件允许。取同源sidecar的完整observed_positions_seconds，按时间排序，根帖作为起点但不计转发；重复用户按事件计数，不读取未来事件或属性，不用被max_seq截断的图mask计算完整数量。传入外部曲线时，调用方负责同源/同To，工具本身不能由曲线值证明数据来源。

先验由观测数量曲线编码与当前融合条件c生成；后验仅在variational_terms中由观测+未来累计总转发曲线及c生成。编码时间统一为t/Tp。保留源MLP、聚合token和多头注意力结构，新增有效键mask适配；当前c取代源空间聚合表示，不迁入原VNOIP双向时间编码器，不替换ConCat。

ODE独立使用tau=(t-To)/(Tp-To)，初值r(0)=0，r=log2(1+未来累计新增转发数)。生成隐状态与r，经C=expm1(r*ln2)逆变换、相邻边界差分得到bins。返回sample_log_cumulative[M,B,K+1]、sample_trajectory_counts[M,B,K+1]、sample_latent_trajectory[M,B,K+1,H]供诊断，首点对应To；不把内部轨迹诊断当作⑪最终累计输出接口。输出是非负实数，不四舍五入。数值溢出或明显下降报错，至多1e-6的负log差值视为求解器舍入并截到0。实际数据分布下的尺度和容差仍需真实训练评估。

## 训练与预测分离

forward/predict在train()/eval()下均只使用先验；eval关闭dropout但仍随机采样。num_samples默认1；验证可传noise[M,B,H]固定标准正态噪声。模型不持久化采样随机状态，重加载逐元素比较必须固定noise并使用eval。

预测入口拒绝target_bins/future_bin_counts/seq/cum_seq/label，旧cascade_label_data显式丢弃。variational_terms单独接收原始非负整数计数target_bins float[B,K]并detach；返回未加权loss_terms：gaussian_kl、terminal_alignment、posterior_reconstruction、prior_reconstruction。前两项分别为KL(q||p)和终点隐状态softmax的对称KL；不是固定教师蒸馏。后两项与一致的log2(1+未来累计增量)监督比较。⑬再决定任务损失组合/权重，未启用ConCat似然。

## 来源与修正

源文件VNOIP-main/VNOIP-main/model/spatiotemporal_neural.py，原始MLP/TransformerBlock按字节保留在model/vnoip_source。源ODE网络结构保留；修正dy[B]与y0[B,1]不匹配。截断正态均值改为稳定计算：中间区域erfcx，尾部32层连分式计算Mills比的超额，避免源phi/(1-Phi+1e-6)在负mu尾部返回负增长。不会把Softplus偷偷替换成同一算法。

本支路是适配版本：改变观测表示、根帖计数、完整观测、未来积分窗口和累计量定义；不声称原VNOIP全模型结果复现。原collate的cum_seq错取和不一致变换不迁入。详细SHA与适配边界见migration_manifest.md。

## 服务器运行

复用现有xmz_concat和同源原MMCas样例，不重建图缓存，不重复原训练。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_variational.py \
  --future-bins 6 \
  --prediction-seconds 86400 \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --device cpu
```

只检查生成组件时省略graph-data/follower-cache/global-cache三个参数；组件PASS不等于真实图集成PASS。GPU需先取得服务器资源，再用--device cuda:0。

检查：源同权重ODE网络及未加mask注意力对照；独立数值积分核对截断正态尾部；B=1/批次、K=1/6与不等宽箱；padding不影响输出；先验预测不执行后验；合成目标只影响后验；手算高斯KL；零初值、逆变换与差分一致；adjoint反向/参数更新；固定噪声磁盘重加载。可选真实图检查B=1/两条不等长样例、粉丝影响先验与输出、上游编码不变及梯度传回三路。

输出outputs/variational_validation_*/report.json、head.pth以及集成时model.pth。真实图样例上只验证先验接入；后验监督测试使用合成计数，报告明确real_future_labels=false、task_training=false。回传commit、命令和完整输出。

本地验证状态：语法/来源检查通过，原有10项粉丝数据测试通过。本地没有torch/torchdiffeq，未执行上述神经数值脚本；神经数值通过证据来自用户回传的服务器PASS，详见progress_and_validation.md。
