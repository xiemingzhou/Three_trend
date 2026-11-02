# 已确认范围与接口

2026-11-02更新：新增`attribute_graph_direction`配置，新训练默认`bidirectional`，历史缺字段检查点按`outward`解释。仅一级帖内属性星形图补反向边，三路编码与粉丝接口、二级级联图保持原样；此前“属性图方向未修复”的记录属于历史阶段。详见[双向属性图说明](bidirectional_attribute_graph.md)。

## 当前约定：标量popularity（2026-10-23）

本节是当前接口依据，下方2026-10-16等阶段内容只用于追溯。最新组会与用户确认优先于旧指南；本次没有改写学长指南。当前实现源码为`05b89ac`，真实缓存证据见[单份服务器回传](scalar_framework_validation_20261023.json)。

### 数据到预测的实际调用地图

```text
tools/train_trends.py::main
  → CascadeData → FollowerCascadeData → FutureTargetData → future_collate_fn
  → training.engine.build_model → build_variational_popularity_model
  → train_step → train_forward → prepare_inputs
    → ThreeTrendEncoder → MMCas.encode_observed
      → encode_graph → graph_z / spatial_events
      → ConCat.logprob → h_obs / interval_integrals
    → ThreeTrendFusion(g, h_obs, interval_integrals, FollowerTCN(...)) → c
    → VariationalPopularityHead.variational_terms
      → CurveEncoder(观测) + c → prior_distribution → p
      → CurveEncoder(观测+真实未来) + c → post_distribution → q
      → q采样 → p采样 → q求解 → p求解
      → q的log趋势 → seq_feature；与c拼接 → Predictor → popularity[B]
    → task_objective → backward → 梯度裁剪 → AdamW.step
  → evaluate → prepare_inputs → model.predict（仅p，单次采样）
    → 预测完成后取targets计算指标 → 验证选best → 选模后最终测试
```

### 接口、时间与计数

| 对象 | 形状/语义 | 实现依据 |
|---|---|---|
| model_inputs | 只含观测字段；排除cascade_label_data及targets | training/engine.py::prepare_inputs；model/utils/future_data.py |
| graph_z / spatial_events | 默认[B,40] / [B,N,100]；图mask只标有效事件节点 | model/spatiotemporal.py::encode_graph |
| c | 默认[B,64]，三路融合后直接参与分布及标量读出，不再二次学习投影 | model/trends.py；model/variational_popularity.py::_context/readout |
| observed_curve | [B,Nobs,2]，通道为log2(1+累计转发数)、t/To；prefix mask控制padding | model/utils/observed_curve.py；validate_curve |
| future_bin_counts | 原始非负整数[B,7]，只通过训练专用后验/重构接口传入 | data_processing/future_labels.py；variational_terms |
| observed_reposts | 完整t<=To转发数[B]，不含根帖，不以图max_seq长度代替 | training/engine.py::prepare_inputs |
| target_log_cumulative | [B,8]，To时完整观测数量及七个未来端点的完整累计数量，经log2(1+N)变换 | model/cumulative_ode.py::cumulative_log_targets |
| ODE log_cumulative | [B,8]；与上述全程累计目标同尺度；作为趋势特征及重构量 | integrate_cumulative_trend |
| popularity | [B]非负实数，由Predictor直接输出；标签future_increment为(To,Tp]原始整数转发数 | readout；model/objectives.py |

To=10800秒，Tp=86400秒（相对根帖），K=7，完整未来边界为`[10800,21600,32400,43200,54000,64800,75600,86400]`。t=To属观测，未来箱为(left,right]，内部边界归前箱。根帖不计转发数，重复用户按不同事件计入，重复事件ID报错。标签使用完整记录，图max_seq截断不截断标签或观测数量曲线。

粉丝L=6、每箱1800秒；根帖作者粉丝数计首箱，重复用户按事件计入。三个特征为log1p(已知粉丝数和)、log1p(事件数)、已知属性比例；真实空箱与padding不同，全部属性缺失使用已学习缺失向量。数据集属性时间未记录，不声称这些是用户历史涨粉记录。

### 曲线、先验/后验与读出

`_context`将观测时间t/To乘To/Tp，统一成t/Tp；数量仍为全程累计转发量。后验把七个真实未来端点接在每条有效观测曲线末尾；`observed_reposts + future_bin_counts.cumsum`用于构造完整累计目标，标签detach。这一真实标签累计不是被删除的预测区间求和输出。

ODE从根帖时间0、数量0积分，时间网格为`[0,To/Tp,...未来七个端点/Tp]`。预测器和重构读取To至Tp八点，丢弃初始0点；不逆log后差分，不从预测bins求总量或累计。先验只编码观测，后验编码观测与真实未来，两者共同读取c；共享CurveEncoder和ODE参数，分布MLP分开。参数标准差保持原来源的`0.1+0.9*sigmoid`。

默认seq_feature为8→16→16→8，中间两处ReLU；趋势特征与c64拼成72维，Predictor为72→144→72→1，第一层后ReLU，输出Softplus。参考原VNOIP网络的计算，输入观测条件改为本项目c。训练主任务读q生成趋势，预测无论train/eval模式均只读p；评价每个rawID固定一个噪声样本，不做多采样均值。

### 损失、指标和持久化

```text
L = mean((log2(1+popularity_q)-log2(1+y_future))²)
    + 0.5 × (reconstruction_q + reconstruction_p)
    + 0.4 × (KL(q||p) + terminal_alignment)
```

两条重构分别对[B,8]取mean，再相加乘0.5，不额外除2。高斯KL按隐维求和再除B；终态隐向量softmax对称KL除2B。标签不反传，不增加先验popularity主损失、预测分箱损失或ConCat事件似然。ConCat既有0.1能量正则继续通过自定义backward影响更新，它没有另加到日志打印的objective标量中。

验证按未舍入的先验单次pop MSLE选best，测试在选模后执行一次。MMCas六项指标直接调用model/utils/utils.py；另外保留原始MAE及未舍入MSLE。get_smape与Metric.smape公式不同，分别报告，不能只看同名。未定义相关性/R²输出null。此次仅接通口径，没有完成公平的MMCas效果对照。

v2检查点schema为trend_popularity_training_v2，含模型、优化器及随机状态；恢复要求同设备、数据、模型和训练配置，按epoch边界恢复，v1明确拒绝。正式训练保存best/last；validate_framework在临时目录验证后删除权重，只保留一个报告JSON和输入sidecar。

### 退出当前实现的部分

旧确定性未来头、旧VariationalFutureHead、预测逆变换/差分与bins/total/cumulative_increment汇总、计数空间多采样均值，以及相应四个旧验收入口已删除。原MMCas train.py和历史forward保留为来源基线。旧结果只能证明对应版本，不自动验收新版。

## 历史记录（以下按原阶段保留）

## 当前⑬实施范围（2026-10-16）

用户授权实施⑬。新独立训练入口复用已验收模型与⑫真实标签；原train.py/编码器/ConCat/TCN/未来生成器不改。model/objectives.py从参考提取pop/bins两项log2(1+计数)MSE并验证[B,K]/[B]/[B,K]形状及计数一致，监督detach。⑩损失pop+bin_weight*bins；⑨同次先验路径承担pop/bin监督，加现有Gaussian KL、终点对齐、后验/先验轨迹重构。ConCat似然不启用。

默认权重bin=1、KL=.001、alignment=.001、posterior/prior reconstruction=1均为可配置工程起点，不标为学长指定或调参结果。训练每批一对先验/后验采样；验证/测试只predict，用ID种子固定先验噪声、计数空间均值，标签仅计算评价指标。继承ActNorm仅在TRAIN观测初始化。保留原划分和传导式图设置，不重新混拼新Twitter数据。

tools/train_trends.py单设备AdamW、裁剪、逐轮训练/验证、验证总量log2 MSLE选模/早停、选定best后评一次测试（可skip）。保存模型/优化器、任务和数据指纹、epoch/selection/history及Python/NumPy/torch/loader/实际CUDA设备RNG，支持同配置同设备epoch边界续训。用户2026-10-17回传731e485服务器CPU两路线PASS：各2条真实训练样例、3步更新+1步续训对照，图/粉丝/ConCat及各自未来头均更新，6条验证仅先验、标签扰动不影响预测。小样例监督闭环已验收；完整27条逐epoch训练入口及完整epoch续训流程尚未运行，测试未评估，无效果结论。本地31项纯数据/配置测试通过，详见training_runbook.md。以下历史“⑬未实现”由本节替代。

## 当前⑪实施范围（2026-10-16）

用户确认先简述下一步后开始移植，按前述建议实施⑪，⑬不接入。共享summarize_bins提取参考sum/cumsum，保持bins、梯度、dtype/device，无新参数或buffer。⑨⑩模型新增total[B]和cumulative_increment[B,K]；未来累计从To开始，不含观测基数、不额外逆log、不四舍五入。⑩独立head仍返回原tensor。

⑨保留原采样分箱，另返回sample_total[M,B]和sample_cumulative_increment[M,B,K]；点预测基于原始计数空间样本均值，同一次采样产生所有汇总字段。内部prior_path/posterior_path也包含total/cumulative_increment，原K+1轨迹诊断不变。⑨先验/后验/ODE计算和损失分项不变。旧state_dict结构不变，重加载验证固定noise。

本轮时间任务来自已验收⑫标签config（To=10800/Tp=86400/K=6等宽、边界归前），不新建时间配置。旧⑨⑩验收脚本的“总量字段不存在”断言改为一致性检查；⑫脚本用prediction_summary_checked=false明确只验证数据、不检查预测汇总。以下历史“⑪未实现”状态由本节替代。用户已回传63c84aa服务器CPU两路线PASS，3次先验采样、汇总/梯度更新/磁盘重加载通过；历史checkpoint未提供。详见prediction_summary_runbook.md；未接任务损失或真实标签训练。

## 当前⑫实施范围与时间任务确认（2026-10-16）

用户确认当前To=10800、Tp暂按86400、K=6等宽未来箱、边界归前箱，授权先完成⑫。完整边界[10800,23400,36000,48600,61200,73800,86400]秒，每箱3.5小时；t=To仍属观测，t=Tp计末箱。此次确认替代以下历史“时间任务仅验收/未确定”状态，用于当前标签构建；不改变以往验收的性质。参数仍可显式调整，改变时生成新sidecar并核对模型网格。

data_processing/future_labels.py独立构建raw-ID标签，源窗口语义沿用MMCas.gen_emb；完整事件、排除根帖、重复用户按事件计数，重复事件ID报错。future_bin_counts/future_increment/future_cumulative保存原始整数；source SHA/bytes、config/hash和采集完备性未确认的限制一并保存。工具拒绝覆盖已有输出，可核对原global映射所有ID/划分/旧总量。

FutureTargetData包装同源FollowerCascadeData，核对原始SHA、To、级联/根作者、完整观测数及旧未来总量，不重新划分、不按行拼接。future_collate_fn将int64目标单独放在targets（[B,K]/[B]/[B,K]），从model_inputs移除legacy标签；不新增预测字段或训练行为。expected_config必填，必须与任务一致。真实标签虽可用于后续⑨后验，本轮不运行真实后验训练。

本地27项纯数据测试通过；原38条真实事件独立重数通过，未来602次、观测250次转发。用户已回传145322b服务器PASS：全部38条旧总量一致，图/粉丝/目标按原train/valid/test的27/6/5条全部对齐，torch collate形状及目标隔离通过。未来转发各划分465/92/45。见future_labels_runbook.md；⑪⑬未实施，未执行模型前向或任务训练。

## 当前⑨实施范围（2026-10-16）

用户确认保留①—⑦/⑩，新增VNOIP先验/后验及未来ODE分箱支路。model/variational.py和model/utils/observed_curve.py新增；现有上半部分及⑩文件不变。build_variational_model要求future_bins、future_edges(tau右边界)与prediction_seconds显式配置，observation_seconds默认10800。验证K=6、Tp=86400及等宽网格仅为工程配置，正式任务尚未冻结。

观测curve[B,S,2]=(log2(1+完整观测累计转发数),t/To)，valid bool[B,S]非空前缀，根帖作起点不计转发，保留To终点。由已对齐sidecar读取完整事件时间，不取截断图mask。先验由数量曲线与当前三路c构建；后验单独入口读取target_bins原始非负整数计数，编码观测+真实未来累计总计数，时间t/Tp。ODE从To出发，在tau=(t-To)/(Tp-To)上积分r=log2(1+未来累计新增)，初值0，逆变换/差分得到非负bins[B,K]。

预测默认1次随机采样，可配置num_samples=M，bins为计数空间采样均值；额外samples_bins[M,B,K]及带K+1端点的sample_log_cumulative/sample_trajectory_counts/sample_latent_trajectory作诊断。fixed noise[M,B,H]只为可复现验证等显式用途。eval不取消采样。forward/predict始终只使用先验，拒绝未来目标键，legacy标签丢弃。

variational_terms暴露gaussian_kl、terminal_alignment、posterior_reconstruction、prior_reconstruction四个未加权源机制项；仅合成标签验证后验及反向，不接⑬完整任务损失、真实⑫标签或⑪总量。未引入旧VNOIP时间编码器和单独总量回归头，未启用ConCat似然。源截断正态均值数值尾部和ODE导数形状修正，attention有效键mask适配，详见migration_manifest.md。以下历史“生成路线未实施”由本节替代；用户已回传dbb8bd4服务器CPU组件及真实图集成PASS，对齐27条、神经检查2条，真实未来标签及任务训练仍未进行。

## 当前⑩实施范围（2026-10-16）

用户要求先完成⑩；确认K保持必填配置，验证暂用6，不固定正式未来任务划分。model/future.py独立DeterministicFutureHead以condition[B,H]输出bins[B,K]，Linear/GELU/Linear/Softplus计算与参考一致。build_deterministic_model(future_bins=K)默认接三路固定ConCat编码器，predict无需目标；legacy cascade_label_data显式丢弃，future目标键拒绝。新增输出为非负实数bins，不含total/cumulative_increment；未来箱边界/标签/任务损失未定义，train.py不变。K与粉丝L独立。用户已回传服务器数值PASS（ea2421f，真实图2条不等长样例），本地来源检查也通过；命令见deterministic_runbook.md。以下历史“未来头未实现”由本节替代，其余未完成范围保留。

2026-10-16①—⑦验收状态：用户回传⑤—⑦对应的粉丝组件和原真实图三路集成PASS（源码03926d9/002f619）；27条原训练缓存对齐、2条不等长样例前向/反向/磁盘重加载通过。①—⑦工程路径已贯通；任务损失尚未接入，详见progress_and_validation.md。

## 当前实施范围（2026-10-16，⑤⑥⑦已授权）

用户授权移植粉丝数据分箱、TCN和粉丝对应⑦；以当前Twitter数据为主。实现默认值：To=10800、L=6（可配置建议值）、完整观测事件、边界归前箱、根帖进入首箱、重复用户按事件累计。已知粉丝数求和，缺用户或无效计数另计缺失；3通道固定为log1p(已知粉丝和)、log1p(事件数)、属性已知比例。空箱比例1，属性全缺比例0，真实零粉丝仍已知。整体全缺返回学习缺失向量，不伪造历史。

接口：fans_x float32[B,L,3]；fans_valid bool[B,L]为真实时间箱/尾部padding，空箱及缺属性箱均True；fans_observed bool[B]表示全序列有至少一条有效用户属性；z_f float[B,H]。元数据保留known_follower_sums/event_counts/known_counts/bin_complete。三路输出gate_weights[B,3]、condition[B,H]，两路消融仍提供。ConCat固定，未来头/损失未实施。新三通道是本轮工程选择，不声称学长逐项指定。

粉丝sidecar按原始级联推文ID保存。FollowerCascadeData通过原同次global_10800.pkl映射到图缓存内部ID，检查split、原标签与观测图时间前缀；缺匹配报错，无按行拼接/换数据集回退。新Twitter先独立验证粉丝分支；原38样例的三路接入使用它自己的raw属性文件，分别报告，不能当成新大数据完整模型验收。命令见follower_runbook.md。以下历史“未授权/待定”说明由本节本轮实施约定替代。

## 粉丝趋势定义更正（2026-10-15，用户采纳学长回复）

follower trend是观测时间分箱内各传播事件对应用户的粉丝数总和序列；不再采用同一根作者涨粉历史定义。以现有Twitter版本数据为主，暂不追查历史原始记录。new_preprocess2.py与dataset.py已读：用户属性为[(verified, followers_count, friends_count), 内部编号]，内部编号不是时间。给定事件用户ID、相对时间和粉丝属性即可按规则构造该分支，不需要作者多次快照。

按事件计权：S_l=Σ_{i:t_i∈I_l}F(u_i)。截图明确各箱内求和，未要求跨箱前缀累加，也不表示去重受众。2026-10-16回复确认重复用户按事件累计，根帖作者粉丝数进入第一箱；内部边界允许归前或后，但必须统一，本项目选择边界归前箱。尚待确认L、完整观测与max_seq截断关系、属性缺失、变换和通道。旧fans_x[B,L,5]及快照fans_valid语义撤销；新接口暂记[B,L,C_f]，C_f及mask待冻结。TCN的因果卷积可复用，但原前三通道清洗/末次有效快照读出不可不经语义适配直接沿用。

例如仅列转发贡献，分3箱得到[300,50,0]，不是[300,350,350]；实际粉丝输入还须将根帖作者粉丝值加入第一箱。同一用户多个事件按各事件累计。用户属性获取时间未知继续记录为数据协议限制，不把历史快照采集设为当前前置条件。

## 2026-10-16 聚合规则确认

用户回传原话：“前面和后面都可以，就是统一就行了。然后的话，重复用户的粉丝数累计，然后跟帖的用户是粉丝数是算在第一次切片里面。”结合前述根帖是否计入的问题，最后一句按根帖作者解释。

边界工程选择：I_1=[0,a_1]，I_l=(a_{l-1},a_l] (l>1)，a_L=To。内部边界归前箱，根帖t=0归第一箱，t=To归末箱。重复用户不做用户去重：同箱多个不同事件重复加，跨箱分别加；这是箱内和，不转成跨箱cumsum。原未来转发标签仍排除根帖，两个统计对象分开。

真实样本1537057226770481152：7次观测转发粉丝总和2217，根帖作者粉丝694040。沿用演示用6个30分钟箱时，含根帖序列为[694993,0,122,488,654,0]，总和696257。该回复没有单独明确箱数，6箱保留为示例/建议，不标为学长指定值。尚未运行粉丝分支。

本次仅确认语义和修正文档；粉丝分支实现范围尚未新增授权，当前已实现代码仍为①②③④及两路⑦。

2026-10-15：用户更正范围，授权①②③④及两路⑦，接入ConCat；此前只复用原时间模块的确认被替代。粉丝和未来头暂不接入。代码经 GitHub 同步，由用户在服务器运行并回传结果。

本轮实现选择（待服务器核对）：graph_z 取 cg_back 后的第二级级联节点表示，按 mask 做平均，包含根帖；默认 hidden=64，为显式可配置工程参数。节点数为零直接报错。保留原属性图边方向、跨划分全局图、特征偏移、事件截断与图片处理；未修正算法疑点。

| 输出 | 语义与形状 |
|---|---|
| graph_z | 有效级联节点平均，[B,x_dim] |
| spatial_events | 原事件表示，[B,N,2*x_dim+2*y_dim] |
| node_mask | 原节点有效性转 bool，[B,N] |
| h_obs | 原时间模块观测终点状态，[B,H] |
| interval_integrals | 原 Lambda 增加最后一维，[B,1]，不是计数 |
| condition | 两路投影、门控加权和，[B,hidden] |
| gate_weights | 图／观测两路权重，[B,2] |

浮点输出沿用模型 dtype/device；mask 为 bool。缓存时间是根帖相对秒数除以 To，默认 To=10800，积分起终点 0/1。节点顺序和 ID 沿用 Dataset/collate。原 forward 接口仍接收标签，但编码实现不读取其值。根帖保留作观测节点；第三返回值仍是零占位，不作为真实似然。

两路融合是参考三路融合的算法变体：保留图投影、状态与 log1p(积分) 投影；门控从 3 路改为 2 路，删除粉丝及未来计算。无新增 embedding。K、未来损失、粉丝历史、生成路线、严格在线协议均未冻结。

④：build_upper_encoder固定使用ConCat，删除temporal_backend参数，不提供旧时间模块模式。四返回值整理为状态、J=1积分、unvalidated_loglik[B]、pre_hiddens[B,S,H]。S依赖求解读出。原似然包含根帖且使用整段观测图条件，仅诊断，不作为因果TPP损失；时间尺度仍为秒/To，起终点0/1。

最新范围修正：上半部分支路固定ConCat，验证入口也无--temporal开关；原图forward快照只用于验证编码抽取一致性，其时间模块同样使用ConCat（仅适配返回值），不再比较旧时间模块。历史基线train.py不属于该新支路。
