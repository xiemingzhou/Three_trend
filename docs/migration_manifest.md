# Migration manifest

2026-11-02 update: the attribute star graph now supports explicit outward/bidirectional modes, defaulting to bidirectional for new training. Source checks allow exactly the reverse-edge block; all other graph operations remain checked against the snapshot. Historical statements below describe earlier migration stages. See `bidirectional_attribute_graph.md` for configuration and checkpoint compatibility.

## 当前来源与适配边界（2026-10-23）

下方英文清单及SHA表保留原移植阶段证据，其中“当前”、确定性头、To零初值、c再投影和多样本均值等表述只对应当时版本。当前正式实现参见[接口约定](requirements_and_interfaces.md)，服务器证据见[05b89ac验收](scalar_framework_validation_20261023.json)。本次文档更新没有重新核验论文全文，也不把源码一致性当成论文正确性的证明。

| 部分 | 原始依据 | 当前处理与理由 |
|---|---|---|
| 两级图/逐事件表示 | MMCas-AAAI；tools/reference_mmcas.py | 保留图编码核心；增加有效节点平均图摘要。属性图消息方向沿用且已有隔离问题，尚未修复 |
| 观测时间模块 | ConCat来源；model/temporal/concat_neural.py | 固定ConCat，输出状态与积分；保留能量正则，不启用严格事件似然 |
| 粉丝TCN/融合 | multitrend_reference.py；tools/reference_multitrend.py；用户采纳学长的事件分箱纠正 | 残差块来源计算保留；五通道历史快照改为三通道事件聚合、prefix mask及缺失向量；维度/接线属于本项目适配，不冒充原论文网络 |
| 曲线编码、分布MLP、seq_feature/Predictor | 原VNOIP；tools/reference_vnoip.py；model/vnoip_source | 保留来源层次、激活和标准差映射；序列长度依K+1配置，观测条件改为三路c，直接拼接，不再对c做额外学习投影 |
| 后验学习与采样次序 | 原VNOIP训练源码；用户确认恢复原方式 | 训练用q生成趋势读标量，p/q均重构并做KL/终态对齐；q采样→p采样→q求解→p求解；预测仅p单次采样 |
| ODE全程数量语义 | 原VNOIP累计趋势方式；用户确认统一 | 从根帖0积分，学习log2(1+N)；To至Tp八点用于趋势特征和重构，不读初始0点；旧未来增量轨迹路径删除 |
| 正速率与数值修复 | 原VNOIP截断正态期望；既有F10独立尾部/ODE检查 | 保留数学含义；使用稳定尾部计算和[B,1]导数形状适配。不是把期望改为简单截零 |
| 真实标签与监督 | 用户确认To/Tp/K=7、计数规则与0.5/0.4；原VNOIP损失组合；MMCas计数窗口/指标 | sidecar原始整数、完整观测基数、八点累计目标；两个重构mean、KL归约保持已讨论语义。最终popularity为(To,Tp]新增数 |
| 输出与训练工程 | 最新组会、用户确认；本项目新增适配 | 删除确定性未来头和预测分箱汇总；数据接入、预测标签隔离、按ID噪声、v2恢复、指标入口及集成报告属于工程实现 |

来源快照不改写。新代码并非原VNOIP整项目的无修改复现；替换观测表示及任务窗口是必要适配。保留/适配/数值修复/新增工程均应分别说明，不能以PASS声称“最优”。原许可证确认状态按下方原记录保留。

## 历史记录（以下按原阶段保留）

2026-10-30来源补充：原MMCas的`MMCas.forward`已将两级GNN事件表示与全局结构、文本/图片、用户特征拼接后传给时间模块；本项目保留该接线，替换时间模块为ConCat。因此GNN→ConCat是本项目组合适配，不能声称是ConCat原论文验证的两级图设计。当前A版无图模式只改变图片预处理与模式身份检查，不改模型计算/参数/门控/损失；来源、维度与权重解释见[无图Twitter说明](twitter_no_images.md)。

Local MMCas-AAAI sources, no Git metadata. Copyright headers retained; license file not found, status unconfirmed.

①③ graph/event computations unchanged (AST check). ② adds masked mean after cg_back, including root. Original temporal source unchanged. ⑦ retains standalone MultiTrendHead lines 70-92 projections/log1p integral/gated sum; both two-way ablation and three-way encoder now exist. Original forward prediction retained as historical baseline. ⑩ deterministic head is now extracted; no task loss/labels or ⑪ total/cumsum are added. README describes current project; original requirements are historical inventory, not an install instruction.

⑤ data_processing/follower_bins.py and model/utils/follower_data.py are new implementations for the user-confirmed event-bin semantics. Default L=6, complete observed events, 3 features (log1p known sum, log1p event count, known attribute ratio) are explicit configurable/engineering choices. Sidecars join graph caches via the original global mapping and validate split/label/event-time prefix. No row-based or cross-dataset fallback.

⑥ model/follower.py derives from multitrend_reference.py lines 13-60. CausalResidualBlock methods are AST-identical, verified here; Conv1d projection, dilations 1/2/4, LayerNorm, residual GELU and learned missing embedding retained. Algorithm/interface adaptation: input 5->3, remove snapshot-specific first-three-channel cleaning; valid means prefix time-grid/padding, not attribute availability; read last real time bin including empty bins, all-attribute-missing samples use the missing vector. ThreeTrendFusion retains the source three-way gated sum but omits the future head. Reference snapshot is tools/reference_multitrend.py.

⑩ model/future.py derives from multitrend_reference.py lines 77-93: Linear(hidden,hidden) -> GELU -> Linear(hidden,K) -> softplus, no algorithm change to the prediction calculation. Sequential construction and softplus expression are AST-identical to source, checked here. New interfaces split the head from fusion and register it with the observed encoder. Future K is required, validation K=6 is not a task time-grid decision; no target labels enter the prediction path. Historical cascade_label_data is explicitly discarded. No output sum/cumsum or task objective is implemented. Existing graph/ConCat/TCN/fusion code is unchanged in this stage.

| Source relative to MMCas-AAAI | SHA256 before migration | Action |
|---|---|---|
| `data_utils_fast.pyx` | `060a1311761aee07f8d7bd9ec939ec100b0539286ddaa11dd98944cca16da12d` | unchanged |
| `gen_emb.py` | `007bfab3c2f485fe6145748e31eedc178bf25409ac5a400b8507c95471231c36` | unchanged |
| `graphwave/__init__.py` | `c0e055faed5f86f1d7f91b86b05771d1f1ae714c17f6196b5ba1b60baf760e84` | unchanged |
| `graphwave/characteristic_functions.py` | `acaa4b1fdca7eeb6a48eba0c210ab4554b7dea1f1deafe8087bed08569d3aec4` | unchanged |
| `graphwave/graphwave.py` | `bd9f68c5634ba1e180dbe43ddac1bbb3efce451ffee640632087609a49fd5077` | unchanged |
| `graphwave/utils/__init__.py` | `c0e055faed5f86f1d7f91b86b05771d1f1ae714c17f6196b5ba1b60baf760e84` | unchanged |
| `graphwave/utils/function_utils.py` | `085a4bfc4c999e045b6c72bd998eb8badd89734cd48a64493be3001e6e2f0dee` | unchanged |
| `graphwave/utils/graph_tools.py` | `3ac5696b59987cfe563131bac53fa9506e6e7e49e552b7dc728bd173686c2653` | unchanged |
| `graphwave/utils/utils.py` | `8d42cfafbfd722c37c9cee79fa4cc7c351e5577c726f91c34fc465e4e64ffb8f` | unchanged |
| `model/__init__.py` | `70c259fe066639a18fc6abd44bc3848a570f880fd9b2e60e4a2dbb41a21b8196` | unchanged |
| `model/diffeq_layers/__init__.py` | `f236b4c88dd726450c369bfa67f97bce12f7b4eb30c3f2b72ec1f3b027555206` | unchanged |
| `model/diffeq_layers/basic.py` | `7b6cc689385e6b21bdb22c4d822212d67acdfb8270d6ee984944f8d3f0fbe6a6` | unchanged |
| `model/diffeq_layers/container.py` | `e498943d23efc75593b2d849145042d17ffd147b71714ff173697b0e571c90c0` | unchanged |
| `model/diffeq_layers/wrappers.py` | `0918b02ea9d5a9425d5ad446f136697bc73e3da37c8cb245c1ca6367a368d6a5` | unchanged |
| `model/gnn/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | unchanged |
| `model/gnn/gcn.py` | `d70a9c914ab14f8a504486e4180a174d5d3daae367d341693bcf9da301c021b2` | unchanged |
| `model/spatiotemporal.py` | `16d527c5e8c3da8bca18e90aee8962fd6df8c0619de27cda23479b4de8e8d234` | extract encoding; add pooling |
| `model/temporal/__init__.py` | `7bd2b1decd190dd7bface838a355ef6258c895cfe705b25921173ff0d292a28c` | unchanged |
| `model/temporal/basic.py` | `a03e5171c7ca78c2d866714f34715979235c5ad4fcca977149a10975c7f142b9` | unchanged |
| `model/temporal/neural.py` | `5c9452bfcef6e73b0cf1e0a3eb7f95c01ae2b67e3315bc8d970f13c3e7c526fb` | unchanged |
| `model/transformer/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | unchanged |
| `model/transformer/Constants.py` | `b7c52816c2fed5044791f77ab1ab965b7357c6cb8b55c3845febfc88a4376beb` | unchanged |
| `model/transformer/Layers.py` | `a82942fe8db466dfb64554867df18aed17735fbf784aa1bf797714f0e972d249` | unchanged |
| `model/transformer/Models.py` | `1829aea7c8489d261cd22bdc1c6b9a5ec71a3fbec696608d7a910edf0f8f5c66` | unchanged |
| `model/transformer/Modules.py` | `4f915a30108022b797acbcbaf844a285a8a3df096dd05a01e7f0f7fd6fbc440a` | unchanged |
| `model/transformer/SubLayers.py` | `b23fc52592312675f27aca0200c142e6add964253b68cb83ac49107f581bca98` | unchanged |
| `model/utils/__init__.py` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` | unchanged |
| `model/utils/datasets.py` | `311cd71ae82d618603a82636877e8ca3954e0c5de2b97109f7bf0f7beb9ca387` | unchanged |
| `model/utils/iterators.py` | `a57a0ad340f2cb727ef3eaeba130280514a472dc579dc0afdd38b9be696a5021` | unchanged |
| `model/utils/utils.py` | `c9df200728477d75662941d0772ffd25ec0412b2f650e25619680efce5a9d689` | unchanged |
| `requirements.txt` | `43c1f82fac9360cc3467b46fd6e8eb397fbcdebc086b474e1e5728ca5ba9c0a9` | unchanged |
| `setup.py` | `39f184cc91b082c610c3ab9887aa7c362266d93cecc5ad84745a8bdc9cd7a726` | unchanged |
| `train.py` | `83fb9c5c06e0ee15140acba0b9175f54258997e7e6509392b29ba7e55939d9aa` | unchanged |

multitrend_reference.py SHA256: `12dee94972e6e6d1b637bb69225875cb70af531a085129ba76a26f410aa7958c`

④ added after scope correction: ConCat-main/ConCat-main/model/temporal/neural.py copied byte-for-byte to model/temporal/concat_neural.py; SHA256 `b59db60f28a5c9a5c1481c342d7b2244fbf7e1a150e62d0a96b4a0e8122cb6a6`. MMCas dependencies reused: ConCat container.py/wrappers.py contain unreadable binary bytes, source equivalence unconfirmed; not copied. Readable basic.py dependencies compared byte-for-byte. Four-output adapter exposes unvalidated_loglik/pre_hiddens for diagnostics only; J=1, normalized observation time unchanged. No likelihood objective enabled.


⑨ model/variational.py is a VNOIP adaptation, not a full source reproduction. Byte-identical MLP and TransformerBlock snapshots are under model/vnoip_source; tools/reference_vnoip.py is the untouched full source snapshot (import only via AST extraction in validation). ODE hidden/decoder network constructions are AST-identical. Source Gaussian scale mapping .1+.9*sigmoid, reparameterized prior/posterior sampling, Gaussian KL(q||p), symmetric terminal softmax KL, and both log-trajectory reconstruction terms retained. No detached teacher is claimed.

Explicit adaptations: current graph/ConCat/follower condition replaces source spatiotemporal representation; full observed repost-count/time curves replace truncated mask cumsum (root excluded); key-valid attention adapter fixes source hard-coded CUDA/causal masking while leaving the no-mask computation identical; condition projection added, original spatial aggregation/dual time encoder/scalar total predictor omitted. Posterior encodes observed+true-future total count curves in t/Tp; ODE starts at To with zero log2(1+future cumulative count), integrates tau=(t-To)/(Tp-To), then inverse transforms and differences into count-space bins. This changes source full-lifetime trajectory semantics and is recorded as an algorithm adaptation. Stable truncated-normal mean uses erfcx and a 32-level tail continued fraction instead of the source epsilon denominator; ODE derivative shape fixed to [B,1]. Only <=1e-6 negative log increments from solver roundoff are clipped, larger decreases/overflow raise errors. Original cum_seq preprocessing is not copied.

⑨ prediction is prior-only in both train/eval mode; sampling remains stochastic under eval. Explicit fixed noise is supported for reproducible validation. K, future tau edges and Tp are mandatory; To=10800 is a configurable existing observation default. Loss components are exposed separately for synthetic mechanism checks, not connected to a ⑬ task trainer or real ⑫ labels. No ⑪ total output is added. Prior samples are averaged in count space. Existing ①—⑦/⑩ files remain unchanged.

- VNOIP `spatiotemporal_neural.py` SHA256: `f017603488e4fcd41169a5fe941ea4f2cf411b385c9abce6a3aede7ba35f8116`
- VNOIP `mlp.py` SHA256: `1ab19c063af8166be6de66b934698241bc360f22c1e0ac79939201bbdd8cbefc`
- VNOIP `TransformerBlock.py` SHA256: `8c08c2efb8a9ac179641ba6e4aea429348ab0d29d3f586bef039d3fc205191b0`


⑫ data_processing/future_labels.py is new pure-Python target preprocessing, sourced semantically from MMCas gen_emb.py::get_max_photo_and_global_graph_and_label (To < relative_seconds <= Tp, root excluded) and the guide's future-bin definitions. The user now confirms To=10800, Tp=86400, K=6 equal-width bins with internal boundaries assigned to the earlier bin; this supersedes earlier validation-only time-grid notes for current label construction, not past experiment claims. Counts include all supplied repost records regardless of graph max_seq and count repeated users per event; duplicate event IDs fail instead of silently deduplicating/counting twice. No future user attributes are read. Targets are raw integers; no legacy seq/cum_seq transform is copied.

⑫ sidecars are keyed by precise raw cascade IDs and store source SHA256/bytes, full edge config/hash, per-bin counts, future increment, target cumulative sequence and recorded-data coverage limitation. FutureLabelIndex checks source/task identity and count invariants; optional original global-cache audit checks every mapped split/cache ID and legacy total. model/utils/future_data.py wraps the already aligned follower dataset without changing splits; int64 targets live only under batch['targets'], legacy cascade_label_data is removed from model_inputs. prepare_future_labels.py never overwrites an existing output. validate_future_labels.py independently recounts all raw intervals and optionally validates all train/valid/test graph/follower joins. Existing ①—⑦/⑨/⑩ and train.py are unchanged. Target totals/cumulative are supervision, not ⑪ prediction outputs or ⑬ training. Raw events cannot establish complete collection through Tp, and no new split or full-Twitter graph cache is generated.


⑪ model/prediction.py extracts the reference MultiTrendHead total=bins.sum(-1) and cumulative_increment=bins.cumsum(-1) readouts; both expressions are AST-identical here. Parameter-free validation accepts finite nonnegative floating [B,K] or [M,B,K], preserves raw bins/storage/autograd/dtype/device, rejects overflow instead of clamping. No inverse log, rounding, observed-count addition or separate total regressor is introduced.

DeterministicTrendModel now adds total[B] and cumulative_increment[B,K] after its unchanged head; the bare DeterministicFutureHead still returns its original tensor. VariationalFutureHead adds these fields to its prior mean prediction and to prior/posterior path dictionaries; sample_total[M,B] and sample_cumulative_increment[M,B,K] come from the same prior samples already used for bins. Sample mean is in raw count space. Original sample_log_cumulative/sample_trajectory_counts/latent diagnostics remain; the unified cumulative output is derived once from nonnegative bins, not another sum over a cumulative trajectory. No module parameters or buffers are added, so state_dict architecture remains unchanged. Existing ⑨/⑩ validators accept and check the new fields; validate_prediction_summary.py checks hand values/derivatives and both real model routes with the audited ⑫ config, optionally strictly loading historical checkpoints. No ⑬ task loss/trainer is added. This current readout supersedes earlier notes saying ⑪ output is absent; those notes describe earlier stages.


⑬ model/objectives.py retains multitrend_reference.losses' log2(1+total) and log2(1+bin) MSE expressions (AST-identical). Adds strict [B,K]/[B]/[B,K] count/total/cumulative checks and target detach before conversion; legacy get_msle remains unchanged, avoiding its [B,1] expansion in the new interface. VNOIP training applies pop/bin supervision to the existing prior_path and combines its four already migrated terms with explicit weights; no second encoder/prior forward is added, no fixed teacher or causal likelihood is claimed. Defaults bin=1, Gaussian KL=.001, terminal alignment=.001, posterior reconstruction=1, prior reconstruction=1 are engineering starting settings, not tuned/senior-prescribed values. ConCat likelihood is disabled.

training/engine.py and tools/train_trends.py are new independent supervised orchestration. Reuse original graph/follower/label joins and splits; initialize inherited ActNorm on observed TRAIN data only. Validation/test call predict only, using ID-seeded fixed prior noise, and read targets only for metrics; sample means are in raw count space. Model selection/early stopping uses validation prior-only total log2 MSLE; test is evaluated after selection only (or skipped), never each epoch. Source baseline train.py and all existing model/ODE/encoder computations are unchanged.

Training checkpoints store model/optimizer, objective/task/data identities, epoch/validation-selection history, Python/NumPy/torch/loader RNG and the selected CUDA device RNG if relevant; CPU runs do not read GPU RNG. Exact continuation requires the same route/config/data/device and resumes at epoch boundaries. Fresh output directories cannot overwrite existing runs; last/best saves are atomic within the run. tools/validate_training.py tests hand/source losses and gradients, real-target train-mode updates on two original cascades, optimizer+RNG continuation, and prior-only repeatable validation with target perturbation. This is a small task-training check, not full-dataset training or effectiveness evidence. All earlier '⑬ not implemented' notes describe prior stages and are superseded by the current training implementation; numerical server checks still need execution.
