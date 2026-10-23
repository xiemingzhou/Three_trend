# 进度与证据

## 当前状态：七步修订完成（2026-10-23）

| 状态 | 阶段 | 提交与证据 |
|---|---|---|
| ☑ | 1 K=7真实标签 | ce19f84；K=7独立重数及本次全38条join |
| ☑ | 2 根帖起点累计ODE | 8d0f301；服务器8项专项检查通过 |
| ☑ | 3 后验训练/先验预测的标量头 | 87f654f；服务器8项通过 |
| ☑ | 专项 对齐c直连及来源采样顺序 | 521dc29；服务器10项通过 |
| ☑ | 4 标量训练、损失、MMCas指标与v2恢复 | 48f159f；服务器7项通过 |
| ☑ | 5 删除旧确定性与分箱预测路径 | fae15d2；服务器61项回归全部通过，无skip |
| ☑ | 6 真实缓存完整工程闭环 | 05b89ac；[回传JSON](scalar_framework_validation_20261023.json)，CPU约59.16秒 |
| ☑ | 7 文档、证据与审查索引同步 | 本次文档提交；不修改模型或学长指南原件 |

当前训练入口、调用地图与任务语义见[README](../README.md)、[接口约定](requirements_and_interfaces.md)，服务器命令和复核结论见[训练说明](training_runbook.md)。本表七步状态是此次工程迁移完成情况，不等于研究审查总表A—J全部完成。

第6步覆盖27/6/5原样例的全记录对齐、真实B=2/B=1更新、16组参数梯度与变化、模型/优化器/RNG继续一步对照，以及生产CLI训练1轮后恢复到2轮、验证选模和单次先验测试。best_epoch=1（从0编号），共28次CLI更新。测试MSLE=0.2580、R²=-0.0871；不据此宣称效果优于MMCas，也没有重新训练基线。

证据来自用户回传控制台中的最终JSON。本地独立重算五条测试预测的MSLE、MAE、旧get_smape与六项MMCas口径，核对真实目标与K=7原始重数；未通过SSH取回服务器权重。验收临时权重已清理。属性图方向、属性时间、采集完备性、异常中断写日志等问题仍需按审查计划处理。

## 历史记录（以下按原阶段保留）

## ⑬本轮状态（2026-10-16）

### 2026-10-17服务器小样例监督验收

用户通过附件回传源码731e4855f14b370b127d2f6c028009020e7da59d、torch 2.7.1+cu128、CPU，status=PASS/step=13，两路线均PASS。完整结构化输出保存为training_small_validation_20261017.json，原报告路径outputs/training_validation_z4d0ty8u/report.json；依据用户粘贴输出记录，未直接读取服务器文件或获取独立退出码。

对齐训练27条、验证6条；实际训练ID为1394185680750747651、1389795720861863944，各路线3步真实监督更新并检查1步续训。B=2/B=1交替，不能将20.55→1.75→20.02或90.24→22.05→88.65当作同一批次的连续学习曲线。手算/参考loss与解析梯度、无广播/标签梯度、实际train模式训练、模型+优化器+Python/NumPy/torch/loader RNG恢复后的续训一致性均通过；⑨验证只使用先验且3次采样，改变验证标签不改变预测。

更新参数组：两路线图、粉丝、观测融合、ConCat；⑩还包含未来头，⑨包含先验/后验、ODE解码/隐状态与数量曲线编码。验证pop/bins分别为⑩2.231284260749817/1.5513180096944172、⑨11.318579196929932/2.9024956623713174；仅少步训练后的管线观测值，不能据此比较方法优劣。⑨总objective含额外重构/KL项，不能直接与⑩的objective比较。preclip_gradient_norm为裁剪前值，大于5与已配置裁剪并不矛盾。

task_training=true、real_target_supervision_performed=true、full_dataset_training=false、tpp_enabled=false、test_used_for_selection=false、effectiveness_claim=false；测试集未评估。原始SHA=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7、352724字节；config SHA=5cbd62e74292439bafae94888d2880aed2faeb78682d6987598412e97a901f94，与既有标签一致。datasets.py:25原Tensor构造性能警告仍有，不影响PASS。完整27条逐epoch训练/选模和完整训练CLI的epoch续训尚待执行；本次仅记录，无需重跑已通过小样例验收。

### 实现与本地检查历史

已新增严格形状/计数校验的log2总量/分箱监督和VNOIP先验任务监督+四项变分损失，独立单设备训练、验证选模、最后测试、断点续训入口。默认权重可配置并记录，不是效果结论。原train.py及模型/ODE源码未改，ConCat似然关闭。ActNorm仅在训练观测上初始化，验证/测试只先验。

本地31项纯数据/配置测试通过，语法/来源检查通过67个Python文件，总量/分箱log2 MSE表达式与参考AST一致。本地无torch/PyG/torchdiffeq，未执行神经训练数值检查；小样例数值通过证据来自上述服务器回传。此前task_training=false的平方诊断记录保留，不混为同一次训练。完整原27条训练入口也已提供，实际执行结果待回传。

## ⑪本轮状态（2026-10-16）

新增无参数共享sum/cumsum读出，对应参考MultiTrendHead表达式；⑨⑩模型返回total和cumulative_increment，⑨保留同次采样汇总；未改变原bins、编码器、源网络参数结构、标签或train.py。旧⑨⑩脚本同步检查新增字段，⑫报告字段改为prediction_summary_checked=false以限定数据验收范围。⑬未接入。

本地语法/来源检查通过60个Python文件，⑪sum/cumsum表达式与参考AST一致，静态报告见local_static_check.txt；既有27项纯数据测试通过。本地无torch/PyG/torchdiffeq，未执行神经数值脚本；通过证据来自用户回传的下述服务器输出。

用户回传源码63c84aa6540c97a10856b00c7a7b6bbd44eb4458，torch 2.7.1+cu128，CPU，status=PASS/step=11；deterministic和variational均PASS，B=1/不等长批次、梯度更新、磁盘严格重加载通过，⑨samples=3。对齐27条训练记录，神经检查1394185680750747651、1389795720861863944。原始SHA=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7、352724字节，目标config SHA=5cbd62e74292439bafae94888d2880aed2faeb78682d6987598412e97a901f94，与已验收⑫一致。

通过范围：手算总量/累计/导数、零值/K=1/批次/采样与dtype、原始计数空间采样均值、原bins保持、预测无未来目标输入、汇总诊断梯度/更新及state_dict重加载。两路线historical_checkpoint均null，未测试读取真实旧checkpoint；不能将本轮磁盘重加载描述为旧文件加载验证。报告outputs/prediction_summary_validation_7uml3ypi/report.json，依据用户粘贴输出记录，未直接访问服务器文件或获取独立退出码。原datasets.py:25性能警告仍有，不影响PASS。task_training=false、real_target_supervision_performed=false；⑬任务训练及预测效果未验证。本次仅更新文档，无需重跑。

## ⑫本轮状态（2026-10-16）

用户确认当前To=3小时、Tp=根帖后24小时、K=6等宽未来箱、边界归前箱，授权先实施⑫。新增完整原始事件标签sidecar及图/粉丝数据适配器，未改既有模型、train.py或数据划分。标签独立保留整数分箱/总量/累计，来源SHA与时间配置核对，旧标签仅作一致性审计，不进入模型输入。

本地27项纯数据测试通过（原10项+新增17项）。原38条真实数据CLI构建与独立逐区间重数通过：观测转发250、未来转发602、未来各箱总计[237,113,53,62,70,67]、Tp之后197次、零未来级联0。原始SHA256=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7，352724字节；config SHA256=5cbd62e74292439bafae94888d2880aed2faeb78682d6987598412e97a901f94。本地最新报告outputs/future_labels_validation_nav4vzi8/report.json，commit字段null（本地脚本子进程无Git身份读取权限），未伪造提交绑定；代码版本以本轮实际提交为准。另验证重复prepare退出码2且标签文件SHA不变，拒绝覆盖有效。静态来源检查通过58个Python文件。

本地没有旧global映射/图缓存或torch，本地结果仅为label-only PASS。随后用户通过附件回传服务器源码145322b1db113fb629832c206c830f8183a61e1c、status=PASS/step=12、graph integration=True。prepare的legacy_audit及validate均确认全部38条旧总量一致、映射外记录0；train/valid/test分别27/6/5条，每条目标接入检查通过，未来转发分别465/92/45，总计602。targets_separate_from_model_inputs=true，model_forward_performed=false，real_future_labels=true，task_training=false，prediction_total_or_cumulative_implemented=false。

服务器报告outputs/future_labels_validation_e65w7pwf/report.json，依据用户附件输出记录，未直接读取服务器文件，未提供独立退出码或torch版本。global_10800.pkl SHA256=752e78bbc6370c6b33c17642fc6ad9d8020b6eec5a134c5058875bc6e6eca8c7，96710字节；原始数据和时间配置SHA与本地一致。datasets.py:25仍有原Tensor构造性能警告，不影响PASS。采集窗口完备性仍无时间元数据证明，保留coverage限制。⑫当前样例标签与数据接入验收完成，⑪预测汇总与⑬任务损失/训练未实施。本次仅记录结果，无需重跑。

## ⑨本轮状态（2026-10-16）

已实现VNOIP适配：完整观测数量曲线+既有三路条件、先验/后验高斯初态、ODE未来对数累计轨迹、逆变换与非负分箱、四项未加权变分机制损失。①—⑦/⑩源码不变；未新增真实未来标签或任务训练。源MLP/注意力按字节保留，ODE网络AST一致，其余语义/数值适配显式记录。静态来源检查通过53个Python文件，原有10项粉丝纯数据测试通过。本地缺torch/torchdiffeq，未执行神经数值脚本；用户已回传服务器数值PASS，详见下文。K=6/Tp=86400/等宽未来箱仅验收设置。

用户回传源码dbb8bd430595a2f384a24d41ae687564ce3f8b53、torch 2.7.1+cu128、device=cpu，status=PASS/step=9、graph integration=True。使用mmcas_Twitter，同源原始数据352724字节、SHA256=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7；对齐27条训练样例，神经检查1394185680750747651、1389795720861863944两条。报告路径outputs/variational_validation_rdexmc1s/report.json，依据用户粘贴结果记录，未直接读取服务器文件或检查权重文件，未回传独立退出码。

通过范围：源同权重网络/注意力对照、独立尾部数值积分、B=1/批次及不等宽箱、padding、预测只用先验、合成目标后验响应、手算Gaussian KL、计数逆变换/差分、adjoint梯度/参数更新、固定噪声磁盘重加载及真实图三路接入。开头datasets.py:25的Tensor构造性能警告仍有，不影响本次PASS。task_training=false、real_future_labels=false、synthetic_posterior_diagnostic=true；不表示真实未来标签训练或预测效果已验证。当前①—⑦、⑨⑩工程验收已通过，⑪⑫⑬未完成。本次仅文档记录，无需重跑已通过检查。

2026-10-15，本地 Windows。

已实现：独立研究副本；MMCas.encode_graph/encode_observed；有效节点平均摘要；GraphObservedFusion/GraphObservedEncoder。原 MMCas.forward 委托新编码入口后仍使用原单值预测头，作为兼容基线。时间源码和图卷积源码原样保留。

本地验证环境：Codex bundled Python，无 torch/torch_geometric/torchdiffeq。只执行源码语法/AST和来源差异检查；没有进行数值前向、反向或训练。原服务器 38 条样例运行记录沿用交接文档，不重复运行，不作为本轮通过证据。

服务器待验：tools/validate_upper.py，读取原真实缓存，验证单样本、不等长批、同权重原预测对照、padding 图摘要、两路输入响应、梯度和更新、保存重加载。脚本存在不等于通过。对照使用 tools/reference_mmcas.py（迁移前本地原文件快照）。容差 atol=1e-5/rtol=1e-4，失败需定位，不能自动调宽。梯度更新为诊断目标，不是任务训练或预测效果证据。

未完成：服务器实际执行、本地与服务器缓存审计、ConCat、粉丝、未来标签/预测头/训练损失、效果实验。下一步先回传本轮验证输出，再确定下一轮范围。

本地静态结果详见 local_static_check.txt：34个Python文件可解析；graphwave/utils/function_utils.py:14保留源文件Python 2语法，该辅助文件不在当前上半部分调用路径。git diff --cached --check报告原样复制文件中的尾部空白/末尾空行（GraphWave和transformer/Constants.py），未为格式清理改变来源文件。新增代码及本轮修改文件未报告空白问题。

用户更正后新增④：ConCat neural.py原样迁移为concat_neural.py，四项返回接口适配，新增默认ConCat构建入口。原时间模块保留对照。验证脚本新增--temporal及状态/积分对照，尚未实际运行。ConCat本地diffeq_layers/container.py、wrappers.py含不可读二进制内容，未复制，改用已有MMCas可读依赖；不能声称两文件来源等价。其他共同依赖逐字节核对。

2026-10-15最新修正：删除build_upper_encoder时间后端参数及验证脚本--temporal开关，支路固定ConCat。验证中的冻结原图forward也接相同ConCat，只保留图编码抽取对照；不再运行旧时间模块对照。此前记载的可选模式已撤销。数值验证仍待服务器执行。

2026-10-15服务器首次验证反馈：缓存加载成功，但① encode_graph中self.cg输入投影失败（Double输入/Float权重），尚未进入ConCat和融合。原train.py使用utils.cast将输入转float32，验证脚本仅迁移device遗漏dtype转换。修复验证kwargs：结构/全局/时间/用户/文本/图片特征沿用模型浮点dtype（默认float32），起终点同尺度同dtype；ID、mask、图索引不强制浮点化。Dataset慢速创建Tensor警告不是本次异常原因，未在此修复中改动。已做本地静态检查；修复后服务器重跑仍待回传，不标记通过。

后续服务器反馈：验证执行至梯度检查时，访问backbone.cg.weight触发AttributeError；cg为MLP2，实际参数为cg.linear1.weight。按脚本执行顺序，前向、源路径对照、padding、输入响应及反向传播已越过；参数更新和保存重加载尚未完成。修复检查对象为明确命名的Parameter，保留梯度存在/非零要求，失败时输出参数名。此项属于验证脚本属性访问修复，不改模型或算法。修复后整体服务器验收待回传。

## 服务器上半部分验证通过（用户回传）

2026-10-15：用户回传完整PASS末行：

```text
PASS: real caches; B=1/unequal lengths; source prediction parity; padding; branch response; gradient/update; state_dict reload. No training performed.
```

依据当前脚本，此次通过覆盖：真实train缓存中最短/最长两条样本，B=1及不等长批次；冻结原图forward与抽取后路径的预测对照（两者均用ConCat，同权重，atol=1e-5/rtol=1e-4）；状态/积分对照；padding图摘要；图/状态/积分输入响应；反向梯度有限、指定参数梯度存在且非零；融合图投影参数实际更新；内存state_dict保存重加载一致性。

运行沿用此前给出的服务器CPU命令：`python -u tools/validate_upper.py --data mmcas_Twitter --device cpu`，既有xmz_concat环境。预期源码修复版本为e9b5840；本次回传没有单独提供git rev-parse、完整命令、退出码或日志绝对路径，这些仍未独立核实。数据位置按本轮复制方案为data/mmcas_Twitter/train_t10800_s100.pkl；数据文件内容校验和未回传。不将本地文件状态等同于服务器全部文件。

当前结论：①②③④及图/观测两路⑦通过本脚本覆盖的服务器真实缓存验证。运行采用eval模式保留梯度，更新目标为condition平方均值，属于工程诊断；不是训练模式稳定性、任务损失训练或预测效果证据。源对照检验图编码抽取兼容性，不证明原图方法正确或所有ConCat依赖与来源等价。保存重加载为内存流，非磁盘训练检查点恢复。仍有Dataset性能警告，未阻止验证。

后续未完成：粉丝⑤⑥及其⑦；⑩⑪⑫⑬确定性未来预测/标签/训练；⑧或⑨生成路线；严格因果TPP似然与协议审计。本次PASS替代上文对应的“修复后服务器待回传”状态，其余缺口保留。

粉丝核查准备：新增tools/inspect_follower.py及docs/follower_inspection.md，限定结构展开与输出量，一次读取一份pickle。字段只作原样样本，不推断时间语义；字典键与原根帖作者ID交集只标候选，不认定覆盖率。合成检查通过（原根帖schema、去重作者分母、精确ID交集、浮点ID不自动转换、遍历与键扫描上限）。首次本地临时目录测试受沙箱限制未完成，改为纯内存夹具后通过。尚未读取服务器真实粉丝文件，未完成真实对应及时间统计。

Twitter首次结构报告已由用户回传：925310757字节，三元组；part0字典24639项，抽样级联根6字段/转发8字段；part1字典19905446项，抽样两个整数0；part2被原结构展开限制省略。原38位作者在两个字典前10000键内均无交集；part0抽样键与根记录第0项相同，应按候选级联ID理解，不能据此断定作者不匹配。尚无已核实粉丝历史。工具新增--details，全参考作者直接字典查找，逐项独立结构样本和候选根记录统计。定向真实结果待回传。

用户后续报告及源码：新Twitter候选根记录24639条/20952位作者；原38位作者与新根作者集合交集2，与用户属性/类型表键交集各18。读取new_preprocess2.py、dataset.py、twitter_run.sh确认处理代码字段为verified/followers_count/friends_count，外层整数为num_id。属性覆盖写入未保留快照时间；最终文件具体生成版本尚无日志校验。

2026-10-15用户转发并采纳学长定义纠正：follower trend是观测期各时间箱的事件用户粉丝数总和，非同一作者涨粉历史。原先把历史快照视为必要输入的判断撤销；当前以现有Twitter数据为主。已修正本地学生指南和交接文档，并在仓库接口文档记录新语义、已撤销五通道及待定分箱/重复/根帖/mask规则。本轮只改文档，不改模型/预处理，不运行训练；此前上半部分PASS仍有效，粉丝分支仍未实施。

2026-10-16用户回传后续确认：内部边界归前/后均可但需统一；重复用户粉丝按事件累计；根帖作者粉丝计入第一箱（原话“跟帖”按问题上下文解释为根帖）。本项目选择边界归前箱，I1=[0,a1]，后续(a_prev,a]；已更新接口与本地指南。6个30分钟箱仍为演示/建议，未独立确认为固定超参。真实样本手算含根帖为[694993,0,122,488,654,0]，总和696257。本轮仅文档更新，无代码/数据/训练变动；不重复上半部分验证。

## 2026-10-16 ⑤⑥⑦代码移植

用户授权开始粉丝分箱、TCN及三路融合。已实现data_processing/follower_bins.py、tools/prepare_follower.py、model/follower.py、model/utils/follower_data.py；model/trends.py新增ThreeTrendFusion/ThreeTrendEncoder及include_follower构建选项，ConCat仍固定。保留两路消融及原图/时间源码计算。未接未来头或任务损失，train.py仍是历史基线。

语义：根帖进入首箱、用户按事件重复累计、边界归前箱。L=6和3通道为公开工程默认（可配置箱数），没有声称学长固定指定。使用完整观测事件而非图max_seq截断；已知粉丝部分和、事件数、已知比例共同输入，区分真实零/空箱/属性缺失/padding；全属性缺失用学习向量。与原参考相比，因果残差块计算原样保留，五通道清洗和最后有效快照读出改为新分箱语义。详细来源见migration_manifest.md。

已执行本地检查：

- bundled Python，torch/PyG/torchdiffeq均缺失，NumPy可用。10项纯数据unittest通过，含用户真实样本手算、边界/重复/根帖、未来事件不影响观测、缺失/零/空箱、无效值、ID和完整观测不受max_seq截断。
- tools/prepare_follower.py处理原本地38条真实raw文件成功，SHA256与交接一致；288个观测事件（含根帖）属性全部有效，无缺失/无效计数。缓存outputs/local_follower_stage1_20261016.pkl，未入Git。
- 独立按6个显式时间区间直接遍历原始事件求和，与全部38条sidecar结果相等。记录docs/follower_local_validation.json。
- 静态解析44个Python文件（原GraphWave辅助文件Python2语法遗留单列），原图编码AST及参考因果块AST对照通过；神经网络没有在本地执行。

服务器待执行：新Twitter全量粉丝sidecar及TCN/三路融合验证；原38样例同源sidecar+global映射的真实图三路接入（分开报告）。新24639条数据不能按行接旧38条图缓存；缺匹配直接失败。tools/validate_follower.py准备了因果/padding/缺失/同权重源块、真实输入、梯度更新及磁盘checkpoint重加载，准备脚本不等于通过。分步命令见follower_runbook.md。新大数据多模态图缓存/图片未核查，未声称其完整图模型已跑通。尚无粉丝增益或任务训练结论。

## 2026-10-16 新Twitter粉丝分支服务器PASS（用户回传）

源码commit：03926d970e5269e3d1346e4755b5afcdb37eaba0，xmz_concat，torch 2.7.1+cu128，CPU。用户回传prepare_follower.py成功生成data/twitter/follower_to10800_l6_v1.pkl。raw SHA256=7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c，925310757字节。To=10800，L=6，边界1800/3600/5400/7200/9000/10800，根帖计入/重复按事件/边界归前/完整观测，与本轮约定一致。

全量分箱结果：24639条级联，123947个观测事件（含根帖），123947条有效用户属性，known_event_ratio=1.0，missing_user_events=0，invalid_count_events=0，all_missing_cascades=0。这是分箱统计与属性覆盖结果，不是24639条全部经过神经网络训练。

随后tools/validate_follower.py --cache data/twitter/follower_to10800_l6_v1.pkl --device cpu返回PASS，报告outputs/follower_validation_bibpyyc4/report.json。真实粉丝样本为1541932077553029122、1537057226770481152；参考因果块对照、因果/padding/全缺失、三路门控、诊断梯度/更新、磁盘保存重加载均通过。graph_integration=null/False，task_training=false：图/观测条件为合成，未执行真实图三路接入、未来任务训练或预测增益验证。磁盘产物按脚本另有同目录fusion.pth，未独立读取服务器文件。用户未另回传Shell退出码，不编造。

下一步只执行follower_runbook.md步骤3：原38条样例同源粉丝sidecar与已有graph cache/global映射的三路集成。无需重建新Twitter粉丝缓存或重复原模型训练。本段更新前文对应待验状态，其余缺口保留。

## 2026-10-16 真实图三路接入服务器PASS（用户回传）

源码002f61902fa245bdf8faa62c5ada072f15334414，torch 2.7.1+cu128，CPU。命令为validate_follower.py --cache data/twitter/follower_to10800_l6_v1.pkl --graph-data mmcas_Twitter --integration-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl --device cpu。返回status=PASS、graph_integration=True、task_training=false。

graph_data=mmcas_Twitter，joined_cascades=27是原38条中的训练集，不是漏掉其余11条。所有27条在加载时通过级联ID映射、split/标签与图输入时间前缀核对；实际图前向/反向选两条不等长样例1394185680750747651、1389795720861863944，执行B=1/批次、改变粉丝输入响应及上游图/ConCat不变、指定梯度非零/全梯度有限、参数更新和磁盘encoder保存重加载对照。原样例raw SHA256=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7，352724字节，与本地及交接一致。

同一运行还复验了新Twitter两条真实粉丝输入的组件路径；其余图/观测向量为合成，数据未跨级联拼接。报告outputs/follower_validation_svuhot7f/report.json；同目录fusion.pth和encoder.pth按脚本生成，未直接访问服务器读回。Dataset tensor创建性能警告仍有，不阻止PASS。未另回传退出码，不编造。

本轮⑤⑥⑦工程移植在上述覆盖范围内完成，①—⑦原真实样例闭环贯通。尚未进行任务损失训练、验证/测试集完整评估、预测增益实验、新24639条多模态图模型运行或⑧—⑬开发。下一建议范围为⑩⑪⑫⑬确定性未来分箱训练闭环；生成主路线仍未选定，不自动实施。文档更新无需重复本轮已通过检查。

## 2026-10-16 ⑩确定性未来预测头代码移植

用户只授权先完成⑩，明确确认K为必填配置，验证暂用6，不固定正式未来时间划分。新增model/future.py，DeterministicFutureHead抽取参考文件MultiTrendHead.future两层Linear/GELU及Softplus；DeterministicTrendModel接在三路条件之后，默认固定ConCat，参数在构建时注册。原①—⑦计算、Dataset、train.py均未修改。不接⑪求和/累计，不接⑫标签，不接⑬任务损失。

输出bins[B,K]为非负实数，不round、不做逆log。predict无需未来标签；旧cascade_label_data显式丢弃，target_bins等监督字段拒绝；编码中间量继续返回。新K接口不从L或参考示例8自动推断，checkpoint包含K等构建配置。

本地执行tools/check_local_sources.py：46个Python文件语法可解析（原GraphWave旧Python2辅助文件单列），头Sequential表达式和Softplus表达式与源AST相同，原图AST/ConCat字节/因果块AST检查仍通过。本地无torch/PyG/torchdiffeq，没有执行神经数值测试；未因只加头而重复已通过的原训练或⑤纯数据检查。

tools/validate_deterministic.py已准备同权重参考、手算Softplus、K/B尺寸/无效输入、真实图单样本/不等长、标签独立性、粉丝变化传至bins、上游输出不变、诊断梯度/更新及磁盘配置/state_dict重加载检查。需服务器复用既有同源缓存执行，结果待回传，不能写为通过。命令见deterministic_runbook.md。诊断bins平方均值不是任务损失，不构成预测增益证据。

## 2026-10-16 ⑩服务器PASS（用户回传）

用户按validate_deterministic.py --future-bins 6 --graph-data mmcas_Twitter --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl --device cpu执行，源码ea2421fb9c85df26b75f96fa1c839b8c67f78ad4，torch 2.7.1+cu128，返回status=PASS/step=10。K=6仅验证配置，正式未来边界/标签尚未定义。对齐27条原训练缓存，神经验证样本1394185680750747651、1389795720861863944。raw SHA256=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7，352724字节。

通过范围：同权重源头对照、手算Softplus、K/B形状及非负有限/无效输入、真实图单样本/不等长批次、预测无需未来标签/拒绝目标/legacy标签改变不影响、粉丝输入传至bins、新头不改变上游表示、诊断梯度与参数更新、磁盘配置及state_dict重加载。报告outputs/deterministic_validation_10ewgopj/report.json，同目录model.pth按脚本生成，未直接访问服务器文件。Dataset创建Tensor性能警告仍有，不影响PASS。未回传单独退出码，不编造。

当前①—⑦及⑩工程检查已完成；task_training=false、total_or_cumulative_implemented=false。⑪⑫⑬及生成路线仍未实现。未做未来标签监督训练、完整验证/测试评估或预测效果结论。无需因本次文档更新重跑已通过验证。

## 2026-10-17 所选路线完整框架样例闭环已完成（用户回传）

本条更新前述历史阶段的待完成状态。后续⑨/⑪/⑫/⑬的组件及小样例验收记录分别见variational_runbook.md、prediction_summary_runbook.md、future_labels_runbook.md和training_runbook.md；本次为完整逐epoch训练入口的服务器回传，不重跑此前复现。

源码8392691340ca6f04bda74a7e2bd3a19090bc478d，torch 2.7.1+cu128，CPU，结果outputs/framework_c3u63O。deterministic及variational均在原27/6/5划分上先训练1轮、从last.pth恢复到累计2轮、按验证pop选择best并最终测试，返回COMPLETE；每路线两轮各14次更新，验证6条，测试5条。两路线使用相同数据指纹及To=10800/Tp=86400/K=6任务；评估posterior_used=false，test_used_for_selection=false。

确定性选epoch=0：验证pop=1.296606，测试pop=0.410297、bins=0.894105、total_mae=2.997238。变分选epoch=1：验证pop=1.654001，测试pop=0.316115、bins=0.987585、total_mae=3.297692。best轮次与各自两轮验证最小值相符。各轮训练目标、数据和恢复信息、本次最终报告保存为training_framework_validation_20261017.json，已自动核查步数/划分/同源配置/有限数值/加权目标算术。未独立访问服务器checkpoint和逐条预测文件，不编造额外磁盘审计或退出码。

按用户定义，①—⑦、⑨—⑬的所选路线在原38条样例上的大框架闭环已跑通。下一阶段集中讨论实现、数据协议和bug，不自动增加⑧或开始新Twitter全量图训练。2轮及5条测试不能支持模型效果结论。已记录变分KL增长及末批裁剪前范数116.151680为待审查现象，未认定为bug；图缓存加载Tensor性能警告仍有，本次无运行异常。
