# 进度与证据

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
