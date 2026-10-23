# ⑫真实未来分箱标签

2026-10-22确认当前任务：To=10800秒（3小时），Tp=86400秒（根帖发布后24小时），K=7等宽未来箱。边界归前箱，区间为(left,right]；t=To仍属观测，t=Tp计末箱。与粉丝L=6、30分钟观测箱是两套网格；未来每箱10800秒（3小时）。七箱依次为(3,6]、(6,9]、(9,12]、(12,15]、(15,18]、(18,21]、(21,24]小时。

2026-10-23当前状态：七步修订已完成，K=7已在05b89ac的服务器集成验收中完成全38条原始重数和27/6/5图/粉丝/目标对齐，详见[最终JSON](scalar_framework_validation_20261023.json)。模型、累计ODE、标量读出与训练入口均已接通；图缓存、粉丝缓存及划分复用。下方第1步措辞按历史解释，当前接口以[接口约定](requirements_and_interfaces.md)为准。

完整边界（秒）：[10800,21600,32400,43200,54000,64800,75600,86400]。config['tau_edges']仍存未来区间的归一化右边界[1/7,2/7,3/7,4/7,5/7,6/7,1]；sidecar保留这个tau坐标；当前模型会用To/Tp把它映射到全程t/Tp坐标。默认API和CLI使用K=7，显式传K=6仍可核查历史缓存；要求K=7时会拒绝混入K=6缓存。两者数据schema相同，无需改schema_version，完整配置及config_sha256已区分网格。

历史K=6服务器证据：用户回传源码145322b1db113fb629832c206c830f8183a61e1c，prepare及validate的全部38条旧总量一致；train/valid/test分别27/6/5条图/粉丝/标签对齐，未来转发分别465/92/45。报告outputs/future_labels_validation_e65w7pwf/report.json，graph integration=True。该历史K=6结果不能替代K=7证据；新的K=7通过记录见本页顶部。

## 内容和来源

纯数据实现data_processing/future_labels.py；计数窗口与MMCas-AAAI/gen_emb.py中get_max_photo_and_global_graph_and_label一致，K=7及三小时宽度来自2026-10-22讨论确认，取代旧指南的K=6任务设置。原图缓存只存总量，因此使用独立pickle sidecar，不重建图特征、不重建既有图特征缓存。

输入仍是Twitter三元组(cascades,user_types,user_info)。完整pickle必须进入RAM；新Twitter约883MiB文件需要明显更多内存，与之前读取粉丝原文件相同。标签只使用级联事件，加载后释放未用用户表，不查询未来参与者属性。原38条文件很小，优先用它验收与旧图对齐。

根帖不计转发标签；同一用户不同转发事件分别计数；同一事件ID重复报错，不静默去重。所有完整记录都参与，图max_seq=100不截断标签。t<=To的转发和t>Tp的转发单独统计，不计未来目标。缺失用户属性不影响转发数量标签。空未来箱记0，但数据没有采集结束时间，因此0仅表示给定记录中无该箱事件，不把末次转发时间当作采集完备证明；coverage明确记录限制。

schema_version=future_event_bins_v1；records按原始级联ID字符串索引：

| 字段 | 含义 |
|---|---|
| future_bin_counts | K个原始非负整数转发计数 |
| future_increment | 分箱计数之和 |
| future_cumulative | 分箱计数的前缀和，K个右端点，不包含额外初始0 |
| observed_reposts | 完整t<=To转发数量，排除根帖 |
| reposts_after_prediction | t>Tp的记录数量 |

source存原始文件路径、SHA256、bytes；config存To/Tp/K、完整边界、tau边界和各项计数规则，config_sha256防止混用不同任务配置。路径可以随机器变化，来源对齐依据SHA256和bytes。future_cumulative仍是从To起算的真实累计新增数，标签字段保持原义。当前model/cumulative_ode.py以observed_reposts为基数，构造To及七个未来边界的完整数量目标；不把future_cumulative前插0冒充全程累计轨迹。最终popularity标签future_increment仍是To之后至Tp的新增总量。

## 与图/粉丝数据接入

FutureTargetData(observed_dataset, target_cache, expected_config)包装现有FollowerCascadeData，继续使用其原global映射/划分/时间前缀核查。新增检查标签和粉丝sidecar原始文件SHA及To一致、原始级联ID及根作者一致、完整观测转发数=粉丝event_counts.sum()-1、未来总量=原图总量。缺ID、源不同、任务不同或总量不同均报错，不按行拼接。

future_collate_fn输出原observed字段、target_config以及单独targets字典：future_bin_counts int64[B,K]、future_increment int64[B]、future_cumulative int64[B,K]。model_inputs移除旧cascade_label_data；新目标不进入模型输入。⑬经训练专用variational_terms将整数目标用于后验及重构，构造后再转模型浮点dtype；最终popularity直接监督future_increment。预测model_inputs仍不收目标。

## 服务器命令

本轮只使用原38条样例的同源原始文件、原图缓存与粉丝sidecar。新全量Twitter不能与这些原图缓存混拼。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD

# 仅在目标sidecar不存在时运行prepare；已有K=7文件不要覆盖。
python -u tools/prepare_future_labels.py \
  --raw /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl \
  --output data/mmcas_Twitter/future_to10800_tp86400_k7_v1.pkl \
  --observation 10800 --prediction 86400 --future-bins 7 \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl

python -u tools/validate_future_labels.py \
  --raw /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl \
  --cache data/mmcas_Twitter/future_to10800_tp86400_k7_v1.pkl \
  --observation 10800 --prediction 86400 --future-bins 7 \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl
```

prepare拒绝覆盖已有输出。新建k7文件，保留历史k6文件；不能直接改名或合并旧箱来代替重新统计原始事件。重跑验收直接使用已有同配置文件调用validate；需要重建时另取v2文件名，两个命令中的路径同步调整，不删除或覆盖旧结果。本阶段只运行标签prepare/validate，不据此启动尚未迁移完成的新模型训练。

prepare先核对global映射与所有旧总量，再写文件；失败不会保存该sidecar。validate使用独立逐区间判断（非生产bisect逻辑）重数全部38条，并核对train/valid/test三个划分的每条图/粉丝/标签连接和批次形状。预期旧划分27/6/5，但以实际映射核查结果为准，不只检查两条神经样例。此脚本仅数据接入，不运行编码器、后验或任务训练。

如只验纯标签，省略graph-data/follower-cache；仍可保留global-cache核对旧总量。新Twitter独立标签可用同命令将raw改为data/twitter/datasets.pkl、output改为data/twitter/future_to10800_tp86400_k7_v1.pkl，并省略旧global-cache；这不会生成全量多模态图缓存，不能宣称全量训练可立即开始。暂不必运行这一大文件操作。

输出outputs/future_labels_validation_*/report.json。回传prepare摘要、validate完整结果及commit。数据pkl和outputs均被Git忽略，不上传数据。

## 第1步本地证据（历史，后续服务器状态见页首）

2026-10-22，第1步K=7检查：`python -B -m unittest discover -s tests -v`全部32项通过（未来标签18项、粉丝10项、训练配置4项）。未来标签测试覆盖全部新边界及其后相邻时间、根帖、空箱、重复用户/事件、完整记录、ID及来源检查；另以同一组手算事件验证K=6/7总量相等但箱分布不同，旧配置不能作为新任务加载。

本地原38条真实记录按字面边界独立逐箱重数通过；观测转发250、未来转发602、24小时之后197条记录保持不变。七箱总计为[201,129,54,40,59,65,54]，逐级联未来总量与显式K=6构造全部相等。原文件SHA256仍为0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7；K=7配置SHA256为a13b45c0f0b2fc7aaed3e3dbfe1e39ba4d824b2e2897a9e8ff2daebe24513837。

prepare/validate未传future-bins时实际使用K=7，临时写盘及重载通过；重复prepare拒绝覆盖且文件SHA不变；用K=6要求验证K=7缓存会拒绝。修改的4份Python源码AST解析通过。未执行PyTorch、真实图接入、模型前向、训练或服务器检查，未上传数据文件。

### 历史K=6本地证据（保留，不代表新版验收）

27项纯数据测试通过，其中17项为本轮标签测试（边界前后、根帖、空箱、重复用户/重复事件、完整记录、ID精度、来源/配置/总量错误）。本地原38条真实数据已生成并独立逐箱重数通过：观测转发250、未来转发602，各未来箱总计[237,113,53,62,70,67]，24小时之后197条记录，无零未来级联。原文件SHA256=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7，352724字节。配置SHA256=5cbd62e74292439bafae94888d2880aed2faeb78682d6987598412e97a901f94。CLI重复prepare已验证拒绝覆盖，文件SHA不变；静态来源检查通过58个Python文件。

本地没有原global_10800.pkl、已生成图缓存或torch，未核对实际旧总量/划分，也未执行torch collate；这些检查的通过证据来自用户回传的上述服务器PASS，详见progress_and_validation.md。未新增⑪预测总量/累计输出、⑬损失/训练，既有①—⑦/⑨/⑩模型源码不变。
