# ⑫真实未来分箱标签

用户确认当前任务：To=10800秒（3小时），Tp=86400秒（根帖发布后24小时），K=6等宽未来箱。边界归前箱，区间为(left,right]；t=To仍属观测，t=Tp计末箱。与粉丝L=6、30分钟观测箱是两套网格；未来每箱12600秒（3.5小时）。

服务器验收已通过：用户回传源码145322b1db113fb629832c206c830f8183a61e1c，prepare及validate的全部38条旧总量一致；train/valid/test分别27/6/5条全部图/粉丝/标签对齐，未来转发分别465/92/45。报告outputs/future_labels_validation_e65w7pwf/report.json，graph integration=True，模型前向和任务训练均未执行。此次文档更新无需重跑。

完整边界（秒）：[10800,23400,36000,48600,61200,73800,86400]。⑨的future_edges直接取标签config['tau_edges']=[1/6,2/6,3/6,4/6,5/6,1]，模型K/To/Tp也从同一config构造，避免标签/模型时间不一致。后续调整时间任务时生成新版本，不复用旧标签。

## 内容和来源

纯数据实现data_processing/future_labels.py；计数窗口与MMCas-AAAI/gen_emb.py中get_max_photo_and_global_graph_and_label一致，分箱/累计定义来自指南3.1节。原图缓存只存总量，因此新建独立pickle sidecar，不重建图特征、不改既有缓存或模型。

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

source存原始文件路径、SHA256、bytes；config存To/Tp/K、完整边界、tau边界和各项计数规则，config_sha256防止混用不同任务配置。路径可以随机器变化，来源对齐依据SHA256和bytes。future_cumulative是监督目标，⑨内部需要K+1点时可在前面加0；不代表⑪最终预测累计接口已实现。

## 与图/粉丝数据接入

FutureTargetData(observed_dataset, target_cache, expected_config)包装现有FollowerCascadeData，继续使用其原global映射/划分/时间前缀核查。新增检查标签和粉丝sidecar原始文件SHA及To一致、原始级联ID及根作者一致、完整观测转发数=粉丝event_counts.sum()-1、未来总量=原图总量。缺ID、源不同、任务不同或总量不同均报错，不按行拼接。

future_collate_fn输出原observed字段、target_config以及单独targets字典：future_bin_counts int64[B,K]、future_increment int64[B]、future_cumulative int64[B,K]。model_inputs移除旧cascade_label_data；新目标不进入模型输入。⑬再将需要的标签转为与模型匹配的浮点dtype，调用损失或⑨单独后验入口；本轮不改训练入口。

## 服务器命令

本轮只使用原38条样例的同源原始文件、原图缓存与粉丝sidecar。新全量Twitter不能与这些原图缓存混拼。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD

python -u tools/prepare_future_labels.py \
  --raw /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl \
  --output data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl \
  --observation 10800 --prediction 86400 --future-bins 6 \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl

python -u tools/validate_future_labels.py \
  --raw /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl \
  --cache data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl \
  --observation 10800 --prediction 86400 --future-bins 6 \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl
```

prepare拒绝覆盖已有输出。重跑验收直接使用已有同配置文件调用validate；需要重建时另取v2文件名，两个命令中的路径同步调整，不删除或覆盖旧结果。

prepare先核对global映射与所有旧总量，再写文件；失败不会保存该sidecar。validate使用独立逐区间判断（非生产bisect逻辑）重数全部38条，并核对train/valid/test三个划分的每条图/粉丝/标签连接和批次形状。预期旧划分27/6/5，但以实际映射核查结果为准，不只检查两条神经样例。此脚本仅数据接入，不运行编码器、后验或任务训练。

如只验纯标签，省略graph-data/follower-cache；仍可保留global-cache核对旧总量。新Twitter独立标签可用同命令将raw改为data/twitter/datasets.pkl、output改为data/twitter/future_to10800_tp86400_k6_v1.pkl，并省略旧global-cache；这不会生成全量多模态图缓存，不能宣称全量训练可立即开始。暂不必运行这一大文件操作。

输出outputs/future_labels_validation_*/report.json。回传prepare摘要、validate完整结果及commit。数据pkl和outputs均被Git忽略，不上传数据。

## 本地证据

27项纯数据测试通过，其中17项为本轮标签测试（边界前后、根帖、空箱、重复用户/重复事件、完整记录、ID精度、来源/配置/总量错误）。本地原38条真实数据已生成并独立逐箱重数通过：观测转发250、未来转发602，各未来箱总计[237,113,53,62,70,67]，24小时之后197条记录，无零未来级联。原文件SHA256=0d3deee2981e32707a85f7801e361dfda4741427b971ff73a92b1939e98d68a7，352724字节。配置SHA256=5cbd62e74292439bafae94888d2880aed2faeb78682d6987598412e97a901f94。CLI重复prepare已验证拒绝覆盖，文件SHA不变；静态来源检查通过58个Python文件。

本地没有原global_10800.pkl、已生成图缓存或torch，未核对实际旧总量/划分，也未执行torch collate；这些检查的通过证据来自用户回传的上述服务器PASS，详见progress_and_validation.md。未新增⑪预测总量/累计输出、⑬损失/训练，既有①—⑦/⑨/⑩模型源码不变。
