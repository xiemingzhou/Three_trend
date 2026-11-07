# Three_trend

2026-11-07：`feat/vnoip-training-protocol`为完整变分路线新增`--training-protocol legacy_fixed|vnoip_cosine`，默认保留旧协议；新协议采用来源betas=(0.9,0.98)、LR0.002、0 warmup逐更新cosine、默认关闭裁剪。首轮固定3h/24h、50轮、patience10，不改模型／损失或接TPP。新cosine使用v3检查点，旧v2只按旧固定LR恢复；来源审查、验证边界及nohup命令见[训练协议对齐说明](docs/vnoip_training_protocol_20261107.md)。

2026-11-04：观测ConCat ODE能量正则新增`--observed-otreg-strength`参数，默认0.1保留历史行为；与MMCas系数对照时显式传0.0001。实际值写入运行／检查点，旧缺字段按0.1恢复，改变系数需独立新训练。观测容差仍为1e-6，其他损失、图方向和未来精度不变；后台命令见[观测ODE正则参数说明](docs/observed_ode_regularization.md)。

2026-11-03：按用户要求，将此前的双向属性图代码及说明单独cherry-pick到main。一级帖内属性图默认补齐外围到中心的反向边，二级级联图、ConCat、粉丝TCN和三路融合保持原样；历史检查点按单向解释，现有预编码缓存可复用。先验最终标量直接监督及其额外诊断仍保留在`feat/prior-popularity-supervision`分支，本次main未引入；main的后台运行与兼容规则见[双向属性图说明](docs/bidirectional_attribute_graph.md)。

2026-11-02：A版有图与无图运行均已完成16轮早停和最终测试。有图best在epoch=5，验证log2-MSLE为0.857600，测试为0.885550。后续依用户《优化方案》推进，保留GNN、ConCat和粉丝三路结构；本轮先新增E1最佳权重推理对照及原始尺度/分组指标，不改变模型或训练目标。各项修改对应方案章节、服务器命令及验证边界见[优化方案实施记录](docs/optimization_plan_20261102.md)。

2026-10-31：A版图片已下载，用户决定恢复包含图片的完整框架，按`data/twitter_A_images/`独立生成有图缓存并训练；旧无图产物保留。未来累计ODE的失败快照在收紧容差后前向通过，当前默认改为float32、rtol=1e-5、atol=1e-7，精度纳入运行/检查点配置，单调性保护保留；实际反向与长期训练仍待服务器验证，详见[精度调整与重跑](docs/ode_failure_20261031.md#同一快照的数值对照与此次调整)。下方2026-10-30无图路线为前一阶段，不再作为当前有图运行目标。

基于MMCas两级图编码、ConCat观测时间模块和粉丝TCN，融合三类观测表示，再由变分ODE与来源预测器直接预测一个popularity。正式入口为[tools/train_trends.py](tools/train_trends.py)，原MMCas的[train.py](train.py)保留为基线入口。

2026-10-23：组会修订的七步迁移已完成。源码`05b89ac`在服务器CPU上通过真实缓存集成验收：原38条样例按27/6/5划分，训练累计2轮、恢复续训、验证选best、单次先验测试均完成。本次第7步只同步文档和回传记录；[原始结果JSON](docs/scalar_framework_validation_20261023.json)保留被验收的源码版本。

## 当前流程

```text
完整观测记录与既有图缓存
  ├─ MMCas两级GNN → 有效节点平均 → 图摘要g
  ├─ MMCas逐事件多模态表示 → ConCat → 观测状态h及积分Λ
  └─ 观测事件用户粉丝属性 → 分箱 → FollowerTCN → z_f
       g、(h,Λ)、z_f → 三路门控融合c
       c + 观测累计曲线 → 先验p
       c + 观测及真实未来累计曲线 → 后验q（仅训练）
       训练：q趋势 + c → seq_feature/Predictor → popularity
       预测：p趋势 + c → 同一预测器 → popularity
```

真实未来分箱仍用于后验输入和两路累计轨迹重构。最终预测不再由预测分箱求和或逐段累计得到；旧确定性未来头、旧分箱读出及其验收入口已删除。

## 任务与数据

2026-10-30当前数据路线：继续使用A版24639条Twitter，保留GNN、显式关闭图片；A与B版7205条级联ID交集为0，现有图库与A也无交集。新增`gen_emb.py --image_mode=disabled`，不读取图库或加载CLIP，保留事件/文本/用户/图结构；运行记录区分图片模式。源码来源、输入权重边界和服务器分步命令见[无图Twitter说明](docs/twitter_no_images.md)。此处记录实现与用户决定，完整A预处理和训练尚未执行。

- 在根帖后3小时发起预测，popularity表示`(3小时,24小时]`内新增转发事件数，排除根帖。
- 未来K=7，每箱3小时，内部边界归前箱；Tp=根帖后24小时。观测粉丝L=6、每箱30分钟，与未来网格分别配置。
- ODE学习全程累计数量的`log2(1+N(t))`，从根帖时间0积分；读出包含To至Tp的8个网格点，不含初始0点。最终popularity仍是未来新增量，来自独立标量预测器。
- 训练主损失读后验，评价只取一个先验样本；默认`mse_beta=0.5`、`kl_beta=0.4`。预测入口不接收目标。
- 图/粉丝缓存复用，未来标签使用`data/mmcas_Twitter/future_to10800_tp86400_k7_v1.pkl`。数据在服务器单独存放，不提交raw/pkl/checkpoint/outputs。新Twitter粉丝数据不能与旧38条图按行混拼。

## 使用与定位

已有服务器环境`xmz_concat`及数据可继续复用，无须重跑MMCas样例复现。更新代码前核对`git status --short`，再执行`git pull --ff-only`。训练、恢复与验收命令见[训练说明](docs/training_runbook.md)。验收入口会清理临时权重；需要保存训练模型时使用正式训练入口。

| 想查看什么 | 入口 |
|---|---|
| 当前接口、先验/后验、损失及张量含义 | [接口约定](docs/requirements_and_interfaces.md) |
| 真实缓存验收、正式训练及恢复 | [训练说明](docs/training_runbook.md) |
| 七步提交与证据边界 | [进度与证据](docs/progress_and_validation.md) |
| Twitter级联/用户图片目录、URL复用与重新提取 | [图片说明](docs/image_media_inspection.md#图片emb接入2026-10-29用户授权后) |
| 当前A版Twitter无图路线、GNN→ConCat来源和权重说明 | [无图Twitter说明](docs/twitter_no_images.md) |
| A版前三轮训练记录、未来ODE异常及隔离复现 | [ODE异常定位](docs/ode_failure_20261031.md) |
| 复用来源、必要适配及历史SHA | [移植记录](docs/migration_manifest.md) |
| K=7真实未来标签 | [标签说明](docs/future_labels_runbook.md) |
| 粉丝事件分箱与TCN | [粉丝说明](docs/follower_runbook.md) |
| 变分ODE修订与旧路径清理 | [变分说明](docs/variational_runbook.md) |
| 中文commit格式 | [提交约定](CONTRIBUTING.md) |

此次结果只证明样例上的工程闭环。测试集仅5条，MMCas口径MSLE=0.2580、R²=-0.0871，尚不能说明优于MMCas；此次未重训基线。当时属性图消息方向尚未修正；后续双向改动以页首最新记录为准。属性时间与采集完备性仍有限制。

旧确定性及sum/cumsum记录保留在历史文档和Git中，不能继续作为当前运行指南。学长的学生上手指南原件保留，本仓库文档记录后续用户确认的修订。
