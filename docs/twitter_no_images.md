# A版Twitter：保留GNN，显式关闭图片

2026-10-30用户决定：继续使用最初含粉丝属性的A版24639条Twitter数据，先保留GNN、关闭图片。实现提交为`6a9e964`；此页记录实现和后续手动运行方式，不表示已执行全量预处理或训练。B版7205条与原38条样例继续独立保存。

## 数据对应与来源边界

本轮用户回传的只读核对结果：A为925310757字节，SHA256为`7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c`；与`/mnt/share/personal_workspace/xiaoweixi/follower/data/twitter/datasets.pkl`当前字节一致。B为975065341字节，SHA256为`33e78c813b98b6cf5297b077d0aaaef77e8f3b7b720f8a7bcda7df5dfcffedfb`。两者均与历史指纹一致；这追溯到当前文件，不能解释上游采集和筛选过程。

| 数据关系 | 全量级联ID核对 |
|---|---:|
| A / B级联数 | 24639 / 7205 |
| A与B交集 | 0，互不包含 |
| 图库一级目录数 | 17874 |
| A / B与图库交集 | 0 / 3362 |
| B没有同名一级目录 | 3843 |
| 图库同时不属于A、B的目录 | 14512 |

A、B全部根帖为6字段、全部转发为8字段。A有271116个转发、13557个根帖声明媒体；B相应为229521、3195。不能把A称为没有媒体声明的数据。两份用户类型表/属性表各有19905446、21593382项；属性结构只做了抽样，未比较用户表内容。共同ID字段差异均为0是因为没有共同级联，不构成内容一致证据。本次不扩大为所有转发ID或用户ID也无交集。

## GNN事件表示为何进入ConCat

源码依据分为两层，不能混称为原ConCat论文的方法：

1. [原MMCas源码快照](../tools/reference_mmcas.py)的`MMCas.forward`先进行事件属性图和级联图编码，再拼接`spatial_events`，调用`_temporal_logprob(cascade_time_data, spatial_events, mask, t0, t1)`。GNN编码进入时间模块的接线来自这里。
2. 本项目[build_upper_encoder](../model/trends.py)把这个时间模块替换成ConCat的`NeuralPointProcess`；[ConCat源码副本](../model/temporal/concat_neural.py)支持以`spatial_events`作为条件事件输入。该文件与本地`ConCat-main/ConCat-main/model/temporal/neural.py`逐字节一致，SHA256为`b59db60f28a5c9a5c1481c342d7b2244fbf7e1a150e62d0a96b4a0e8122cb6a6`。ConCat原`CombinedSpatiotemporalModel.forward`同样将事件表示传给`temporal_model.logprob`，但这不能证明原ConCat采用了MMCas两级GNN。

因此，“MMCas事件表示→ConCat”是本项目的组合适配，接口上有源码依据；尚无本项目对照实验说明这一组合最优，也未据此声称论文全文已经验证该组合。[来源检查](../tools/check_local_sources.py)比较原MMCas时间模块之前的计算AST及ConCat源码字节；它证明保留/替换边界，不证明建模正确或效果。

## 无图如何处理，以及权重意味着什么

新增`gen_emb.py --image_mode=disabled`，默认仍为`enabled`以兼容既有图片路径。disabled时不扫描photos、不加载或下载CLIP、不编码图片；仍保留根帖、观测转发、时间、用户、文本和传播关系。每事件只保留1个全零兼容槽，`mask_image_data=0`，12项图缓存格式保持不变。原始媒体URL记录不改写，也不把有媒体的事件删除或整条置为padding。

模型使用原有缺图机制，没有新加手工补偿系数：

- **属性图：** 仅为`mask=1`的图片创建节点。无图时没有虚构图片节点，仍保留局部结构、全局结构、用户和文本节点；有效事件仍进入级联图。
- **文本/图片注意力：** `key_padding_mask`屏蔽所有图片槽位。softmax在有效键上归一化；仅有文本时，dropout之前文本键权重为1、图片键权重为0，不会将文本权重分给零图片。输出仍经过原注意力投影，并非直接绕过注意力返回原文本向量。
- **训练随机性：** 原`CrossModalAttention`的dropout=0.8及GNN的既有dropout保持原样。训练时dropout后的某次权重不保证和为1；上面的归一化说明是dropout之前的机制，不能解释为训练阶段恒定文本权重1。
- **三路门控：** 图摘要、ConCat状态/积分、粉丝TCN仍经原投影和softmax门控加权。权重随样本和训练学习，和为1；没有人为指定三路各占三分之一，也不因缺图将整条图分支置零。

ConCat事件输入仍按块拼接，默认维度如下：

| 输入块 | 维度 | 关闭图片后的内容 |
|---|---:|---|
| 两级GNN事件表示`new_cascade_local_feature` | 40 | 保留传播结构和可用的非图片特征 |
| 全局结构表示`new_cascade_global_feature` | 40 | 保留原全局结构特征 |
| 文本/图片注意力`mm_atten_features` | 10 | 只允许文本键参与 |
| 用户属性`cascade_user_feature_extact2` | 10 | 保留用户属性 |

100维仍由ConCat的GRU条件更新使用。40/40/10/10是维度，不是40%/40%/10%/10%的影响权重；三路门控也不是图片贡献分解。图摘要与ConCat共享部分上游信息，不能把门控值直接解释成独立的因果重要性。为保留当前实验可比性，本次不新增分块门控、归一化、独立时间编码器或损失系数。

这样能消除无效图片占位参与计算造成的干扰，但无法恢复缺失视觉信息，也不能保证效果下降为零。无图版本应从头训练并由验证集选择模型；之后有图/无图对照需使用同一份原始数据、划分和任务设置，不能把切换B后效果变化归因于图片。已有属性图消息方向疑点仍未修改，来源一致不等于图方法已验证正确。

## 运行身份与缓存保护

预处理在新目录写`image_preprocessing.json`，记录image_mode、原始SHA256/字节数、To/Tp/max_seq。开始为`IN_PROGRESS`，三个划分都成功后才原子更新为`COMPLETE`。已有此记录或目标缓存时拒绝重跑，防止混合模式及覆盖中断结果；保留目录核查原因，不自动删除。

正式训练自动读取此记录并核对标签原始来源和时间/截断配置；禁图模式还要求加载的各划分图片mask全部为0。记录指纹加入训练数据身份及恢复检查，run_config/report记录模式。旧缓存缺少记录时标为`unrecorded`，不自动认作有图或无图。本次不更改模型参数布局、损失及先验/后验协议。

## 本地验证与待核验边界

使用本机已有bundled Python执行全套86项检查，63项通过，23项因缺少torch等神经依赖跳过；包括新增的两项神经检查，不能把它们写成已通过。禁图实际缓存写入循环由轻量后端替代预训练编码器执行，确认未扫描照片或加载CLIP、保留三个观测事件及其时间/图边/未来标签、12项格式和全零图片mask。来源/语法检查通过：75个Python文件成功解析，原MMCas图计算AST、ConCat来源字节保持一致。保留原GraphWave Python-2语法例外及既有pickle句柄ResourceWarning，不把这些警告称为本轮已修复。

这些夹具检查没有执行真实BERT/图嵌入、A版全量特征或训练；无图数值隔离及训练缓存拒绝的两项神经检查需在已有服务器环境运行。

2026-10-30服务器前置反馈：禁图训练拒绝有效图片槽位的检查通过；图片扰动隔离检查在初始化时因测试使用的`Identity`缺少`hdim`而中断，尚未执行数值/梯度比较。已改为通过生产`build_upper_encoder`创建真实backbone，避免测试替身遗漏时间模块接口；模型、预处理及训练逻辑未修改。PyG distributed弃用警告不是本次异常原因。该项神经检查仍待服务器重跑，不记录为通过。

## 服务器分步运行（由用户手动执行）

先拉取代码并验证；以下测试仅使用临时夹具，不加载预训练模型、不重新复现38条样例、不做真实任务训练：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
python -B -m unittest discover -s tests -p 'test_image*.py' -v
```

应检查两项神经检查没有skip：被屏蔽图片的任意有限值扰动不改变图摘要/ConCat事件输入且梯度为0；禁图训练拒绝含有效图片槽位的缓存。其余检查覆盖无图时不读文件/不调用CLIP、事件/时间/图边/标签及缓存格式、记录完成状态/来源/配置不符的拒绝。它们不替代真实全量提取。

通过后，后续特征提取使用A的独立新目录。下面是准备好的后续命令，不表示已经执行；不要使用B或原38条图缓存。括号内任一步失败即停止，不自动覆盖已有目录：

```bash
(
  set -euo pipefail
  printf '%s  %s\n' \
    7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c \
    data/twitter/datasets.pkl | sha256sum -c -
  mkdir data/twitter_A_no_images
  ln -s ../twitter/datasets.pkl data/twitter_A_no_images/datasets.pkl
  python -u gen_emb.py --data data/twitter_A_no_images/ \
    --observation_time 10800 --prediction_time 86400 --max_seq 100 \
    --image_mode=disabled
)
```

不需要创建photos链接；数据目录末尾`/`仍为原入口拼接要求。此步骤仍会运行NetSMF、GraphWave、BERT和图预处理，内存/耗时尚未测量，不是粉丝缓存已存在就可跳过的步骤。

A的`data/twitter/follower_to10800_l6_v1.pkl`同源同配置时可复用。后续K=7标签应从A生成到独立目录，并与新global映射核对；全量训练启动前再确认这些产物齐全、设备和训练设置。本轮未生成A图缓存/标签、未运行完整预处理或训练，也未证明预测收益。
