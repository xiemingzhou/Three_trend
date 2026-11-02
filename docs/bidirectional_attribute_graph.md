# 帖内属性图双向消息传递

用户根据学长意见授权本次修改：在一级帖内属性图中，让中心与外围节点双向传递信息。该修改在`feat/prior-popularity-supervision`分支独立提交；不合并main。它是继先验监督之后的额外图结构修正，不属于《优化方案》第4.1节的损失改动。

## 具体修改

中心节点是每条事件的局部结构特征，外围为全局结构、用户、文本及mask有效的图片特征。原边为`0 -> j`，最终只读取节点0。现在默认补齐`j -> 0`，使属性特征可以汇入中心读出；两级SuperGAT网络本身不增加层数或参数。

实现位于`model/spatiotemporal.py::MMCas.encode_graph`，仅在原属性星形图构边后追加反向边。新增配置`attribute_graph_direction`，可取`outward`或`bidirectional`，通过`build_upper_encoder`及正式工厂传递。CLI参数为`--attribute-graph-direction`，新训练默认`bidirectional`。

二级事件传播图的边、节点读出、图mask、ConCat、粉丝TCN、三路融合、先验监督权重、未来ODE、未来标签均保持原样。mask=0图片仍不加入属性图，padding事件仍不生成属性图。图片/文本预编码和现有缓存无需重建。

## 配置与历史兼容

- 运行记录及checkpoint的model_config记录实际方向；检查点从backbone读取方向，不直接写入工厂默认值。
- 缺少该字段的历史v2检查点按`outward`解释。改方向后拒绝直接resume旧目录，避免混用旧best和优化器状态；双向实验使用新目录从头训练。
- 旧权重参数布局不变，方向不能由state_dict自动判断。推理对照工具依据检查点配置显式构建方向，因此旧best仍按单向复现，不会静默变为双向。
- `--attribute-graph-direction outward --prior-pop-beta 0.25`仍表示只增加先验监督的对照；`bidirectional`配合0.25表示本次双向修正与先验监督共同启用。两者分别记录，不能把联合运行的差异全部归因于其中一个改动。

## 检查范围

新增图测试直接检查真实SuperGAT输入：有效图片存在时星形图增加对应节点及双向边，mask=0图片与padding事件不增加节点；二级级联边保持原始方向。另以第一级GNN中心输出作为唯一反向目标，隔离第二级GNN和独立跨模态注意力通路，验证单向时文本/图片无法反馈中心、双向时有非零梯度，缺图和padding图片梯度仍为0。

历史来源检查不再宣称整个图编码与原版完全一致：只明确放行这一块反向边条件，其他原图编码语句仍与原始MMCas逐项比较，参考快照不修改。ConCat、粉丝残差块、未来ODE和预测器的来源检查保持原样。

本地109项检查中74项通过、35项因缺少神经依赖跳过；80份Python语法和来源检查通过。新增真实消息/梯度及方向记录检查待服务器执行，未启动完整训练或预处理。

## 服务器操作

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch feat/prior-popularity-supervision
git pull --ff-only origin feat/prior-popularity-supervision
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
python -B -m unittest discover -s tests -v
```

神经测试应无skip，尤其确认`test_image_preprocessing.py`中的双向中心消息测试、原缺图隔离测试，以及先验监督梯度检查。通过后可手动训练：

```bash
set -o pipefail
TT_BIDIR_RUN="outputs/twitter_A_images_prior025_bidir_$(date +%Y%m%d_%H%M%S)"
python -B -u tools/train_trends.py \
  --route variational --graph-data twitter_A_images \
  --global-cache data/twitter_A_images/global_10800.pkl \
  --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
  --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
  --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
  --lr 0.001 --weight-decay 0.000001 --clip-norm 5 \
  --kl-beta 0.4 --mse-beta 0.5 --prior-pop-beta 0.25 \
  --attribute-graph-direction bidirectional \
  --seed 7 --device cuda:0 --log-every 25 \
  --future-ode-rtol 1e-5 --future-ode-atol 1e-7 \
  --diagnose-posterior-valid --output "$TT_BIDIR_RUN" \
  2>&1 | tee "${TT_BIDIR_RUN}.log"
```

不传旧`--resume`，保留已有单向运行。若需要继续旧单向训练，必须明确指定`--attribute-graph-direction outward`并匹配原损失权重和其他配置。
