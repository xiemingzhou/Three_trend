# 帖内属性图双向消息传递

用户根据学长意见授权修改：在一级帖内属性图中，让中心与外围节点双向传递信息。代码最初提交于`feat/prior-popularity-supervision`分支的`6e72747`，说明提交为`bdb8d3f`；2026-11-03按用户明确要求，单独cherry-pick双向图代码及说明到main，并处理对先验监督分支的上下文依赖。main未引入先验最终标量直接监督或后验验证诊断，原训练目标保留。图方向修正不属于《优化方案》第4.1节的损失改动。

## 具体修改

中心节点是每条事件的局部结构特征，外围为全局结构、用户、文本及mask有效的图片特征。原边为`0 -> j`，最终只读取节点0。现在默认补齐`j -> 0`，使属性特征可以汇入中心读出；两级SuperGAT网络本身不增加层数或参数。

实现位于`model/spatiotemporal.py::MMCas.encode_graph`，仅在原属性星形图构边后追加反向边。新增配置`attribute_graph_direction`，可取`outward`或`bidirectional`，通过`build_upper_encoder`及正式工厂传递。CLI参数为`--attribute-graph-direction`，新训练默认`bidirectional`。

二级事件传播图的边、节点读出、图mask、ConCat、粉丝TCN、三路融合、原训练损失、未来ODE和未来标签均保持原样。mask=0图片仍不加入属性图，padding事件仍不生成属性图。图片/文本预编码和现有缓存无需重建。

## 配置与历史兼容

- 运行记录及checkpoint的model_config记录实际方向；检查点从backbone读取方向，不直接写入工厂默认值。
- 缺少该字段的历史v2检查点按`outward`解释。改方向后拒绝直接resume旧目录，避免混用旧best和优化器状态；双向实验使用新目录从头训练。
- 旧权重参数布局不变，方向不能由state_dict自动判断。推理对照工具依据检查点配置显式构建方向，因此旧best仍按单向复现，不会静默变为双向。
- main仅提供图方向参数，不提供`--prior-pop-beta`或`--diagnose-posterior-valid`。联合监督版本及已回传的0.25＋双向实验留在原特性分支，不把该轮指标当作本次main单独双向修正的结果。
- main可用`--attribute-graph-direction outward`复现／续训原单向配置；`bidirectional`用于独立的新运行。先验监督分支的联合训练检查点应留在该分支使用，不能跨目标直接resume到main。

## 检查范围

新增图测试直接检查真实SuperGAT输入：有效图片存在时星形图增加对应节点及双向边，mask=0图片与padding事件不增加节点；二级级联边保持原始方向。另以第一级GNN中心输出作为唯一反向目标，隔离第二级GNN和独立跨模态注意力通路，验证单向时文本/图片无法反馈中心、双向时有非零梯度，缺图和padding图片梯度仍为0。

历史来源检查不再宣称整个图编码与原版完全一致：只明确放行这一块反向边条件，其他原图编码语句仍与原始MMCas逐项比较，参考快照不修改。ConCat、粉丝残差块、未来ODE和预测器的来源检查保持原样。

本次main适配后的本地104项检查中72项通过、32项因缺少PyTorch／PyG／torchdiffeq等神经依赖跳过；80份Python语法和来源检查通过。额外检查确认main的`model/objectives.py`与`model/variational_popularity.py`仍与迁入前一致，先验监督提交不是main祖先。真实消息／梯度检查需在完整神经环境执行；本次未启动完整训练或预处理。

## 服务器操作

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch main
git pull --ff-only origin main
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
mkdir -p outputs
TT_BIDIR_CHECK_LOG="outputs/main_bidir_tests_$(date +%Y%m%d_%H%M%S).log"
nohup python -B -u -m unittest discover -s tests -v \
  > "$TT_BIDIR_CHECK_LOG" 2>&1 < /dev/null &
echo $! > "${TT_BIDIR_CHECK_LOG}.pid"
printf '测试日志：%s\n' "$TT_BIDIR_CHECK_LOG"
tail -n 40 -f "$TT_BIDIR_CHECK_LOG"
```

神经测试应无skip，尤其确认`test_image_preprocessing.py`中的双向中心消息测试、原缺图隔离测试，以及原主任务梯度检查。查看日志时按Ctrl+C只结束tail，后台测试继续。确认日志末尾测试成功后，再手动启动下列训练；本次代码推送不自动启动任务。

```bash
TT_BIDIR_RUN="outputs/twitter_A_images_main_bidir_$(date +%Y%m%d_%H%M%S)"
nohup python -B -u tools/train_trends.py \
  --route variational --graph-data twitter_A_images \
  --global-cache data/twitter_A_images/global_10800.pkl \
  --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
  --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
  --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
  --lr 0.001 --weight-decay 0.000001 --clip-norm 5 \
  --kl-beta 0.4 --mse-beta 0.5 \
  --attribute-graph-direction bidirectional \
  --seed 7 --device cuda:0 --log-every 25 \
  --future-ode-rtol 1e-5 --future-ode-atol 1e-7 \
  --output "$TT_BIDIR_RUN" \
  > "${TT_BIDIR_RUN}.log" 2>&1 < /dev/null &
echo $! > "${TT_BIDIR_RUN}.pid"
printf '输出目录：%s\nPID：%s\n' "$TT_BIDIR_RUN" "$(cat "${TT_BIDIR_RUN}.pid")"
tail -n 40 -f "${TT_BIDIR_RUN}.log"
```

不传旧`--resume`，保留已有单向及联合监督运行。查询进程：`ps -p "$(cat "${TT_BIDIR_RUN}.pid")" -o pid,etime,args`。需停止训练时使用`kill -TERM "$(cat "${TT_BIDIR_RUN}.pid")"`，未完成epoch的更新不会保存，续训以最后完整epoch的last.pth为准。

恢复本次main双向训练时，保留上述原训练参数，将`--output`换成`--resume "$TT_BIDIR_RUN/last.pth"`，输出日志另取新名字；先确认同目录best.pth与last.pth存在。恢复旧单向训练必须明确指定`--attribute-graph-direction outward`并匹配其原始全部训练配置。
