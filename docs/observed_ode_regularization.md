# 观测ODE能量正则参数与0.0001对照

2026-11-04。根据用户要求，将原工厂写死的0.1改为可配置参数，不直接修改默认值。新实验明确传0.0001；本次仅把系数参数化，未启动训练或预处理。

## 实现和范围

- CLI：`--observed-otreg-strength`，默认0.1，允许0及有限非负数。拒绝负数／NaN／Inf／布尔配置。
- 路径：train_trends → training.model_config／build_model → build_variational_popularity_model → build_upper_encoder → NeuralPointProcess.otreg_strength → ode_solver.energy_regularization。
- run_config／resume_config及checkpoint的model_config保存`observed_otreg_strength`；checkpoint读取实际模型求解器值，而非无条件写默认值。
- 历史v2检查点缺字段按0.1解释，推理对照工具按存储值恢复。0.1与0.0001的model_config不同，训练拒绝跨系数resume；改变系数使用新目录从头训练。
- 不新增网络参数，权重布局不变。不修改原ODE正则公式／自定义反向，不调整未来ODE、GNN、ConCat结构、粉丝TCN、三路融合、数据或显式损失。
- 观测ODE `rtol=atol=1e-6`保留；未来ODE精度仍为`1e-5 / 1e-7`。这是只对齐MMCas能量系数的实验，尚不是所有MMCas超参数对齐。
- main没有先验标量直接监督。这里使用有图＋双向图＋原损失，不传特性分支的prior-pop-beta或diagnose-posterior-valid。

## 验证范围

本地106项检查中73项通过、33项因缺少PyTorch／PyG／torchdiffeq等神经依赖跳过；80份Python语法／来源检查通过。已有GraphWave Python2语法例外和既有ResourceWarning仍保留。

覆盖：历史默认、零系数、非法配置、改变系数导致恢复配置不一致；神经环境另查生产工厂实际传0.0001、checkpoint读取实时值而非默认值，以及真实TimeVariableODE上常数漂移的解析梯度。解析测试检查x(1)=w、E=w²，期望梯度1+2λw，同时正则系数不直接改变forward端点。神经测试本地未执行，不写成已通过。

本次授权来自用户参数对照请求，属于控制实验设置，不宣称是优化方案某章节提出的模型改动。

## 服务器：先更新并后台检查

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git fetch origin
git switch main
git pull --ff-only origin main
conda activate xmz_concat
mkdir -p outputs

TT_REG_TEST_LOG="outputs/observed_reg_tests_$(date +%Y%m%d_%H%M%S).log"
nohup python -B -u -m unittest discover -s tests -v \
  > "$TT_REG_TEST_LOG" 2>&1 < /dev/null &
echo $! > "${TT_REG_TEST_LOG}.pid"
printf '测试日志：%s\n' "$TT_REG_TEST_LOG"
tail -n 40 -f "$TT_REG_TEST_LOG"
```

确认测试结束且无失败／神经依赖skip后再训练；Ctrl+C只退出tail。

## 有图＋双向图、只降正则系数

复用上一次main训练的缓存、seed、batch和其他参数，新建输出目录，不传旧resume：

```bash
TT_REG_RUN="outputs/twitter_A_images_bidir_otreg1e4_seed7_$(date +%Y%m%d_%H%M%S)"
nohup python -B -u tools/train_trends.py \
  --route variational --graph-data twitter_A_images \
  --global-cache data/twitter_A_images/global_10800.pkl \
  --follower-cache data/twitter/follower_to10800_l6_v1.pkl \
  --target-cache data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl \
  --max-seq 100 --epochs 50 --patience 10 --batch-size 64 \
  --lr 0.001 --weight-decay 0.000001 --clip-norm 5 \
  --kl-beta 0.4 --mse-beta 0.5 \
  --attribute-graph-direction bidirectional \
  --observed-otreg-strength 0.0001 \
  --seed 7 --device cuda:0 --log-every 25 \
  --future-ode-rtol 1e-5 --future-ode-atol 1e-7 \
  --output "$TT_REG_RUN" \
  > "${TT_REG_RUN}.log" 2>&1 < /dev/null &
echo $! > "${TT_REG_RUN}.pid"
printf '输出目录：%s\n日志：%s.log\nPID：%s\n' \
  "$TT_REG_RUN" "$TT_REG_RUN" "$(cat "${TT_REG_RUN}.pid")"
tail -n 50 -f "${TT_REG_RUN}.log"
```

启动信息应记录`model_config.observed_otreg_strength=0.0001`、图片enabled、方向bidirectional。标签文件位于no_images目录但与有图数据同源，不需重建缓存。

查询：`ps -p "$(cat "${TT_REG_RUN}.pid")" -o pid,etime,args`。

停止：`kill -TERM "$(cat "${TT_REG_RUN}.pid")"`。未完成epoch不保存；恢复需要本轮同目录best／last、同系数和全部原配置，将output替换为`--resume "$TT_REG_RUN/last.pth"`，日志另取新名字。

比较参照为`twitter_A_images_main_bidir_seed7_20261103_081846`的0.1版本。按预先确定的验证MSLE选best，保留原始尺度和分组指标，不能预先保证降低正则会提升效果。
