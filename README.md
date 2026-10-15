# Three_trend

当前阶段：①②③④和图＋观测两路⑦。保留 MMCas 多模态两级图编码，新增有效节点摘要，接入ConCat的终点状态和累计强度积分，接通两路门控条件。粉丝、未来预测头和新训练目标尚未接入。

主要入口：`model.trends.GraphObservedEncoder(backbone)`，其中 backbone 是原方式构建的 `MMCas`。参数与原 forward 相同，返回 `graph_z/node_mask/spatial_events/h_obs/interval_integrals/condition/gate_weights`。

`train.py` 仍是保留的原 MMCas 基线入口，不会训练新融合条件。上半部分目前没有任务损失，因此不能宣称新模型训练完成。

服务器已有 `xmz_concat` 环境和特征缓存，可先验证本轮，不重新生成特征或重跑样例训练。以下为服务器 Bash 命令，首次 clone 后执行：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects
git clone https://github.com/xiemingzhou/Three_trend.git
cd Three_trend
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
# 仅当此处尚不存在 data 时建立链接；已有目录先核查，不覆盖。
ln -s /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data data
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u tools/validate_upper.py --device cpu --temporal concat
```

验证程序读取既有 `train_t10800_s100.pkl`，不安装依赖、不预处理、不运行训练。GPU 检查需先取得资源，再用 `--device cuda:0`。回传 commit、完整命令和输出/异常。

后续更新前先 `git status --short` 核查服务器临时改动，再 `git pull --ff-only`。私有仓库使用你自己的 GitHub SSH 或凭据管理器认证，不将 token 写入仓库。

详细边界见 `docs/requirements_and_interfaces.md`，来源见 `docs/migration_manifest.md`，证据见 `docs/progress_and_validation.md`。

构建上半部分：`from model.trends import build_upper_encoder; model = build_upper_encoder()`，默认ConCat；`temporal_backend="mmcas"`保留原时间模块对照。额外返回未验证似然及事件前状态，仅诊断，不启用似然损失。提交约定见 CONTRIBUTING.md。
