# Three_trend

⑬已新增独立真实标签训练入口tools/train_trends.py及小样例验收tools/validate_training.py：⑩总量/分箱log2 MSE，⑨在先验路径上追加任务监督并组合四项变分损失；只用验证集选模，测试在选模后评估，支持模型/优化器/RNG断点续训。用户已回传731e485服务器CPU两路线真实标签小样例训练PASS（各3步及1步续训对照），见[⑬监督训练说明](docs/training_runbook.md)。原train.py与既有模型不改；完整27条逐epoch训练仍待运行，尚无效果结论。

⑪已新增共享预测汇总：⑨⑩模型均输出total[B]（未来新增总量）及cumulative_increment[B,K]（从To开始的累计新增）。⑨另有同次采样的sample_total[M,B]/sample_cumulative_increment[M,B,K]；原bins和模型参数结构不变。用户已回传63c84aa服务器CPU两路线PASS，见[⑪统一输出验收](docs/prediction_summary_runbook.md)。

⑫已新增真实未来分箱标签sidecar、来源/总量审计和图/粉丝目标适配器。当前用户确认To=10800、Tp=86400、K=6等宽未来箱，内部边界归前箱；每未来箱3.5小时。本地原38条全记录标签独立重数通过（未来转发602），用户已回传145322b服务器旧总量及全部train/valid/test接入PASS（27/6/5，共38条）；详见[⑫标签验收说明](docs/future_labels_runbook.md)。

⑨已新增VNOIP适配生成器：`from model.variational import build_variational_model`。复用固定ConCat三路编码器，保留先验/后验、ODE及分项变分损失；预测仅用先验，输出非负未来分箱增量。K、未来tau边界和Tp显式配置，不代替⑫标签与⑬任务训练。源码/边界及服务器验收命令见[⑨验收说明](docs/variational_runbook.md)。用户已回传dbb8bd4服务器CPU组件及真实图集成PASS；⑩保留为并列基线。

当前阶段：①—⑦、⑨—⑬在原MMCas样例上已通过对应的小样例工程检查；新Twitter全量粉丝分箱及组件检查也已通过。⑬真实监督更新仅训练2条样例，验证6条；完整27条训练、逐epoch选模流程及新Twitter全量图训练尚未运行。⑫数据接入检查覆盖全部38条。此前⑨⑩的K=6/Tp=86400仅作验收；当前用户已确认其用于⑫任务划分。

下一步的“大框架跑通”终点：两路线在原27/6/5划分上完成逐轮训练、epoch边界恢复、验证选best及最终测试输出，再集中审查实现与bug；不以新Twitter全量训练或⑧CasFT为前置。服务器整段命令见[完整框架样例闭环](docs/training_runbook.md#当前下一步把样例上的完整框架跑通)，尚待执行回传。

⑩入口：`from model.future import build_deterministic_model`，调用`build_deterministic_model(future_bins=K)`；K必填，当前任务K=6。保留非负`bins[B,K]`，⑪追加总量和累计输出。服务器命令见[⑩验收说明](docs/deterministic_runbook.md)。

粉丝本轮数据定义、来源与分步服务器命令见[⑤⑥⑦运行说明](docs/follower_runbook.md)。先处理当前新Twitter粉丝数据，再用原38条样例的同源数据验三路图接入，不能混拼两批级联。`build_upper_encoder(include_follower=True)`构建三路，默认False保留两路消融；时间支路均固定ConCat。

主要入口：`model.trends.GraphObservedEncoder(backbone)`，其中 backbone 是原方式构建的 `MMCas`。参数与原 forward 相同，返回 `graph_z/node_mask/spatial_events/h_obs/interval_integrals/condition/gate_weights`。

`train.py` 仍是保留的原 MMCas 基线入口，不会训练新融合条件。新模型使用tools/train_trends.py；真实标签小样例更新已验收，完整训练和预测效果仍待验证。

服务器已有 `xmz_concat` 环境和特征缓存，可先验证本轮，不重新生成特征或重跑样例训练。以下为服务器 Bash 命令，首次 clone 后执行：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects
git clone https://github.com/xiemingzhou/Three_trend.git
cd Three_trend
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
# data是本仓库数据目录；实际数据单独复制，不建立覆盖整个data的链接。
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u tools/validate_upper.py --data mmcas_Twitter --device cpu
```

验证程序读取既有 `train_t10800_s100.pkl`，不安装依赖、不预处理、不运行训练。GPU 检查需先取得资源，再用 `--device cuda:0`。回传 commit、完整命令和输出/异常。

后续更新前先 `git status --short` 核查服务器临时改动，再 `git pull --ff-only`。私有仓库使用你自己的 GitHub SSH 或凭据管理器认证，不将 token 写入仓库。

详细边界见 `docs/requirements_and_interfaces.md`，来源见 `docs/migration_manifest.md`，证据见 `docs/progress_and_validation.md`。

构建上半部分：`from model.trends import build_upper_encoder; model = build_upper_encoder()`，该支路固定使用ConCat，无时间模块切换参数。额外返回未验证似然及事件前状态，仅诊断，不启用似然损失。提交约定见 CONTRIBUTING.md。
