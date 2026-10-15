# 已确认范围与接口

2026-10-15：用户更正范围，授权①②③④及两路⑦，接入ConCat；此前只复用原时间模块的确认被替代。粉丝和未来头暂不接入。代码经 GitHub 同步，由用户在服务器运行并回传结果。

本轮实现选择（待服务器核对）：graph_z 取 cg_back 后的第二级级联节点表示，按 mask 做平均，包含根帖；默认 hidden=64，为显式可配置工程参数。节点数为零直接报错。保留原属性图边方向、跨划分全局图、特征偏移、事件截断与图片处理；未修正算法疑点。

| 输出 | 语义与形状 |
|---|---|
| graph_z | 有效级联节点平均，[B,x_dim] |
| spatial_events | 原事件表示，[B,N,2*x_dim+2*y_dim] |
| node_mask | 原节点有效性转 bool，[B,N] |
| h_obs | 原时间模块观测终点状态，[B,H] |
| interval_integrals | 原 Lambda 增加最后一维，[B,1]，不是计数 |
| condition | 两路投影、门控加权和，[B,hidden] |
| gate_weights | 图／观测两路权重，[B,2] |

浮点输出沿用模型 dtype/device；mask 为 bool。缓存时间是根帖相对秒数除以 To，默认 To=10800，积分起终点 0/1。节点顺序和 ID 沿用 Dataset/collate。原 forward 接口仍接收标签，但编码实现不读取其值。根帖保留作观测节点；第三返回值仍是零占位，不作为真实似然。

两路融合是参考三路融合的算法变体：保留图投影、状态与 log1p(积分) 投影；门控从 3 路改为 2 路，删除粉丝及未来计算。无新增 embedding。K、未来损失、粉丝历史、生成路线、严格在线协议均未冻结。

④：build_upper_encoder固定使用ConCat，删除temporal_backend参数，不提供旧时间模块模式。四返回值整理为状态、J=1积分、unvalidated_loglik[B]、pre_hiddens[B,S,H]。S依赖求解读出。原似然包含根帖且使用整段观测图条件，仅诊断，不作为因果TPP损失；时间尺度仍为秒/To，起终点0/1。

最新范围修正：上半部分支路固定ConCat，验证入口也无--temporal开关；原图forward快照只用于验证编码抽取一致性，其时间模块同样使用ConCat（仅适配返回值），不再比较旧时间模块。历史基线train.py不属于该新支路。
