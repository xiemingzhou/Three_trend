# ⑩确定性未来分箱预测头

## 已退出当前实现（2026-10-23）

旧⑩确定性未来分箱头已按组会要求删除。下方命令、接口与PASS只对应历史版本，不应在当前main运行。当前直接输出popularity，见[当前接口](requirements_and_interfaces.md)及[训练说明](training_runbook.md)。历史验证结果保留，不代表新版自动通过。

## 历史记录（以下按原阶段保留）

后续⑪接口更新：模型保留bins，新增total[B]和cumulative_increment[B,K]，独立head计算不变；旧验收结果对应当时代码，以下“不输出总量”描述为⑩阶段历史边界。当前K=6/To=10800/Tp=86400等宽已由用户确认用于⑫，⑪命令见prediction_summary_runbook.md。

2026-10-16用户已回传本页服务器PASS，源码ea2421f，K=6仅验证配置；报告outputs/deterministic_validation_10ewgopj/report.json。文档更新无需重跑。正式未来箱边界、标签及任务训练仍未定义。

本轮只实现condition[B,H] -> Linear/GELU/Linear/Softplus -> bins[B,K]。来源为multitrend_reference.py的MultiTrendHead.future及输出非负化；计算不变，抽成独立模块。三路编码器固定ConCat，已有①—⑦不修改。暂不输出total/cumulative_increment，不构造未来标签、不改train.py或任务损失。

K是必填配置，用户确认验证暂用6，不作为正式未来分箱划分。不要把粉丝L=6自动当成未来K，也不从参考示例的8推导正式值。bins为非负实数预测，不四舍五入，不对模型输出再做逆log；头直接以非负计数尺度为输出目标，实际各箱时间含义待⑫定义。

```python
from model.future import build_deterministic_model
model = build_deterministic_model(future_bins=6)  # 本轮验证配置
out = model.predict(**observed_batch)  # 无需未来标签
# out['bins']: [B,6]，其余保留condition、三路权重、z_f和图/ConCat中间量
```

预测入口拒绝target_bins/future_bin_counts/seq/cum_seq/label。兼容旧图批次中的cascade_label_data会被显式丢弃，不传入编码器。旧Dataset为核对split仍会加载历史总标签，不意味着标签进入预测计算。eval()用于确定性验证；若训练模式启用上游dropout，重复forward可能不同，不能以“确定性头”为由要求训练态逐元素一致。

## 服务器验证

复用已通过验收的同源原38条样例缓存和粉丝sidecar，不重建数据。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_deterministic.py \
  --future-bins 6 \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --device cpu
```

验证范围：同权重参考头对照；手算Softplus；K=1/配置K/8及B=1/3；非负有限和无效输入；真实图B=1/不等长批次；无需标签/拒绝目标/兼容标签改变无效；粉丝输入能影响bins；新增头不改变上游编码值；诊断反向/参数更新；磁盘模型配置与state_dict重加载。原图对齐27条训练记录，神经验证选2条，不称全量训练。输出outputs/deterministic_validation_*/report.json及model.pth。

本地缺torch/PyG/torchdiffeq，只完成源码语法/来源AST检查；上述数值验证已由用户在服务器执行并回传PASS。诊断目标为bins平方均值，不是⑬任务损失，不能说明可预测性或学习效果。⑪⑫⑬和生成路线仍未实施。
