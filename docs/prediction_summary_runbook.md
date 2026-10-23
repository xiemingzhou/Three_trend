# ⑪统一预测总量与累计新增轨迹

## 已退出当前实现（2026-10-23）

旧⑪预测分箱求和与逐段累计输出已按组会要求删除。下方命令、接口与PASS只对应历史版本，不应在当前main运行。当前直接输出popularity，见[当前接口](requirements_and_interfaces.md)及[训练说明](training_runbook.md)。历史验证结果保留，不代表新版自动通过。

## 历史记录（以下按原阶段保留）

当前范围仅⑪：复用已验收①—⑦/⑨/⑩，新增共享的无参数读出。⑫真实标签和数据接入已通过服务器验收；⑬任务损失/训练未实施，train.py不变。⑫标签中的future_increment/future_cumulative是监督，本页total/cumulative_increment是预测，名称与用途分开。

服务器验收已通过：用户回传63c84aa6540c97a10856b00c7a7b6bbd44eb4458、torch 2.7.1+cu128、CPU，两路线均PASS；⑨采样3次，对齐27条训练记录、检查2条不等长样例。报告outputs/prediction_summary_validation_7uml3ypi/report.json。历史checkpoint均未提供，仅验证本轮保存/严格重加载；task_training=false、real_target_supervision_performed=false。本次文档记录无需重跑。

## 计算和接口

model/prediction.py::summarize_bins来源multitrend_reference.py::MultiTrendHead的sum/cumsum。两条表达式AST一致；新增输入/溢出检查，不增加可学习参数或buffer。接受有限非负浮点bins[B,K]或采样bins[M,B,K]，保持原始bins、梯度、dtype/device。total=bins.sum(-1)，cumulative_increment=bins.cumsum(-1)。不取整、不再逆log、不加观测转发数。

例如bins=[2,3,0,4]，total=9，cumulative_increment=[2,5,5,9]。累计量从To之后开始，K个未来箱右端点；To处隐含0，不额外在该字段前加一列。累计末点与总量应在浮点容差内相等；sum和cumsum可能有不同舍入，不强制逐bit相同。合法输入若求和溢出则报错，不静默截断。

| 预测字段 | 形状 | 来源 |
|---|---|---|
| bins | [B,K] | 原有分箱预测保持不变 |
| total | [B] | bins按未来箱求和 |
| cumulative_increment | [B,K] | bins按未来箱前缀和 |
| samples_bins（⑨） | [M,B,K] | 原有先验采样分箱 |
| sample_total（⑨） | [M,B] | 同一次各采样分箱求和 |
| sample_cumulative_increment（⑨） | [M,B,K] | 同一次各采样分箱前缀和 |

⑩模型包装器新增读出，独立DeterministicFutureHead依然返回原tensor，计算不改。⑨在_solve得到原bins后读出，先验/后验path字典也增加total和cumulative_increment；predict的点预测由原samples_bins.mean(0)得到，然后同样汇总。没有另一次采样、没有额外条件编码，也不以对数轨迹均值逆变换替代计数空间均值。

⑨原sample_log_cumulative、sample_trajectory_counts、sample_latent_trajectory诊断保留，含To初始点K+1。统一累计输出以非负bins前缀和定义，原ODE读出只作数值一致性对照，不对累计轨迹再次cumsum。原先验/后验网络和损失分项均不改。

现有state_dict结构不变，已保存旧模型权重可严格加载。⑨逐元素重加载比较需eval并固定noise；eval本身不取消随机采样。旧总量损失get_msle仍不改，⑬再处理[B]与[B,1]的对齐问题。本轮不执行真实标签监督。

## 服务器验收

时间任务读取已验收⑫sidecar的config，不在本脚本重复指定另一套K/To/Tp。该标签与当前图/粉丝原始SHA、原总量及观测数量继续核对。神经验收在27条训练样例中选择两条不等长级联，另测B=1；不称全量模型训练。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_prediction_summary.py \
  --target-cache data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --samples 3 --device cpu
```

可选验证真实旧checkpoint严格加载：在上面命令增加--deterministic-checkpoint outputs/deterministic_validation_10ewgopj/model.pth，以及--variational-checkpoint outputs/variational_validation_rdexmc1s/model.pth。这些路径来自先前用户回传的验收目录；只在文件仍存在时提供。未提供时仅验证本轮配置/state_dict磁盘重加载，不宣称已读取旧checkpoint。

检查：手算[2,3,0,4]总量/累计和导数[5,4,3,2]，全零/K=1、B=1/批次、采样维、dtype/device、拒绝非有限/负值/溢出；两路线真实图接入、⑩bins与原head逐元素一致；⑨采样均值/每采样汇总、与ODE诊断轨迹一致；拒绝未来目标/旧标签无效；汇总梯度传到头、粉丝、观测融合、图编码；磁盘严格重加载。梯度/更新使用汇总值平方的诊断目标，不是⑬任务损失。

输出outputs/prediction_summary_validation_*/report.json、deterministic.pth、variational.pth。本地缺torch/PyG/torchdiffeq，只执行语法/来源AST及既有27项纯数据测试；⑪数值通过证据来自用户回传的服务器PASS，详见progress_and_validation.md。
