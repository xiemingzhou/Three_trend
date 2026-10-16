# ⑨VNOIP未来轨迹适配与验收

后续⑪接口更新：先验预测及内部先验/后验path新增total/cumulative_increment，同次采样还返回sample_total/sample_cumulative_increment；原分箱和ODE计算不变，state_dict结构不变。以下“⑪未实施”是⑨阶段历史范围，当前验收见prediction_summary_runbook.md。⑫真实标签已验收，真实任务训练仍未开始。

本轮实现⑨模块及与①—⑦的接入，保留⑩作为并列基线。没有构造⑫真实未来标签、没有实现⑬任务训练、没有新增⑪总量接口。variational_terms仅暴露⑨必要的分项损失，用合成标签检查后验机制和梯度，不表示真实预测任务已训练。train.py仍是历史MMCas基线。

2026-10-16服务器验收：用户回传dbb8bd430595a2f384a24d41ae687564ce3f8b53、torch 2.7.1+cu128、CPU，组件及真实图集成PASS；同源图对齐27条，神经检查2条。报告outputs/variational_validation_rdexmc1s/report.json。后验使用合成标签，real_future_labels=false、task_training=false。K=6/Tp=86400/等宽网格仍仅作验收配置。此次仅记录结果，无需重跑。

## 接口与数据流

```python
from model.variational import build_variational_model
from model.utils.observed_curve import collate_observed_curves

# 以下均为验收示例，不是正式未来任务配置。
model = build_variational_model(
    future_bins=6, future_edges=[i / 6 for i in range(1, 7)],
    observation_seconds=10800, prediction_seconds=86400)
curve, valid = collate_observed_curves(follower_rows, 10800)
model.eval()
out = model.predict(**observed_batch, observed_curve=curve,
                    observed_valid=valid, num_samples=4)
# bins[B,K]: 原始计数空间中的样本均值
# samples_bins[M,B,K]: 每条采样轨迹的非负分箱增量
```

K、future_edges、Tp必须显式提供。future_edges为未来tau右边界，严格递增、第一项>0、最后一项=1；也支持不等宽未来箱。时间截止Tp相对根帖，必须Tp>To。粉丝L、未来K不要求相等。示例K=6/Tp=86400/等宽划分仅作验收，不视为正式任务设置。

观测曲线observed_curve float[B,S,2]为(log2(1+观测累计转发数), t/To)，observed_valid bool[B,S]为非空前缀mask。起点(0,0)，必须有To终点；同时间多事件允许。取同源sidecar的完整observed_positions_seconds，按时间排序，根帖作为起点但不计转发；重复用户按事件计数，不读取未来事件或属性，不用被max_seq截断的图mask计算完整数量。传入外部曲线时，调用方负责同源/同To，工具本身不能由曲线值证明数据来源。

先验由观测数量曲线编码与当前融合条件c生成；后验仅在variational_terms中由观测+未来累计总转发曲线及c生成。编码时间统一为t/Tp。保留源MLP、聚合token和多头注意力结构，新增有效键mask适配；当前c取代源空间聚合表示，不迁入原VNOIP双向时间编码器，不替换ConCat。

ODE独立使用tau=(t-To)/(Tp-To)，初值r(0)=0，r=log2(1+未来累计新增转发数)。生成隐状态与r，经C=expm1(r*ln2)逆变换、相邻边界差分得到bins。返回sample_log_cumulative[M,B,K+1]、sample_trajectory_counts[M,B,K+1]、sample_latent_trajectory[M,B,K+1,H]供诊断，首点对应To；不把内部轨迹诊断当作⑪最终累计输出接口。输出是非负实数，不四舍五入。数值溢出或明显下降报错，至多1e-6的负log差值视为求解器舍入并截到0。实际数据分布下的尺度和容差仍需真实训练评估。

## 训练与预测分离

forward/predict在train()/eval()下均只使用先验；eval关闭dropout但仍随机采样。num_samples默认1；验证可传noise[M,B,H]固定标准正态噪声。模型不持久化采样随机状态，重加载逐元素比较必须固定noise并使用eval。

预测入口拒绝target_bins/future_bin_counts/seq/cum_seq/label，旧cascade_label_data显式丢弃。variational_terms单独接收原始非负整数计数target_bins float[B,K]并detach；返回未加权loss_terms：gaussian_kl、terminal_alignment、posterior_reconstruction、prior_reconstruction。前两项分别为KL(q||p)和终点隐状态softmax的对称KL；不是固定教师蒸馏。后两项与一致的log2(1+未来累计增量)监督比较。⑬再决定任务损失组合/权重，未启用ConCat似然。

## 来源与修正

源文件VNOIP-main/VNOIP-main/model/spatiotemporal_neural.py，原始MLP/TransformerBlock按字节保留在model/vnoip_source。源ODE网络结构保留；修正dy[B]与y0[B,1]不匹配。截断正态均值改为稳定计算：中间区域erfcx，尾部32层连分式计算Mills比的超额，避免源phi/(1-Phi+1e-6)在负mu尾部返回负增长。不会把Softplus偷偷替换成同一算法。

本支路是适配版本：改变观测表示、根帖计数、完整观测、未来积分窗口和累计量定义；不声称原VNOIP全模型结果复现。原collate的cum_seq错取和不一致变换不迁入。详细SHA与适配边界见migration_manifest.md。

## 服务器运行

复用现有xmz_concat和同源原MMCas样例，不重建图缓存，不重复原训练。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_variational.py \
  --future-bins 6 \
  --prediction-seconds 86400 \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --device cpu
```

只检查生成组件时省略graph-data/follower-cache/global-cache三个参数；组件PASS不等于真实图集成PASS。GPU需先取得服务器资源，再用--device cuda:0。

检查：源同权重ODE网络及未加mask注意力对照；独立数值积分核对截断正态尾部；B=1/批次、K=1/6与不等宽箱；padding不影响输出；先验预测不执行后验；合成目标只影响后验；手算高斯KL；零初值、逆变换与差分一致；adjoint反向/参数更新；固定噪声磁盘重加载。可选真实图检查B=1/两条不等长样例、粉丝影响先验与输出、上游编码不变及梯度传回三路。

输出outputs/variational_validation_*/report.json、head.pth以及集成时model.pth。真实图样例上只验证先验接入；后验监督测试使用合成计数，报告明确real_future_labels=false、task_training=false。回传commit、命令和完整输出。

本地验证状态：语法/来源检查通过，原有10项粉丝数据测试通过。本地没有torch/torchdiffeq，未执行上述神经数值脚本；神经数值通过证据来自用户回传的服务器PASS，详见progress_and_validation.md。
