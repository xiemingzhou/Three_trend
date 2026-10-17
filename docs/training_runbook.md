# ⑬监督、变分损失与独立训练入口

本轮接入真实⑫标签训练，复用已验收①—⑦/⑨—⑫。新增model/objectives.py、training/config.py、training/engine.py、tools/train_trends.py和tools/validate_training.py；原train.py仍为历史MMCas基线，既有模型/ODE/编码器不改。新Twitter全量图缓存尚未生成；以下均使用同源原38条样例及原27/6/5划分，沿用原传导式图设置，仅用于工程闭环，不构成预测效果结论。

2026-10-17小样例服务器验收已通过：用户回传731e4855f14b370b127d2f6c028009020e7da59d、torch 2.7.1+cu128、CPU，两路线各3步真实标签更新和1步续训对照PASS，6条验证只用先验，当时测试未评估。报告outputs/training_validation_z4d0ty8u/report.json；回传保存在training_small_validation_20261017.json。随后完整样例训练也已回传成功，见下节，无需重跑小样例验收。

## 完整样例框架服务器验收已完成

2026-10-17用户回传8392691340ca6f04bda74a7e2bd3a19090bc478d、torch 2.7.1+cu128、CPU。结果目录outputs/framework_c3u63O，两路线先训练1轮且跳过测试，再从各自last.pth恢复到累计2轮，并加载验证集选出的best完成测试。最终均status=COMPLETE、task_training=true、real_target_supervision_performed=true；每轮27条训练/14次更新，验证6条，最终测试5条且posterior_used=false、test_used_for_selection=false。两条路线任务配置及数据指纹一致。

| 路线 | 两轮验证总量log2 MSLE | 最佳轮次（日志从0计数） | 测试总量log2 MSLE | 测试分箱log2 MSE | 测试总量MAE |
|---|---|---|---|---|---|
| deterministic | 1.296606 → 1.356872 | 0 | 0.410297 | 0.894105 | 2.997238 |
| variational | 2.103054 → 1.654001 | 1 | 0.316115 | 0.987585 | 3.297692 |

已对回传JSON自动核查两轮/每轮步数、27/6/5划分、恢复路径、验证最优轮次、数据指纹、有限数值及按权重组合的训练目标。证据保存在training_framework_validation_20261017.json，包含最终报告和两轮日志。按已核对训练入口，完成测试报告前会严格加载best并写test_predictions.json；本次未独立访问服务器checkpoint或读取逐条预测文件，不额外声称已对它们重新执行数值审计。

本次达到“原38条样例上所选路线的大框架跑通”终点：①—⑦ → ⑨/⑩ → ⑪ → ⑫/⑬ → 验证选模 → 测试。按用户约定，下一步讨论代码语义、设计合理性和bug；不自动扩展数据或增加模块。2轮/5条测试不支持预测增益或两路线优劣结论。

待审查现象：变分路线训练平均gaussian_kl由0.321758升至59.516630，第二轮其加权贡献约0.059517；末批裁剪前梯度范数116.151680。默认裁剪阈值为5，日志是裁剪前值，因此超过5不代表裁剪失效；单个末批不能代表整轮梯度。当前没有NaN/Inf或异常中断，不能仅凭这两项判定实现bug。Dataset创建Tensor的性能警告仍存在，属于图缓存加载的性能问题。本次只记录证据，未据测试指标改模型或调参。

## 损失

⑩：L=pop+bin_weight*bins。pop=mean((log2(1+预测总量)-log2(1+真实总量))²)，bins为同样log2空间逐箱MSE，均与参考multitrend_reference.losses表达式AST一致。总量始终取分箱之和，不新增总量回归头；原get_msle不改。新损失要求总量双方[B]，拒绝[B,1]广播；标签保持原始整数计数，验证分箱/总量/累计一致后detach并转换为预测dtype/device。零标签合法。

⑨：在同一次variational_terms返回的prior_path上计算上述pop/bin，再加入gaussian_kl、terminal_alignment、posterior_reconstruction、prior_reconstruction四项。保留先验/后验重参数采样、KL(q||p)、终点对称softmax KL及双轨迹重构；不对只在训练可用的后验输出施加主预测任务损失，不重复编码或另采先验。训练每批各采一条先验/后验路径；评估仅先验，多次采样后取计数空间均值。

| CLI参数 | 默认 | 含义 |
|---|---|---|
| --bin-weight | 1 | 分箱log2 MSE |
| --gaussian-kl-weight | 0.001 | 高斯KL(q||p) |
| --terminal-alignment-weight | 0.001 | 终点隐状态对齐 |
| --posterior-reconstruction-weight | 1 | 后验log累计轨迹重构 |
| --prior-reconstruction-weight | 1 | 先验log累计轨迹重构 |

pop权重固定1。后四项仅用于⑨；所有权重允许有限非负值，0用于显式消融。默认只是工程起点，不是学长指定或调参结论。高斯KL保留按隐维度求和/按批平均的源尺度，重构为按元素平均；训练日志逐项报告未加权值，不能以各权重为1推断尺度平衡。暂不启用ConCat unvalidated_loglik/TPP NLL，不把零占位当真实似然。

## 训练与评价协议

当前任务从⑫sidecar读取To=10800/Tp=86400/K=6及等宽边界。模型和数据使用同一config，标签/粉丝SHA及原global总量继续核对。输入特征按旧验证方式转float32；目标只在损失或单独后验接口进入。ConCat的ActNorm首次统计从TRAIN观测样例初始化，避免首个验证批改变模型，也避免首次B=1的方差问题。

训练为单设备AdamW、固定学习率，默认lr=0.001/weight_decay=1e-6、梯度裁剪5、batch_size=2、epochs=2；全部为样例工程起点。原始batch大小可变，日志按样本数汇总，不丢弃最后B=1批。没有迁入旧test每epoch评估的流程。

每轮只评验证集，用先验总量log2 MSLE选择best和早停（默认patience=10）。评估另报告逐箱log2 MSE、原始总量MAE及pop+bin_weight*bins。⑨后验/变分训练目标不参与验证选模；先验噪声由seed和原始级联ID确定，与标签无关，跨轮复用同一采样以减少选模噪声。固定种子不保证跨硬件/批处理数值逐bit一致。测试集仅在选定best后评估一次，可用--skip-test跳过；禁止据测试结果调参。

## 先运行⑬数值验收

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_training.py \
  --target-cache data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl \
  --graph-data mmcas_Twitter \
  --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --steps 3 --eval-samples 3 --device cpu
```

这次与之前平方诊断不同：两条路线实际读取真实标签、使用真实任务损失更新。只训练27条中选出的两条不等长样例，交替B=2/B=1；默认3步，再比较一次不中断/重加载的第4步。验收手算loss/解析梯度、参考目标同值、拒绝广播/坏标签、监督不反传入标签、各参数组更新；严格恢复模型+优化器+Python/NumPy/torch/loader RNG后比较续训loss、参数及优化器状态。随后对6条验证样例进行仅先验评估并重复检查、修改验证标签验证预测不变；不评测试集。

输出outputs/training_validation_*/report.json与两路线checkpoint。报告task_training=true、real_target_supervision_performed=true，但full_dataset_training=false、effectiveness_claim=false；真实标签训练检查不等于全量样例训练或模型效果已验证。验收采用默认权重，关闭所有生成项的消融不属于这条参数组更新断言的范围。

## 完整样例训练

### 当前下一步：把样例上的完整框架跑通

以下保留本次已成功运行的服务器命令。执行前⑬真实标签小样例更新已通过：两条路线各训练2条级联，做过3步更新及1步恢复对照。本次使用现有完整27/6/5划分，核查真正的逐epoch训练入口，无需重复小样例检查。

本轮终点是：①—⑦编码和融合 → ⑨/⑩预测 → ⑪输出汇总 → ⑫真实标签 → ⑬反向更新 → 验证集选best → 选定模型的测试输出，整段连续运行成功。每条路线先训练1轮且跳过测试，再从last.pth恢复至累计2轮，最后评估所选best一次。这样同时检查完整CLI的epoch边界恢复；此前小样例恢复对照已检查优化器/RNG数值一致性，本次不重复该对照。

在服务器已有xmz_concat环境中执行以下整段Bash。子shell中的set -e使任意一次失败就停止后续步骤；各次运行创建新目录，不覆盖已有结果。两条路线依次运行，每个子进程限制CPU线程数为1。

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git status --short
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD

(
  set -e
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  mkdir -p outputs
  run_root=$(mktemp -d outputs/framework_XXXXXX)
  printf '本次结果目录：%s\n' "$run_root"
  common_args=(
    --target-cache data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl
    --graph-data mmcas_Twitter
    --follower-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl
    --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl
    --batch-size 2 --eval-samples 4 --device cpu
  )
  for route in deterministic variational; do
    python -u tools/train_trends.py --route "$route" "${common_args[@]}" \
      --epochs 1 --skip-test --output "$run_root/$route"
    python -u tools/train_trends.py --route "$route" "${common_args[@]}" \
      --epochs 2 --resume "$run_root/$route/last.pth"
  done
  printf '四次训练命令执行完成，请核查结果：%s\n' "$run_root"
  for route in deterministic variational; do
    printf '\n%s 最终报告与逐轮日志：\n' "$route"
    cat "$run_root/$route/report.json"
    printf '\n'
    cat "$run_root/$route/history.jsonl"
  done
)
```

回传上述最终报告和逐轮日志；若报错，先回传完整异常及打印的结果目录，不必重新开始整段。报告应显示两路线均COMPLETE、completed_epochs=2、train_cascades=27、valid_cascades=6，test非空且cascades=5；history应各有epoch=0和1两行，每轮optimizer_steps=14（B=2，末批B=1）。best_epoch应对应两轮中最低验证pop，测试不参与选模。还要检查best.pth、last.pth、test_predictions.json存在，预测分箱/总量/累计字段符合既定接口。数值指标是否改善不作为这次工程通过条件。

本段命令现已由用户执行并回传，核查结果见本页服务器验收记录，不必重跑。当前暂停增加模块和扩展数据，先讨论方法假设、损失权重、数据协议、源码适配，以及运行中暴露的bug。当前可称“原38条样例上的所选路线完整框架已跑通”，不能称新Twitter全量训练已完成或模型效果已验证。⑧CasFT未选择，不属于本次闭环终点。

验收通过后可分别训练原27条训练样例。建议先⑩再⑨；初次调试可加--skip-test，仅看训练/验证，配置确定后再做最终测试。以下使用Bash变量减少路径重复，不需要复制或重建数据。

```bash
target_path=data/mmcas_Twitter/future_to10800_tp86400_k6_v1.pkl
follower_path=data/mmcas_Twitter/follower_to10800_l6_v1.pkl
global_path=/mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/train_trends.py --route deterministic \
  --target-cache "$target_path" --graph-data mmcas_Twitter \
  --follower-cache "$follower_path" --global-cache "$global_path" \
  --epochs 2 --batch-size 2 --eval-samples 4 --device cpu --skip-test

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/train_trends.py --route variational \
  --target-cache "$target_path" --graph-data mmcas_Twitter \
  --follower-cache "$follower_path" --global-cache "$global_path" \
  --epochs 2 --batch-size 2 --eval-samples 4 --device cpu --skip-test
```

新运行默认创建outputs/train_<route>_<随机ID>/，也可--output指定不存在的新目录，禁止覆盖已有目录。保存run_config.json、history.jsonl、best.pth、last.pth、report.json；不跳过测试时另存test_predictions.json。每轮log包含全部任务损失项、验证预测指标和最佳epoch。没有要求少量随机训练步必然降loss；检查通过也不表示有预测增益。

## 断点续训

--resume指向同次运行的last.pth，--epochs表示累计希望训练的轮数。例如原来2轮，改为--epochs 4并提供同一路线/数据参数。必须使用原输出目录（默认从last.pth父目录推断），保持batch/lr/decay/clip/seed/eval采样/权重、route/model/task/data SHA和设备一致；修改实验设置应新建运行。需要同目录best.pth。只支持epoch边界恢复，不声称恢复被中断的批次进度。

checkpoint保存模型、优化器、轮数、best/stale/history、任务与数据指纹、Python/NumPy/torch/loader RNG及使用的CUDA设备RNG；CPU不读取GPU RNG。继续训练时在模型/优化器恢复后恢复随机状态。未启用学习率调度，因此无遗漏的scheduler状态。best/last采用同目录临时文件原子替换，保留选择状态。跨设备续训不视为精确恢复，当前直接拒绝设备变化。

## 本地验证边界

本地31项纯数据/配置测试通过（原27项加4项权重/模型配置检查）。本地缺torch/PyG/torchdiffeq，未执行新增神经数值脚本；loss/真实小样例训练/优化器与RNG恢复的数值通过证据及完整样例训练成功证据均来自用户服务器回传。本地另核查了完整回传JSON的日志一致性。本次只更新文档和证据，无需重复模型测试。原38条只用于管线与拟合检查，不承担论文效果结论。
