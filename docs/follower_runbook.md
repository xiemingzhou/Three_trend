# ⑤⑥⑦服务器验收

当前代码已接通分箱、TCN、三路融合；本页步骤1/2服务器PASS（源码03926d9），步骤3真实图接入也PASS（源码002f619，27条训练样例对齐、2条不等长样例神经网络验证）。已有同配置缓存不需重建，不因文档更新重复执行。以下不是未来任务训练，不重跑原预处理/BERT/CLIP或原训练。

## 1. 拉取并生成当前新Twitter的粉丝缓存

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat
git rev-parse HEAD
python -m unittest discover -s tests -p 'test_follower_bins.py' -v

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/prepare_follower.py \
  --raw data/twitter/datasets.pkl \
  --output data/twitter/follower_to10800_l6_v1.pkl --bins 6
```

一次完整加载883MB原文件，计算所有级联的完整观测事件粉丝分箱，并输出覆盖率。输出缓存按原始推文ID索引，不改原数据。输出已存在时拒绝覆盖，复用已有同配置缓存或换新文件名。

本轮默认L=6（建议、可配置），To=10800，边界归前箱，含根帖，用户按事件重复计权。3通道是log1p(已知粉丝总和)、log1p(箱内事件数)、属性已知比例；空箱比例设1（没有缺失事件）。缺用户/负值/非有限/非整数计数分别统计，不补造数值；已知总和是部分和，覆盖率明确标识其不完整性。全部属性缺失时TCN返回可学习缺失向量。实际粉丝数是0属于有效属性。粉丝valid是时间箱有效性，空箱/部分缺失箱均有效，仅尾部padding为False。

## 2. 当前新Twitter粉丝分支验证

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_follower.py \
  --cache data/twitter/follower_to10800_l6_v1.pkl --device cpu
```

验证参考因果块数值对照、因果性、padding、空箱末端、全缺失、可变长度，以及新Twitter真实粉丝输入进入三路融合后的参数更新/磁盘保存重加载。此阶段图和观测向量是合成输入；报告graph_integration=null，不称新Twitter完整多模态模型运行成功。

## 3. 复用原38条图缓存，验三路真实接入

原38条图缓存不能按行拼接新24639条级联。用同一原始数据生成专用sidecar，沿用已有全局映射明确级联ID，并核对划分/标签/图截断前缀时间。必须使用原数据本身的用户属性，不偷偷将新数据属性回填到旧级联。

```bash
ls -lh /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl

python -u tools/prepare_follower.py \
  --raw /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl \
  --output data/mmcas_Twitter/follower_to10800_l6_v1.pkl --bins 6

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -u tools/validate_follower.py \
  --cache data/twitter/follower_to10800_l6_v1.pkl \
  --graph-data mmcas_Twitter \
  --integration-cache data/mmcas_Twitter/follower_to10800_l6_v1.pkl \
  --global-cache /mnt/share/personal_space/xiemingzhou/projects/mmcas_stage1/MMCas-AAAI/data/Twitter/global_10800.pkl \
  --device cpu
```

此处graph_integration记录原样例图缓存接入结果，B=1/不等长批次、梯度和磁盘重加载。程序输出独立outputs/follower_validation_*/report.json、fusion.pth，启用图接入还保存encoder.pth。回传完整输出、commit和report.json路径；遇错停在本步骤，不重跑原图预处理。不声称新大数据已有图缓存或图片；未来接新数据完整图分支时需对该同批数据生成/核查多模态缓存，另定范围。

## 入口

`build_upper_encoder(include_follower=True)`创建固定ConCat的ThreeTrendEncoder，forward沿用原图参数，额外接收fans_x、fans_valid、fans_observed；输出额外有z_f[B,64]，gate_weights[B,3]。默认include_follower=False保留已验证两路消融，无旧时间模块切换。三路融合参数在模型初始化时注册，必须在创建优化器前构建。

原train.py仍为历史单值基线，不训练新三路condition。验证中的condition平方目标仅诊断梯度；任务训练、未来标签/头/损失仍未实施。当前数据集属性时间未知按既有协议记录，不宣称严格在线属性可用。
