# 粉丝数据分步核查

先执行tools/inspect_follower.py，一次只加载一个文件。它读取完整pickle（内存可能明显大于文件体积），但只输出受限结构样本，不修改输入、不接入训练。需要已有xmz_concat环境提供pickle对象所需的NumPy等依赖。

原MMCas参考应使用mmcas_stage1/MMCas-AAAI/data/Twitter/datasets.pkl，不能用train_t10800_s100.pkl；后者没有独立的根帖作者原始对应表。

第一步：优先检查data/twitter/datasets.pkl。报告顶层结构、字典键、序列位置、数组形状和有限样本。比较字典键与原MMCas根帖作者字符串/整数ID，浮点ID不自动转换。扫描及结构展开有上限；候选交集不等于用户表，也不代表已确认覆盖率。没有交集不等于全部不匹配，用户ID可能在尚未展开的字段中。

第二步：根据结构报告及学长字段说明，确定cascade_id、root_user_id、publish_time及user_id、followers_count、snapshot_time、available_time、fetch_status的实际字段/位置。数组无字段名时必须获取通道顺序说明，不按数值或文件夹名猜测。

第三步：冻结映射后才编写定向统计：根帖作者匹配覆盖率（唯一作者与级联分别报告）；每用户快照数、不同时间数、粉丝值变化；重复时间冲突、失败采集、真实零、缺失；snapshot_time与available_time的单位/时区/来源。只有单次测量就是静态属性；不同用户的值不是同一用户的趋势。

第四步：逐条级联检查发布前历史与观测截止：网格时刻仅能用snapshot_time和available_time均不晚于该时刻的快照，不能用未来首值回填。先手算一个作者、一个级联的对齐，再统计可用覆盖率。缺少available_time时不能据snapshot_time推断历史可用性，需询问采集者。

报告只能支持“已复制／结构已读／对应已核实／历史可用／模型已接入”中的相应状态。当前只准备了结构核查工具，服务器尚未执行。缺匹配数据时保留现有两路模型；更换数据集需用户确认。
