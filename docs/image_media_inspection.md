# Twitter图片复用与级联/用户目录核查

2026-10-29：用户授权先验证图片是否重复根帖、目录对应和观测期覆盖，并要求提供脚本，由用户在服务器手动执行。本次新增独立只读工具，不修改gen_emb.py、模型、训练、原始数据或特征缓存。不启动Handoff，不连接服务器执行任务。

## 已有事实与未决事项

- 待查图库布局为photos/级联ID/用户ID/图片序号.扩展名；旁边datasets.pkl为975065341字节、7205条级联，17874个一级图片目录中3362个与它匹配。3362不是有图事件下载完整率。
- 原38条本地MMCas样例中，129条带图观测转发的图片URL列表均与所属根帖相同；这不代表7205条已完成同样验证。
- 已抽查级联1398165408331427843的12个用户目录均可对应事件，5个进入当前观测图、7个只对应3小时后的事件。未来事件目录中的图片可能是原帖图副本，不能直接等同于未来新增视觉内容。
- 当前24639条另一批Twitter数据与图库一级目录仍无交集；本次不更换训练数据，也不混用其粉丝缓存。
- gen_emb.py按推文ID取图的方式与本图库不兼容。递归把整个级联目录分给根帖可能重复计图、混入其他事件；即使图片内容相同，按未来参与者数量重复输入也可能带入未来信息。修正读取逻辑留待核验结果明确后讨论。

## 工具与命令

[tools/inspect_image_media.py](../tools/inspect_image_media.py)只读取原始pickle和图片文件，写一份新JSON；已有输出拒绝覆盖，输出不得放在输入photos目录中。原始pickle必须整体进入内存，完成加载后释放不用的用户表。需要原环境中NumPy等pickle依赖；Pillow用于限量解码，缺失时如实报告未执行，不自动安装。

服务器Bash：

```bash
cd /mnt/share/personal_space/xiemingzhou/projects/Three_trend
git pull --ff-only
conda activate /home/xiemingzhou/.conda/envs/xmz_concat

python -B -u tools/inspect_image_media.py \
  --raw /mnt/share/personal_workspace/xiaoweixi/MMCas/data/Twitter/datasets.pkl \
  --photos /mnt/share/personal_workspace/xiaoweixi/MMCas/data/Twitter/photos \
  --observation 10800 --max-seq 100 \
  --hash-cascades 20 --hash-files 200 --verify-images 20 \
  --output outputs/image_media_audit_20261029.json
```

SHA计算和pickle加载各读取一次原始文件。之后每250条级联打印进度，不需要GPU，不提取BERT/CLIP，不训练。若已有同名JSON，选新文件名保留旧结果。完成后只回传这一份JSON；没有完成之前不预造结果文件。

## 统计范围和读法

| 字段 | 实际检查与限制 |
|---|---|
| source | 原始文件路径、大小和SHA256，供追溯批次 |
| directory_id_intersection | 全量一级目录与原始级联ID的交集；不是下载完整率 |
| url_comparison | 对所有转发、全观测转发和max_seq内观测转发分别统计：无媒体、与根帖URL列表完全相同、集合相同但顺序/重复不同、部分重叠、无精确URL交集、根帖无媒体。URL字符串不同不等于新上传 |
| coverage_and_ambiguity | 全量原始事件中，声明媒体且t<=10800、原记录位置<100的事件是否有非空用户目录；真实空媒体不进入这个覆盖率分母。重复用户、多媒体列表、跨截止用户目录单独记录。不可读目录算未知，不静默算缺失 |
| graph_media_event_nonempty_directory_ratio | 非空目录对应事件数/声明媒体的观测图事件数；不是图片内容正确率或逐张下载完整率 |
| graph_media_directories_zero_based_contiguous | 检查文件stem能否形成0..n-1，及唯一事件用户的文件数量与URL数量；即使吻合也不能证明第j张文件就是第j个URL |
| hash_sample | 预先指定已讨论样例，再按seed=0抽取其他匹配级联，总数最多20；全局最多尝试200个不同文件路径，失败读取也消耗预算。仅根作者在整条级联中只有一个事件、根目录文件数与媒体数相同且文件哈希齐全时作根目录参考 |
| byte_identical_to_root_file | 文件字节与根作者目录某个文件完全一致，支持重复副本解释；不表示所有数据均重复，根文件的URL归属仍有元数据边界 |
| different_bytes_from_root_files | 与根目录文件字节不同；可能是不同内容、压缩、尺寸或格式变化，不直接称为用户新增图片 |
| decode_attempts/decoder_available | 最多20个已成功哈希的文件尝试实际解码；抽样通过不等于全库解码通过 |

没有进行像素相似度匹配或在线图片下载。序号与URL顺序、图片首次可用时间、不同文件是否同一视觉内容，需要下载清单或后续针对性核对。状态AUDIT_FINISHED只表示工具完成统计，不表示数据、预处理或模型验收通过。零计数的某些Counter字段可能省略，按0理解。

## 本地检查及服务器结果状态

本地使用隔离临时夹具检查：同/不同根文件字节、未来重复副本、重复用户跨截止且媒体列表不同、缺图、非连续编号、损坏文件、哈希预算及歧义根作者保护。命令行检查覆盖新JSON输出、已有文件拒绝覆盖、拒绝把报告写进输入photos目录、输入原始文件和图片字节保持不变。夹具使用已有样例JPEG副本，不修改原图片，不做任务训练。

这些是脚本机制检查；服务器7205条全量URL/目录统计及其图片抽样结果仍待用户执行回传。结果收到后在本节追加复核结论，不另建每轮辅助脚本或派生结果JSON。
