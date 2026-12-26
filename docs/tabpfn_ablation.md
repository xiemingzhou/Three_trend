# TabPFN A1 单因素消融

分支 `ablation/tabpfn-a1-no-structure-stats` 直接基于 `3b581d8`。规则版本为 `no-structure-stats-v1`。

参考表和查询表同时删除 `depth`、`parent_lag_seconds`、`is_root`、`parent_degree`、`width`、`unique_user_ratio`。原有局部与全局结构向量仍保留。用同一窗口 G3 的 `spec.features.columns` 核对列名、顺序及六列差值。PCA 秩随数据变化，不能直接按固定总列数判定。

## 启用与核验

保留同窗 G3 的数据、权重和训练参数。以下均为追加或替换的参数片段，`<root>` 对应下表的独立运行目录。

- `tools/prepare_tabpfn_events.py` 的 `stats`、`probe`、`extract` 均传 `--tabpfn-variant a1`。提取使用 `--output <root>/cache`，同一目录仅允许一个写入进程。
- `tools/train_trends.py` 训练和续训、`tools/compare_prior_inference.py` 独立复评均传 `--event-encoder tabpfn --tabpfn-variant a1 --tabpfn-cache <root>/cache`。首次训练使用 `--output <root>/run`，续训改用 `--resume <root>/run/last.pth`。日志和复评结果分别放入 `logs/` 和独立的复评目录。
- TabPFN 模式省略变体时走原 G3。消融需要重新提取。查阅 `manifest.json` 的 `spec.inputs.audit` 和 `run_id`，再核对训练报告的 `data_identity.tabpfn_events` 及复评报告的 `data_identity_checked.tabpfn_events`。中断后使用相同配置和未发布的原目录续提，完成后禁止覆盖。

## 首轮运行清单

| 观测 → 预测 | 运行目录 | G3 测试 MSLE |
| --- | --- | ---: |
| Twitter 3h → 72h | `outputs/a1/twitter-3h-72h/seed7/run01` | 0.837770 |
| 微博 0.5h → 24h | `outputs/a1/weibo-0.5h-24h/seed7/run01` | 2.486201 |
| Hashtag 1d → 28d | `outputs/a1/hashtag-1d-28d/seed7/run01` | 3.740758 |

K8、种子 7、五折、六个时间箱、每组最多 10,000 行。按验证集 MSLE 选模。核对测试级联 ID 和真实标签后，记录测试 MSLE、log MAPE、最佳轮次和耗时。消融 MSLE 减去同窗 G3 的值为正时表示误差增大。单种子结果只用于初步判断。

## 本地验证

在仓库根目录运行 `python -B -m unittest discover -s tests -p test_tabpfn_events.py -v`。集成测试使用合成数据和模拟的 192 维 TabPFN 输出，实际运行下游 CPU 训练、续训与独立复评。真实权重及 GPU 提取另行验证。
