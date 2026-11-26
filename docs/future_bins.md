# 未来分箱数 K

默认 K=7。统一数据准备和两路 TPP 启动器接受 `--future-bins`，Bash 启动器读取 `TT_FUTURE_BINS`。直接调用 `train_trends.py` 或 `compare_prior_inference.py` 时，K 由目标缓存决定。显式传入 `--future-bins` 会核对缓存配置。改变 K 后，未来 ODE 输出 To 和 K 个未来右端点，标量头随轨迹宽度调整。从头训练新 K，续训需使用原任务配置。

## 在已有数据上改 K

以下示例在 Three_trend 仓库根目录执行，沿用 Twitter A 1h→72h 的原始样本、图、粉丝与全局映射。生成器用全局映射核对各级联的未来新增总量，分箱仅改变同一个窗口内每箱的计数分布。Weibo 使用原实验缓存目录中的去重后 `datasets.pkl`。

```bash
DATA=data/twitter_A_images_o3600_p259200
K=16
TARGET="$DATA/future_to3600_tp259200_k${K}_v1.pkl"
python -B tools/prepare_future_labels.py --raw "$DATA/datasets.pkl" \
  --global-cache "$DATA/global_3600.pkl" --observation 3600 --prediction 259200 \
  --future-bins "$K" --output "$TARGET"
python -B tools/validate_future_labels.py --raw "$DATA/datasets.pkl" --cache "$TARGET" \
  --global-cache "$DATA/global_3600.pkl" --observation 3600 --prediction 259200 \
  --future-bins "$K"
python -B tools/launch_two_way_tpp.py --dataset twitter --observation 3600 \
  --future-bins "$K" --gpu 0 --dry-run
```
