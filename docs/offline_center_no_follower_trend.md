# 粉丝趋势分支消融运行命令

消融分支 `ablation/offline-center-no-follower-trend` 从完整组 `feat/two-way-tpp-offline-center` 的 `08bf7ca` 创建。正式训练入口沿用 `tools/train_trends.py`，会写入 `fusion: observed-only`、`include_follower: false` 和实际检索配置。原命令里的 `--fusion observed-follower` 可照常传入。六窗口复用周报中 K=7、Top-30 的完整组输入和配方。Twitter A 1h→72h 的完整组记录于 `6a38b89`，其余五窗记录于 `08bf7ca`。两版本间的改动限于检索导入脚本、文档和测试。

## 一次性部署

以下命令通过 Git bundle 把本地消融分支传到 158。Git 工作区直接位于 `projects/Three_trend_no_follower_trend/`。先在本地 PowerShell 运行。

```powershell
$repo = 'E:/澳大/research/9-mttcas/Three_trend'
$branch = 'ablation/offline-center-no-follower-trend'
$commit = git -C $repo rev-parse $branch
if ($LASTEXITCODE) { throw 'Cannot resolve the ablation branch' }
$bundle = Join-Path $env:TEMP "Three_trend_no_follower_${commit}.bundle"
git -C $repo bundle create $bundle $branch
if ($LASTEXITCODE) { throw 'Bundle creation failed' }
$upload = ssh gpu-158 'mktemp -d /mnt/network_data/personal_space/xiemingzhou/projects/.Three_trend_no_follower_upload.XXXXXX'
if ($LASTEXITCODE -or !$upload) { throw 'Cannot create the upload directory' }
scp $bundle "gpu-158:$upload/"
if ($LASTEXITCODE) { throw 'Bundle upload failed' }
Write-Output "BUNDLE=$upload/$(Split-Path -Leaf $bundle)"
ssh gpu-158
```

在 158 上执行以下 Bash。这个代码目录通过 NFS 供三台服务器使用。缓存软链接采用相对路径，能够随项目使用各机器的挂载前缀。

```bash
(
  set -euo pipefail
  PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
  EXP="$PROJECTS/Three_trend_no_follower_trend"
  BRANCH=ablation/offline-center-no-follower-trend
  read -r -p '粘贴上一步 BUNDLE= 后的完整路径: ' BUNDLE
  [[ "$BUNDLE" == "$PROJECTS"/.Three_trend_no_follower_upload.*/Three_trend_no_follower_*.bundle ]]
  [[ -f "$BUNDLE" && ! -e "$EXP" && ! -L "$EXP" ]]
  EXPECTED=${BUNDLE##*/Three_trend_no_follower_}
  EXPECTED=${EXPECTED%.bundle}
  git clone --branch "$BRANCH" --single-branch "$BUNDLE" "$EXP"
  cd "$EXP"
  [[ $(git branch --show-current) == "$BRANCH" && $(git rev-parse HEAD) == "$EXPECTED" ]]
  for graph in twitter_A_images_o3600_p259200 twitter_A_images_o10800_p259200 \
      hashtag_o86400_p2419200 hashtag_o259200_p2419200 weibo_o1800_p86400 weibo_o3600_p86400; do
    [[ -d "$PROJECTS/Three_trend_cache/data/$graph" ]]
    ln -sT "../../Three_trend_cache/data/$graph" "data/$graph"
    [[ "data/$graph" -ef "$PROJECTS/Three_trend_cache/data/$graph" ]]
  done
  mkdir -p outputs/deployment
  ARCHIVE="outputs/deployment/${BUNDLE##*/}"
  mv -- "$BUNDLE" "$ARCHIVE"
  git remote set-url origin "./$ARCHIVE"
  rmdir -- "${BUNDLE%/*}"
  git status --short --branch
  git log -1 --format='%H %s'
)
```

## 启动一张卡的队列

按实际选卡登录 `ssh gpu-158`、`ssh gpu-151` 或 `ssh gpu-139`。在 Bash 执行下列命令，按服务器设置 `SERVER`，查看 `nvidia-smi` 后输入空闲的物理卡号。`WINDOWS` 默认串行跑六个窗口。安排多卡时，给各队列分配互不重复的窗口，每张卡执行一次启动命令。

```bash
(
  set -euo pipefail
  SERVER=158  # 在 151 或 139 上改为相应编号
  case "$SERVER" in
    158)
      PROJECTS=/mnt/network_data/personal_space/xiemingzhou/projects
      TRAIN_PY=/mnt/network_data/personal_space/xiemingzhou/envs/xmz_concat/bin/python
      ;;
    151|139)
      PROJECTS=/mnt/share/personal_space/xiemingzhou/projects
      TRAIN_PY=/mnt/share/personal_space/xiemingzhou/envs/xmz_concat/bin/python
      ;;
    *) exit 2 ;;
  esac
  EXP="$PROJECTS/Three_trend_no_follower_trend"
  cd "$EXP"
  [[ $(git branch --show-current) == ablation/offline-center-no-follower-trend ]]
  [[ -x "$TRAIN_PY" && -z $(git status --porcelain) ]]
  git log -1 --format='%H %s'
  nvidia-smi
  read -r -p '物理 GPU 编号: ' GPU
  [[ "$GPU" =~ ^[0-9]+$ ]]
  WINDOWS=(twitter-1h twitter-3h hashtag-1d hashtag-3d weibo-30m weibo-1h)
  mkdir -p "$EXP/outputs/runs"
  QUEUE=$(mktemp -d "$EXP/outputs/runs/${SERVER}_gpu${GPU}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
  LOG="$QUEUE/queue.log"
  nohup env CUDA_VISIBLE_DEVICES="$GPU" bash tools/launch_no_follower_trend.sh \
    "$PROJECTS" "$TRAIN_PY" "$QUEUE" "${WINDOWS[@]}" > "$LOG" 2>&1 < /dev/null &
  printf 'PID=%s\nLOG=%s\nOUTPUT=%s\n' "$!" "$LOG" "$QUEUE"
)
```

队列在每个窗口的日志中记录完整组提交、检索中心路径、各 split 原始级联数和缓存指纹，再启动该窗口的训练。任一窗口预检或训练失败会停止队列。`QUEUE_COMPLETE` 表示该队列指定的所有窗口均生成了 `report.json` 和 `test_predictions.json`。和同窗口完整组比较 `test.pop` 与 `test.legacy_get_smape`。ΔMSLE 等于消融组 `test.pop` 减完整组 `test.pop`。
