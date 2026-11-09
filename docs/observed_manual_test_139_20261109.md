# 139服务器逐分支加载best补测指南

本次逐组切到原消融分支，固定训练时的commit，严格加载原 `best.pth`，调用该提交的原评估函数补测测试集。模型不再训练，best不重新选择，原日志及检查点不写入。测试集为固定3695条级联，任务仍是观测0–3小时、预测3–24小时新增转发。

旧补测器的逐样本 `1e-6` 复现门槛不用于本指南。手动切分支也可能产生历史预测的浮点微差，切分支本身不会消除数值波动。本次直接评估已冻结的best，通过原提交、检查点元数据、缓存指纹、样本ID与标签、模型状态和原指标函数核对评估身份。

六个原分支的 `tools/train_observed.py` 均没有只评估入口；`--resume`用于恢复训练，并且会写原实验目录。本指南不调用它。下面只评估代码单独放在Git目录外，每次导入当前手动切到的源码，不导出其他提交、不使用旧补测器。

本指南中的139命令由用户手动执行。139路径前缀为 `/mnt/share/personal_space/xiemingzhou`；本次助手仅修改本地文档，没有在服务器写文件或启动程序。

## 一、只准备一次

从本机登录：

```bash
ssh -o BatchMode=yes gpu-139
```

在139设置路径。沿用已有的 `Three_trend_ablation_eval` 作为手动切分支的代码目录，缓存、检查点仍从原项目读取。不要在 `Three_trend` 或 `Three_trend_2` 原训练目录切分支。

```bash
export TT_PROJECTS=/mnt/share/personal_space/xiemingzhou/projects
export TT_CODE="$TT_PROJECTS/Three_trend_ablation_eval"
export TT_DATA="$TT_PROJECTS/Three_trend"
export TT_MANUAL="$TT_PROJECTS/Three_trend_manual_test_20261109"
export TT_PYTHON=/home/xiemingzhou/.conda/envs/xmz_concat/bin/python
export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1

cd "$TT_CODE"
git status --short --branch
git fetch origin
nvidia-smi
mkdir -p "$TT_MANUAL/results"
```

确认旧评估进程已经退出，代码工作区干净，GPU资源可用。两台服务器共享代码目录，同一时刻只在139操作这个评估目录。重新登录时重新设置上述环境变量。

## 二、保存只评估代码，只做一次

整块复制到139终端。脚本保存在 `Three_trend_manual_test_20261109/evaluate_best.py`，不属于任何模型分支，切分支后仍然保留。它只加载当前分支模型、读取固定缓存、运行test和写入新结果目录。

```bash
cat > "$TT_MANUAL/evaluate_best.py" <<'PY'
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

def check(ok, message):
    if not ok:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8*1024*1024), b''):
            h.update(block)
    return dict(sha256=h.hexdigest(), bytes=path.stat().st_size)

code, data, run, output = [Path(os.environ[k]).resolve()
    for k in ('TT_CODE', 'TT_DATA', 'TT_RUN', 'TT_OUTPUT')]
expected_commit, readout, experiment = [os.environ[k]
    for k in ('TT_COMMIT', 'TT_READOUT', 'TT_ID')]
def git(*args):
    return subprocess.check_output(['git', *args], cwd=code, text=True).strip()

check(git('rev-parse', 'HEAD') == expected_commit, 'Current HEAD is not the original training commit')
check(not git('status', '--porcelain', '--untracked-files=normal'), 'Code working directory is not clean')
check(not output.exists() and not output.is_relative_to(run)
      and not output.is_relative_to(data/'data'), 'Output must be new and outside original inputs')
report = read(run/'report.json')
check(report['status'] == 'COMPLETE' and report['route'] == 'observed', 'Wrong training report')
check(report['commit'] == expected_commit and report['readout'] == readout, 'Wrong experiment/commit')
check(report['model_config']['readout'] == readout, 'Wrong model configuration')
check(report['test_skipped'] is True and report['test'] is None, 'Original run already has test results; inspect before proceeding')
input_hashes = {p:fingerprint(run/p) for p in ('best.pth', 'report.json', 'history.jsonl', 'valid_predictions.json')}
sys.path.insert(0, str(code))
os.chdir(data)
import torch
from training.engine import seed_all, dataset, loader
from training.observed import evaluate
from training.observed_config import BRANCH_READOUT
from model.observed_popularity import build_observed_model
from data_processing.future_labels import make_config
check(BRANCH_READOUT == readout, 'Wrong ablation branch')
check(torch.cuda.is_available() and str(torch.__version__) == report['torch'], 'Use original CUDA PyTorch environment')
check(report['device'] == 'cuda:0', 'Unexpected original logical device')
saved = torch.load(run/'best.pth', map_location='cpu', weights_only=True)
check(saved['checkpoint_schema'] == 'observed_popularity_training_v1', 'Wrong checkpoint schema')
for key in ('commit', 'model_config', 'task_config', 'data_identity', 'training_config', 'device'):
    check(saved[key] == report[key], 'Checkpoint/report mismatch: '+key)
check(saved['epoch'] == saved['best_epoch'] == report['best_epoch']
      and saved['best_pop'] == report['best_validation_pop'], 'Not the originally selected best')
check(saved['task_config'] == make_config(), 'Wrong 3h/24h seven-bin task')
check(report['data_identity']['raw_sha256'] == '7f7aaa865c47abe3ca09da0f287535bba90df09d65fa349a5f9eb721d457bd1c'
      and report['data_identity']['raw_bytes'] == 925310757, 'Wrong Twitter A source')
check(saved['training_config']['batch_size'] == 64 and saved['training_config']['max_seq'] == 100,
      'Unexpected original batch size or max_seq')
paths = {**{'graph_'+s:data/'data/twitter_A_images'/f'{s}_t10800_s100.pkl'
            for s in ('train', 'valid', 'test')},
         'global':data/'data/twitter_A_images/global_10800.pkl',
         'follower':data/'data/twitter/follower_to10800_l6_v1.pkl',
         'target':data/'data/twitter_A_no_images/future_to10800_tp86400_k7_v1.pkl',
         'image_preprocessing':data/'data/twitter_A_images/image_preprocessing.json'}
cache_hashes = {}
for key, path in paths.items():
    print('CHECK CACHE', key, flush=True)
    cache_hashes[key] = fingerprint(path)
    check(cache_hashes[key] == report['data_identity'][key], 'Wrong cache: '+key)
cache_stats = {k:(p.stat().st_size,p.stat().st_mtime_ns) for k,p in paths.items()}
seed_all(saved['training_config']['seed'])
device = torch.device('cuda:0')
model = build_observed_model(**saved['model_config']).to(device)
model.load_state_dict(saved['state_dict'], strict=True)
model.eval()
check(sum(p.numel() for p in model.parameters()) == report['parameter_count'], 'Parameter count mismatch')
check(all(p.dtype == torch.float32 for p in model.parameters()), 'Expected FP32 model')
before = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
args = SimpleNamespace(graph_data='twitter_A_images', follower_cache=paths['follower'],
    global_cache=paths['global'], target_cache=paths['target'], max_seq=100, image_mode='enabled')
ds = dataset(args, saved['task_config'], 'test')
check(len(ds) == 3695, 'Wrong test split size')
output.mkdir(parents=True)
print('TEST START', experiment, readout, expected_commit, 'best_epoch', saved['best_epoch'], flush=True)
with torch.no_grad():
    metrics, predictions = evaluate(model, loader(ds, 64), device)
check([(r['raw_cascade_id'],r['target_popularity']) for r in predictions]
      == [(r['raw_cascade_id'],r['future_increment']) for r in ds.rows], 'Test IDs/labels differ from frozen split')
check(all(torch.equal(v.detach().cpu(),before[k]) for k,v in model.state_dict().items())
      and all(p.grad is None for p in model.parameters()), 'Evaluation changed model state or produced gradients')
check(git('rev-parse', 'HEAD') == expected_commit and not git('status', '--porcelain', '--untracked-files=normal'),
      'Code changed during evaluation; do not switch branches before completion')
check({p:fingerprint(run/p) for p in input_hashes} == input_hashes, 'Original training files changed')
check({k:(p.stat().st_size,p.stat().st_mtime_ns) for k,p in paths.items()} == cache_stats, 'Cache changed during evaluation')
metrics['log_mape_unrounded'] = math.fsum(abs(math.log2(r['popularity']+2)-math.log2(r['target_popularity']+2))
    /math.log2(r['target_popularity']+2) for r in predictions)/len(predictions)
result = dict(status='COMPLETE', experiment=experiment, readout=readout, training_commit=expected_commit,
    original_run=str(run), best_epoch=saved['best_epoch'], best_validation_pop=saved['best_pop'],
    checkpoint=input_hashes['best.pth'], training_files=input_hashes, cache_files=cache_hashes,
    task_config=saved['task_config'], model_config=saved['model_config'], test=metrics,
    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(device),
    cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'), optimizer_updates=0,
    parameters_and_buffers_unchanged=True, test_used_for_selection=False)
write(output/'test_predictions.json', predictions)
write(output/'report.json', result)
print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
print('COMPLETE:', output/'report.json', flush=True)
PY
```

缓存核对会读取约2.4GB文件，每组执行一次。没有训练集前向、反向传播、优化器更新或重新初始化已保存的ActNorm状态。目标标签通过原数据加载器对齐，由原evaluate在预测完成后读取。

## 三、每次只选一组

下面六块中每次只复制一块。A1–A5在原 `Three_trend/outputs`，A6在 `Three_trend_2/outputs`。分支名用于手动切换，完整commit用于确认训练代码。

### A1：h_obs

```bash
export TT_ID=A1 TT_BRANCH=ablation/h-obs TT_READOUT=h_obs
export TT_COMMIT=8048c956d33582f4722888aa2becd03eb4ab329c
export TT_RUN="$TT_PROJECTS/Three_trend/outputs/twitter_A_h_obs_train_seed7_20261104_063507"
```

### A2：h_obs＋积分

```bash
export TT_ID=A2 TT_BRANCH=ablation/h-obs-integral TT_READOUT=h_obs_integral
export TT_COMMIT=f66a3a4c8d36703f29129d84b3030067c7cff553
export TT_RUN="$TT_PROJECTS/Three_trend/outputs/twitter_A_h_obs_integral_train_seed7_20261104_143523"
```

### A3：h_obs＋积分＋粉丝TCN

```bash
export TT_ID=A3 TT_BRANCH=ablation/h-obs-integral-follower TT_READOUT=h_obs_integral_follower
export TT_COMMIT=5c88d9ba79f7744d38572d8106142ef306390712
export TT_RUN="$TT_PROJECTS/Three_trend/outputs/twitter_A_h_obs_integral_follower_train_seed7_20261105_022030"
```

### A4：在A3基础上拼接图摘要

```bash
export TT_ID=A4 TT_BRANCH=ablation/h-obs-integral-follower-graph TT_READOUT=h_obs_integral_follower_graph
export TT_COMMIT=fa5065de4059bc7d133ffde4910c24c347052bd8
export TT_RUN="$TT_PROJECTS/Three_trend/outputs/twitter_A_h_obs_integral_follower_graph_train_seed7_20261105_101655"
```

### A5：main上层三路门控，去掉变分未来ODE

```bash
export TT_ID=A5 TT_BRANCH=ablation/main-upper-direct TT_READOUT=main_upper
export TT_COMMIT=e7f426738330c70abee005b91f7056ff06a60be1
export TT_RUN="$TT_PROJECTS/Three_trend/outputs/twitter_A_main_upper_train_seed7_20261105_193343"
```

### A6：门控去掉直接图摘要，GNN→ConCat仍保留

```bash
export TT_ID=A6 TT_BRANCH=ablation/main-upper-no-graph-gate TT_READOUT=main_upper_no_graph_gate
export TT_COMMIT=3241eb1799406e0e55068787ab42fca912ead73e
export TT_RUN="$TT_PROJECTS/Three_trend_2/outputs/twitter_A_main_upper_no_graph_gate_train_seed7_20261107_144406"
```

## 四、切分支并后台补测当前组

上一组必须已经退出并写出 `COMPLETE`，才能切下一组。首次运行时，从本节开始执行即可。

```bash
cd "$TT_CODE"
git status --short --branch
git switch "$TT_BRANCH"
git rev-parse HEAD
echo "EXPECTED=$TT_COMMIT"
```

确认HEAD等于所选组的 `TT_COMMIT`。若远程分支后来新增提交，使用下列命令固定到原训练版本；这是detached HEAD，不移动任何已有分支指针：

```bash
git switch --detach "$TT_COMMIT"
```

确认后启动。每组只有约58个测试batch，无需训练；总耗时还包括读取缓存和模型前向。

```bash
export TT_OUTPUT="$TT_MANUAL/results/${TT_ID}_test_$(date +%Y%m%d_%H%M%S)"
setsid nohup "$TT_PYTHON" -B -u "$TT_MANUAL/evaluate_best.py" \
  > "$TT_OUTPUT.log" 2>&1 < /dev/null &
TT_PID=$!
printf '%s\n' "$TT_PID" > "$TT_OUTPUT.pid"
echo "PID=$TT_PID"
echo "OUTPUT=$TT_OUTPUT"
echo "LOG=$TT_OUTPUT.log"
```

查看进度和结果：

```bash
tail -n 50 "$TT_OUTPUT.log"
ps -o pid,pgid,args -p "$(cat "$TT_OUTPUT.pid")"
```

看到 `COMPLETE: .../report.json` 后，查看指标：

```bash
"$TT_PYTHON" -B - "$TT_OUTPUT/report.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]))
assert r['status']=='COMPLETE'
m=r['test']['detailed']
print('experiment:',r['experiment'],'readout:',r['readout'],'best_epoch:',r['best_epoch'])
print('original valid MSLE:',r['best_validation_pop'])
print('test MSLE:',m['log2']['msle'])
print('test log MAPE:',r['test']['log_mape_unrounded'])
print('test raw MAE:',m['raw']['mae'])
print('test raw RMSE:',m['raw']['rmse'])
print('test raw R2:',m['raw']['r2'])
PY
```

然后回到第三节选择下一组，再执行第四节。不要按测试分数更换best、回退epoch或重训。某组失败时保留日志，先查最后的具体异常；不要用旧训练入口的resume绕过。

需要停止当前任务时，先确认上述ps显示的PGID等于保存的PID，再执行：

```bash
TT_PID=$(cat "$TT_OUTPUT.pid")
kill -TERM -- "-$TT_PID"
```

## 五、回传文件及指标口径

每组新目录包含 `report.json` 和3695条 `test_predictions.json`，旁边是log和PID文件。六组完成后，回传六个结果目录；原训练目录内的report、best、last和历史验证预测均保留。

指标采用当前分支原 `training.observed.evaluate`，其中 `test.detailed.log2.msle` 为全测试集float64重算的 `log2(1+数量)` MSLE，`test.pop` 为原float32按batch累计MSLE。raw MAE、RMSE、R²均在原始转发数量尺度；log MAPE沿用 `log2(数量+2)` 口径，不是原始数量MAPE。

本地已核对六个分支的原入口、模型构建接口、evaluate返回结构、分支名称及训练提交。文档内只评估代码未在服务器执行；完整测试指标由上述139任务生成。
