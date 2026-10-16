"""Local-only provenance check; requires the original sibling directory."""
import ast
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]
source = root.parent / 'MMCas-AAAI'
failures = []
parsed = 0
for path in root.rglob('*.py'):
    try:
        ast.parse(path.read_text(encoding='utf-8-sig'))
        parsed += 1
    except SyntaxError as error:
        failures.append((path.relative_to(root).as_posix(), error.lineno, error.msg))
assert all(p.startswith('graphwave/utils/') for p, _, _ in failures), failures
rows = []
changed = []
for path in sorted(source.rglob('*')):
    rel = path.relative_to(source)
    target = root / rel
    if not target.is_file() or '__pycache__' in rel.parts or rel.as_posix() == 'README.md':
        continue
    same = path.read_bytes() == target.read_bytes()
    if not same:
        changed.append(rel.as_posix())
    rows.append(f'| `{rel.as_posix()}` | `{hashlib.sha256(path.read_bytes()).hexdigest()}` | '
                f'{"unchanged" if same else "extract encoding; add pooling"} |')
assert changed == ['model/spatiotemporal.py'], changed


def method(path, name):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MMCas')
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name).body


a = method(source / 'model/spatiotemporal.py', 'forward')
b = method(root / 'model/spatiotemporal.py', 'encode_graph')
assert [ast.dump(n) for n in a[:-3]] == [ast.dump(n) for n in b[:len(a)-3]]
assert (root / 'tools/reference_mmcas.py').read_bytes() == (source / 'model/spatiotemporal.py').read_bytes()
reference = root.parent / 'multitrend_reference.py'
assert (root / 'tools/reference_multitrend.py').read_bytes() == reference.read_bytes()
# Check the transplanted causal residual block against the source methods;
# the surrounding follower data semantics are intentionally different.
def class_method(path, class_name, name):
    tree = ast.parse(path.read_text(encoding='utf-8-sig'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
for method_name in ('__init__', 'forward'):
    assert ast.dump(class_method(reference, 'CausalResidualBlock', method_name)) == ast.dump(
        class_method(root / 'model/follower.py', 'CausalResidualBlock', method_name))
def future_layers(method_node):
    return next(n.value for n in method_node.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Attribute) and t.attr == 'future' for t in n.targets))
assert ast.dump(future_layers(class_method(reference, 'MultiTrendHead', '__init__'))) == ast.dump(
    future_layers(class_method(root / 'model/future.py', 'DeterministicFutureHead', '__init__')))
reference_bins = next(n.value for n in class_method(reference, 'MultiTrendHead', 'forward').body
                      if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'bins'
                                                          for t in n.targets))
head_return = next(n.value for n in class_method(root / 'model/future.py', 'DeterministicFutureHead', 'forward').body
                   if isinstance(n, ast.Return))
assert ast.dump(reference_bins) == ast.dump(head_return)
reference_readout = next(n.value for n in class_method(reference, 'MultiTrendHead', 'forward').body
                         if isinstance(n, ast.Return))
reference_fields = {key.value: value for key, value in zip(reference_readout.keys, reference_readout.values)}
summary_tree = ast.parse((root / 'model/prediction.py').read_text(encoding='utf-8-sig'))
summary_function = next(n for n in summary_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'summarize_bins')
summary_values = {n.targets[0].id: n.value for n in summary_function.body
                  if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
for key in ('total', 'cumulative_increment'):
    assert ast.dump(reference_fields[key]) == ast.dump(summary_values[key])
reference_objective = next(n for n in ast.parse(reference.read_text(encoding='utf-8-sig')).body
                           if isinstance(n, ast.FunctionDef) and n.name == 'losses')
objective_tree = ast.parse((root / 'model/objectives.py').read_text(encoding='utf-8-sig'))
objective_function = next(n for n in objective_tree.body if isinstance(n, ast.FunctionDef) and n.name == 'prediction_terms')
def named_values(function):
    return {n.targets[0].id: n.value for n in function.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
for key in ('pop', 'bins'):
    assert ast.dump(named_values(reference_objective)[key]) == ast.dump(named_values(objective_function)[key])
concat_source = root.parent / 'ConCat-main/ConCat-main/model/temporal/neural.py'
assert (root / 'model/temporal/concat_neural.py').read_bytes() == concat_source.read_bytes()
vnoip_source = root.parent / 'VNOIP-main/VNOIP-main/model'
assert (root / 'tools/reference_vnoip.py').read_bytes() == (vnoip_source / 'spatiotemporal_neural.py').read_bytes()
for rel in ('mlp.py', 'TransformerBlock.py'):
    assert (root / 'model/vnoip_source' / rel).read_bytes() == (vnoip_source / rel).read_bytes()
def ode_networks(path, cls):
    return [ast.dump(n.value) for n in class_method(path, cls, '__init__').body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute)
                and t.attr in ('dec_net', 'hidden_net') for t in n.targets)]
assert ode_networks(vnoip_source / 'spatiotemporal_neural.py', 'ODEFunc') == ode_networks(
    root / 'model/variational.py', 'FutureODEFunc')
header = '''# Migration manifest

Local MMCas-AAAI sources, no Git metadata. Copyright headers retained; license file not found, status unconfirmed.

①③ graph/event computations unchanged (AST check). ② adds masked mean after cg_back, including root. Original temporal source unchanged. ⑦ retains standalone MultiTrendHead lines 70-92 projections/log1p integral/gated sum; both two-way ablation and three-way encoder now exist. Original forward prediction retained as historical baseline. ⑩ deterministic head is now extracted; no task loss/labels or ⑪ total/cumsum are added. README describes current project; original requirements are historical inventory, not an install instruction.

⑤ data_processing/follower_bins.py and model/utils/follower_data.py are new implementations for the user-confirmed event-bin semantics. Default L=6, complete observed events, 3 features (log1p known sum, log1p event count, known attribute ratio) are explicit configurable/engineering choices. Sidecars join graph caches via the original global mapping and validate split/label/event-time prefix. No row-based or cross-dataset fallback.

⑥ model/follower.py derives from multitrend_reference.py lines 13-60. CausalResidualBlock methods are AST-identical, verified here; Conv1d projection, dilations 1/2/4, LayerNorm, residual GELU and learned missing embedding retained. Algorithm/interface adaptation: input 5->3, remove snapshot-specific first-three-channel cleaning; valid means prefix time-grid/padding, not attribute availability; read last real time bin including empty bins, all-attribute-missing samples use the missing vector. ThreeTrendFusion retains the source three-way gated sum but omits the future head. Reference snapshot is tools/reference_multitrend.py.

⑩ model/future.py derives from multitrend_reference.py lines 77-93: Linear(hidden,hidden) -> GELU -> Linear(hidden,K) -> softplus, no algorithm change to the prediction calculation. Sequential construction and softplus expression are AST-identical to source, checked here. New interfaces split the head from fusion and register it with the observed encoder. Future K is required, validation K=6 is not a task time-grid decision; no target labels enter the prediction path. Historical cascade_label_data is explicitly discarded. No output sum/cumsum or task objective is implemented. Existing graph/ConCat/TCN/fusion code is unchanged in this stage.

| Source relative to MMCas-AAAI | SHA256 before migration | Action |
|---|---|---|
'''
vnoip_note = '''

⑨ model/variational.py is a VNOIP adaptation, not a full source reproduction. Byte-identical MLP and TransformerBlock snapshots are under model/vnoip_source; tools/reference_vnoip.py is the untouched full source snapshot (import only via AST extraction in validation). ODE hidden/decoder network constructions are AST-identical. Source Gaussian scale mapping .1+.9*sigmoid, reparameterized prior/posterior sampling, Gaussian KL(q||p), symmetric terminal softmax KL, and both log-trajectory reconstruction terms retained. No detached teacher is claimed.

Explicit adaptations: current graph/ConCat/follower condition replaces source spatiotemporal representation; full observed repost-count/time curves replace truncated mask cumsum (root excluded); key-valid attention adapter fixes source hard-coded CUDA/causal masking while leaving the no-mask computation identical; condition projection added, original spatial aggregation/dual time encoder/scalar total predictor omitted. Posterior encodes observed+true-future total count curves in t/Tp; ODE starts at To with zero log2(1+future cumulative count), integrates tau=(t-To)/(Tp-To), then inverse transforms and differences into count-space bins. This changes source full-lifetime trajectory semantics and is recorded as an algorithm adaptation. Stable truncated-normal mean uses erfcx and a 32-level tail continued fraction instead of the source epsilon denominator; ODE derivative shape fixed to [B,1]. Only <=1e-6 negative log increments from solver roundoff are clipped, larger decreases/overflow raise errors. Original cum_seq preprocessing is not copied.

⑨ prediction is prior-only in both train/eval mode; sampling remains stochastic under eval. Explicit fixed noise is supported for reproducible validation. K, future tau edges and Tp are mandatory; To=10800 is a configurable existing observation default. Loss components are exposed separately for synthetic mechanism checks, not connected to a ⑬ task trainer or real ⑫ labels. No ⑪ total output is added. Prior samples are averaged in count space. Existing ①—⑦/⑩ files remain unchanged.
'''
vnoip_hashes = '\n'.join(f'- VNOIP `{rel}` SHA256: `{hashlib.sha256((vnoip_source / rel).read_bytes()).hexdigest()}`'
                         for rel in ('spatiotemporal_neural.py', 'mlp.py', 'TransformerBlock.py'))
labels_note = '''

⑫ data_processing/future_labels.py is new pure-Python target preprocessing, sourced semantically from MMCas gen_emb.py::get_max_photo_and_global_graph_and_label (To < relative_seconds <= Tp, root excluded) and the guide's future-bin definitions. The user now confirms To=10800, Tp=86400, K=6 equal-width bins with internal boundaries assigned to the earlier bin; this supersedes earlier validation-only time-grid notes for current label construction, not past experiment claims. Counts include all supplied repost records regardless of graph max_seq and count repeated users per event; duplicate event IDs fail instead of silently deduplicating/counting twice. No future user attributes are read. Targets are raw integers; no legacy seq/cum_seq transform is copied.

⑫ sidecars are keyed by precise raw cascade IDs and store source SHA256/bytes, full edge config/hash, per-bin counts, future increment, target cumulative sequence and recorded-data coverage limitation. FutureLabelIndex checks source/task identity and count invariants; optional original global-cache audit checks every mapped split/cache ID and legacy total. model/utils/future_data.py wraps the already aligned follower dataset without changing splits; int64 targets live only under batch['targets'], legacy cascade_label_data is removed from model_inputs. prepare_future_labels.py never overwrites an existing output. validate_future_labels.py independently recounts all raw intervals and optionally validates all train/valid/test graph/follower joins. Existing ①—⑦/⑨/⑩ and train.py are unchanged. Target totals/cumulative are supervision, not ⑪ prediction outputs or ⑬ training. Raw events cannot establish complete collection through Tp, and no new split or full-Twitter graph cache is generated.
'''
summary_note = '''

⑪ model/prediction.py extracts the reference MultiTrendHead total=bins.sum(-1) and cumulative_increment=bins.cumsum(-1) readouts; both expressions are AST-identical here. Parameter-free validation accepts finite nonnegative floating [B,K] or [M,B,K], preserves raw bins/storage/autograd/dtype/device, rejects overflow instead of clamping. No inverse log, rounding, observed-count addition or separate total regressor is introduced.

DeterministicTrendModel now adds total[B] and cumulative_increment[B,K] after its unchanged head; the bare DeterministicFutureHead still returns its original tensor. VariationalFutureHead adds these fields to its prior mean prediction and to prior/posterior path dictionaries; sample_total[M,B] and sample_cumulative_increment[M,B,K] come from the same prior samples already used for bins. Sample mean is in raw count space. Original sample_log_cumulative/sample_trajectory_counts/latent diagnostics remain; the unified cumulative output is derived once from nonnegative bins, not another sum over a cumulative trajectory. No module parameters or buffers are added, so state_dict architecture remains unchanged. Existing ⑨/⑩ validators accept and check the new fields; validate_prediction_summary.py checks hand values/derivatives and both real model routes with the audited ⑫ config, optionally strictly loading historical checkpoints. No ⑬ task loss/trainer is added. This current readout supersedes earlier notes saying ⑪ output is absent; those notes describe earlier stages.
'''
training_note = '''

⑬ model/objectives.py retains multitrend_reference.losses' log2(1+total) and log2(1+bin) MSE expressions (AST-identical). Adds strict [B,K]/[B]/[B,K] count/total/cumulative checks and target detach before conversion; legacy get_msle remains unchanged, avoiding its [B,1] expansion in the new interface. VNOIP training applies pop/bin supervision to the existing prior_path and combines its four already migrated terms with explicit weights; no second encoder/prior forward is added, no fixed teacher or causal likelihood is claimed. Defaults bin=1, Gaussian KL=.001, terminal alignment=.001, posterior reconstruction=1, prior reconstruction=1 are engineering starting settings, not tuned/senior-prescribed values. ConCat likelihood is disabled.

training/engine.py and tools/train_trends.py are new independent supervised orchestration. Reuse original graph/follower/label joins and splits; initialize inherited ActNorm on observed TRAIN data only. Validation/test call predict only, using ID-seeded fixed prior noise, and read targets only for metrics; sample means are in raw count space. Model selection/early stopping uses validation prior-only total log2 MSLE; test is evaluated after selection only (or skipped), never each epoch. Source baseline train.py and all existing model/ODE/encoder computations are unchanged.

Training checkpoints store model/optimizer, objective/task/data identities, epoch/validation-selection history, Python/NumPy/torch/loader RNG and the selected CUDA device RNG if relevant; CPU runs do not read GPU RNG. Exact continuation requires the same route/config/data/device and resumes at epoch boundaries. Fresh output directories cannot overwrite existing runs; last/best saves are atomic within the run. tools/validate_training.py tests hand/source losses and gradients, real-target train-mode updates on two original cascades, optimizer+RNG continuation, and prior-only repeatable validation with target perturbation. This is a small task-training check, not full-dataset training or effectiveness evidence. All earlier '⑬ not implemented' notes describe prior stages and are superseded by the current training implementation; numerical server checks still need execution.
'''
(root / 'docs/migration_manifest.md').write_text(
    header + '\n'.join(rows) + '\n\nmultitrend_reference.py SHA256: `' +
    hashlib.sha256(reference.read_bytes()).hexdigest() + '`\n\n'
    '④ added after scope correction: ConCat-main/ConCat-main/model/temporal/neural.py '
    'copied byte-for-byte to model/temporal/concat_neural.py; SHA256 `' +
    hashlib.sha256(concat_source.read_bytes()).hexdigest() +
    '`. MMCas dependencies reused: ConCat container.py/wrappers.py contain unreadable binary bytes, source equivalence unconfirmed; not copied. Readable basic.py dependencies compared byte-for-byte. '
    'Four-output adapter exposes unvalidated_loglik/pre_hiddens for diagnostics only; '
    'J=1, normalized observation time unchanged. No likelihood objective enabled.\n' + vnoip_note
    + '\n' + vnoip_hashes + '\n' + labels_note + summary_note + training_note, encoding='utf-8')
for rel in ('model/temporal/basic.py', 'model/diffeq_layers/basic.py',
            'model/diffeq_layers/__init__.py'):
    assert (root / rel).read_bytes() == (root.parent / 'ConCat-main/ConCat-main' / rel).read_bytes(), rel
report = (f'PASS: {parsed} Python files parsed; pre-temporal encoding AST unchanged; '
          'only migrated model/spatiotemporal.py changed; original snapshot identical.\n'
          f'Unchanged legacy GraphWave Python-2 syntax: {failures}\n'
          'VNOIP source snapshots byte-identical; ODE network construction AST-identical.\n'
          'Step 11 sum/cumsum expressions AST-identical to multitrend_reference.\n'
          'Step 13 pop/bin log2 MSE expressions AST-identical to multitrend_reference.\n'
          'This command checks syntax/provenance only; numerical evidence is reported separately.\n')
(root / 'docs/local_static_check.txt').write_text(report, encoding='utf-8')
print(report)
