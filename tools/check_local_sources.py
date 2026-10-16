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
concat_source = root.parent / 'ConCat-main/ConCat-main/model/temporal/neural.py'
assert (root / 'model/temporal/concat_neural.py').read_bytes() == concat_source.read_bytes()
header = '''# Migration manifest

Local MMCas-AAAI sources, no Git metadata. Copyright headers retained; license file not found, status unconfirmed.

①③ graph/event computations unchanged (AST check). ② adds masked mean after cg_back, including root. Original temporal source unchanged. ⑦ retains standalone MultiTrendHead lines 70-92 projections/log1p integral/gated sum; both two-way ablation and three-way encoder now exist. Original forward prediction retained as historical baseline. ⑩ deterministic head is now extracted; no task loss/labels or ⑪ total/cumsum are added. README describes current project; original requirements are historical inventory, not an install instruction.

⑤ data_processing/follower_bins.py and model/utils/follower_data.py are new implementations for the user-confirmed event-bin semantics. Default L=6, complete observed events, 3 features (log1p known sum, log1p event count, known attribute ratio) are explicit configurable/engineering choices. Sidecars join graph caches via the original global mapping and validate split/label/event-time prefix. No row-based or cross-dataset fallback.

⑥ model/follower.py derives from multitrend_reference.py lines 13-60. CausalResidualBlock methods are AST-identical, verified here; Conv1d projection, dilations 1/2/4, LayerNorm, residual GELU and learned missing embedding retained. Algorithm/interface adaptation: input 5->3, remove snapshot-specific first-three-channel cleaning; valid means prefix time-grid/padding, not attribute availability; read last real time bin including empty bins, all-attribute-missing samples use the missing vector. ThreeTrendFusion retains the source three-way gated sum but omits the future head. Reference snapshot is tools/reference_multitrend.py.

⑩ model/future.py derives from multitrend_reference.py lines 77-93: Linear(hidden,hidden) -> GELU -> Linear(hidden,K) -> softplus, no algorithm change to the prediction calculation. Sequential construction and softplus expression are AST-identical to source, checked here. New interfaces split the head from fusion and register it with the observed encoder. Future K is required, validation K=6 is not a task time-grid decision; no target labels enter the prediction path. Historical cascade_label_data is explicitly discarded. No output sum/cumsum or task objective is implemented. Existing graph/ConCat/TCN/fusion code is unchanged in this stage.

| Source relative to MMCas-AAAI | SHA256 before migration | Action |
|---|---|---|
'''
(root / 'docs/migration_manifest.md').write_text(
    header + '\n'.join(rows) + '\n\nmultitrend_reference.py SHA256: `' +
    hashlib.sha256(reference.read_bytes()).hexdigest() + '`\n\n'
    '④ added after scope correction: ConCat-main/ConCat-main/model/temporal/neural.py '
    'copied byte-for-byte to model/temporal/concat_neural.py; SHA256 `' +
    hashlib.sha256(concat_source.read_bytes()).hexdigest() +
    '`. MMCas dependencies reused: ConCat container.py/wrappers.py contain unreadable binary bytes, source equivalence unconfirmed; not copied. Readable basic.py dependencies compared byte-for-byte. '
    'Four-output adapter exposes unvalidated_loglik/pre_hiddens for diagnostics only; '
    'J=1, normalized observation time unchanged. No likelihood objective enabled.\n', encoding='utf-8')
for rel in ('model/temporal/basic.py', 'model/diffeq_layers/basic.py',
            'model/diffeq_layers/__init__.py'):
    assert (root / rel).read_bytes() == (root.parent / 'ConCat-main/ConCat-main' / rel).read_bytes(), rel
report = (f'PASS: {parsed} Python files parsed; pre-temporal encoding AST unchanged; '
          'only migrated model/spatiotemporal.py changed; original snapshot identical.\n'
          f'Unchanged legacy GraphWave Python-2 syntax: {failures}\n'
          'No numerical runtime checks: torch/PyG/torchdiffeq unavailable locally.\n')
(root / 'docs/local_static_check.txt').write_text(report, encoding='utf-8')
print(report)
