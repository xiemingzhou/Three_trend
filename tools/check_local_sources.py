"""Read-only syntax/provenance check against the original sibling sources.

Historical manifests/results are retained as records, never overwritten here.
Numerical/gradient checks are in tests; this command makes no runtime claim.
"""
import ast
import copy
from pathlib import Path


root = Path(__file__).resolve().parents[1]
source = root.parent / 'MMCas-AAAI'
failures, parsed = [], 0
for path in root.rglob('*.py'):
    try:
        ast.parse(path.read_text(encoding='utf-8-sig'))
        parsed += 1
    except SyntaxError as error:
        failures.append((path.relative_to(root).as_posix(), error.lineno, error.msg))
assert all(p.startswith('graphwave/utils/') for p, _, _ in failures), failures


def source_bytes(path):
    # A fresh Windows worktree may check out identical source with CRLF.
    return path.read_bytes().replace(b'\r\n', b'\n')


changed = []
for path in sorted(source.rglob('*.py')):
    rel = path.relative_to(source)
    target = root / rel
    if target.is_file() and '__pycache__' not in rel.parts and source_bytes(path) != source_bytes(target):
        changed.append(rel.as_posix())
assert changed == ['gen_emb.py', 'model/spatiotemporal.py'], changed


def tree(path):
    return ast.parse(path.read_text(encoding='utf-8-sig'))


def class_method(path, class_name, name):
    cls = next(n for n in tree(path).body if isinstance(n, ast.ClassDef) and n.name == class_name)
    return next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)


a = class_method(source / 'model/spatiotemporal.py', 'MMCas', 'forward').body
backbone = root / 'model/spatiotemporal.py'
b_method = copy.deepcopy(class_method(backbone, 'MMCas', '_supergat_features'))
encoder = class_method(backbone, 'MMCas', 'encode_graph').body
authorized_reverse = ast.parse("""if self.attribute_graph_direction == 'bidirectional':
    edge_index_s = torch.cat((edge_index_s, edge_index_s.flip(0)), dim=1)
""").body[0]


class NormalizeAttributeDirection(ast.NodeTransformer):
    count = 0

    def visit_If(self, node):
        if ast.dump(node.test) == ast.dump(authorized_reverse.test):
            assert ast.dump(node) == ast.dump(authorized_reverse), 'Unexpected attribute graph modification'
            self.count += 1
            return None
        return self.generic_visit(node)


normalizer = NormalizeAttributeDirection()
b = normalizer.visit(b_method).body
assert normalizer.count == 1, 'Need exactly the authorized optional reverse-edge block'
# Reassemble the original SuperGAT path across the G0/G3 dispatch.
# Verify both sides of the helper call before comparing the shared readout.
assert ast.dump(b[0]) == ast.dump(ast.parse('from torch_geometric.data import Data, Batch').body[0])
assert ast.dump(b[-1]) == ast.dump(ast.parse('return new_cascade_local_feature, cascade_global_feature').body[0])
expected_dispatch = ast.parse("""
B, N = mask.shape
if self.tabpfn_dim is None:
    if event_embeddings is not None:
        raise ValueError('SuperGAT does not accept cached event embeddings')
    new_cascade_local_feature, cascade_global_feature = self._supergat_features(
        cascade_local_data, cascade_global_data, mask, cascade_user_data,
        cascade_text_data, cascade_image_data, mask_image_data, cascade_pyG_data)
""").body
dispatch = copy.deepcopy(encoder[1])
dispatch.orelse = []  # The new TabPFN branch has no counterpart in MMCas.
assert [ast.dump(n) for n in (encoder[0], dispatch)] == [ast.dump(n) for n in expected_dispatch]
assert ast.dump(a[2]) == ast.dump(ast.parse('_ = t0 + t1 - t0 - t1').body[0])  # unused
expected = a[:2] + a[3:-3]
actual = b[1:-1] + encoder[2:]
assert [ast.dump(n) for n in expected] == [ast.dump(n) for n in actual[:len(expected)]]
assert source_bytes(root / 'tools/reference_mmcas.py') == source_bytes(source / 'model/spatiotemporal.py')
reference = root.parent / 'multitrend_reference.py'
assert source_bytes(root / 'tools/reference_multitrend.py') == source_bytes(reference)
for name in ('__init__', 'forward'):
    assert ast.dump(class_method(reference, 'CausalResidualBlock', name)) == ast.dump(
        class_method(root / 'model/follower.py', 'CausalResidualBlock', name))

concat_source = root.parent / 'ConCat-main/ConCat-main'
assert source_bytes(root / 'model/temporal/concat_neural.py') == source_bytes(
    concat_source / 'model/temporal/neural.py')
for rel in ('model/temporal/basic.py', 'model/diffeq_layers/basic.py', 'model/diffeq_layers/__init__.py'):
    assert source_bytes(root / rel) == source_bytes(concat_source / rel), rel

vnoip_source = root.parent / 'VNOIP-main/VNOIP-main/model'
original = vnoip_source / 'spatiotemporal_neural.py'
assert source_bytes(root / 'tools/reference_vnoip.py') == source_bytes(original)
for rel in ('mlp.py', 'TransformerBlock.py'):
    assert source_bytes(root / 'model/vnoip_source' / rel) == source_bytes(vnoip_source / rel)


def ode_networks(path, cls):
    return [ast.dump(n.value) for n in class_method(path, cls, '__init__').body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute)
                and t.attr in ('dec_net', 'hidden_net') for t in n.targets)]


assert ode_networks(original, 'ODEFunc') == ode_networks(root / 'model/variational.py', 'FutureODEFunc')
head = root / 'model/variational_popularity.py'
for name, offset in (('__init__', 1), ('forward', 0)):
    assert [ast.dump(n) for n in class_method(original, 'Predictor', name).body[offset:]] == [
        ast.dump(n) for n in class_method(head, 'Predictor', name).body[offset:]]


def seq_layers(path, cls):
    return next(n.value for n in class_method(path, cls, '__init__').body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Attribute) and t.attr == 'seq_feature' for t in n.targets))


assert ast.dump(seq_layers(original, 'VNOIP')) == ast.dump(seq_layers(head, 'VariationalPopularityHead'))
for rel in ('model/future.py', 'model/prediction.py', 'tools/validate_deterministic.py',
            'tools/validate_prediction_summary.py', 'tools/validate_variational.py', 'tools/validate_training.py'):
    assert not (root / rel).exists(), rel
print(f'PASS: {parsed} Python files parsed; G0 graph computations match after helper extraction and reverse-edge normalization.')
print('PASS: Source snapshots and ConCat match after line-ending normalization; follower residual block AST; VNOIP ODE networks, Predictor and seq_feature AST.')
print(f'Legacy GraphWave Python-2 syntax retained: {failures}')
print('Read-only source/syntax check only; no numerical claim and no manifest/result files written.')
