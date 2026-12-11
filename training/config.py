"""Pure configuration validation, usable without torch."""
from dataclasses import asdict, dataclass
import math
import numbers

from .content_experiment import COMBINATIONS, image_feature_dim


CHECKPOINT_SCHEMA = 'trend_popularity_training_v2'
DEFAULT_FUTURE_ODE_RTOL = 1e-5
DEFAULT_FUTURE_ODE_ATOL = 1e-7
DEFAULT_ATTRIBUTE_GRAPH_DIRECTION = 'bidirectional'
DEFAULT_OBSERVED_OTREG_STRENGTH = 0.1
DEFAULT_FUSION = 'three-way'
FUSION_CHOICES = (DEFAULT_FUSION, 'observed-follower')


def normalize_model_config(config):
    """Fill settings omitted by older checkpoints with their original values."""
    result = dict(config)
    if result.setdefault('fusion', DEFAULT_FUSION) not in FUSION_CHOICES:
        raise ValueError('Unknown fusion type')
    enabled = result.setdefault('retrieval_center_enabled', False)
    if not isinstance(enabled, bool) or (enabled and result['fusion'] != 'observed-follower'):
        raise ValueError('Retrieval center requires the observed-follower fusion')
    if 'encoder_group' in result:
        group = result['encoder_group']
        if (group not in COMBINATIONS or not enabled or result['future_bins'] not in (7, 8)
                or result.get('image_feature_dim') != image_feature_dim(group)):
            raise ValueError('Encoder comparison requires its fixed image width, K=7 or K=8, and offline retrieval')
    direction = result.setdefault('attribute_graph_direction', 'outward')
    if direction not in ('outward', 'bidirectional'):
        raise ValueError('Attribute graph direction must be outward or bidirectional')
    strength = result.setdefault('observed_otreg_strength', DEFAULT_OBSERVED_OTREG_STRENGTH)
    if (isinstance(strength, bool) or not isinstance(strength, numbers.Real)
            or not math.isfinite(strength) or strength < 0):
        raise ValueError('Observed ODE regularization must be finite and nonnegative')
    for key, legacy in (('rtol', 1e-3), ('atol', 1e-4)):
        value = result.setdefault(key, legacy)
        if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                or not math.isfinite(value) or value <= 0):
            raise ValueError(f'Future ODE {key} must be finite and positive')
    return result


@dataclass(frozen=True)
class ObjectiveWeights:
    kl_beta: float = 0.4
    mse_beta: float = 0.5
    tpp_beta: float = 0.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be finite and nonnegative')

    def to_dict(self):
        return asdict(self)


def normalize_objective_weights(weights):
    """Older runs omitted the disabled TPP weight."""
    return {'tpp_beta': 0.0, **weights}


def model_config(route, task, *, future_ode_rtol=DEFAULT_FUTURE_ODE_RTOL,
                 future_ode_atol=DEFAULT_FUTURE_ODE_ATOL,
                 attribute_graph_direction=DEFAULT_ATTRIBUTE_GRAPH_DIRECTION,
                 observed_otreg_strength=DEFAULT_OBSERVED_OTREG_STRENGTH,
                 fusion=DEFAULT_FUSION, retrieval_center_enabled=False, encoder_group=None):
    if route != 'variational':
        raise ValueError('Only the variational popularity route is supported')
    encoder = {} if encoder_group is None else {'encoder_group': encoder_group,
                                                 'image_feature_dim': image_feature_dim(encoder_group)}
    return normalize_model_config({**encoder, 'future_bins': task['future_bins'], 'include_follower': True, 'fusion': fusion,
            'attribute_graph_direction': attribute_graph_direction,
            'retrieval_center_enabled': retrieval_center_enabled,
            'observed_otreg_strength': observed_otreg_strength,
            'future_edges': list(task['tau_edges']), 'observation_seconds': task['observation_seconds'],
            'prediction_seconds': task['prediction_seconds'], 'rtol': future_ode_rtol, 'atol': future_ode_atol})
