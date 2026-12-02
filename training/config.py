"""Pure configuration validation, usable without torch."""
from dataclasses import asdict, dataclass
import math
import numbers


CHECKPOINT_SCHEMA = 'trend_popularity_training_v2'
DEFAULT_FUTURE_ODE_RTOL = 1e-5
DEFAULT_FUTURE_ODE_ATOL = 1e-7
DEFAULT_ATTRIBUTE_GRAPH_DIRECTION = 'bidirectional'
DEFAULT_OBSERVED_OTREG_STRENGTH = 0.1
DEFAULT_FUSION = 'three-way'
FUSION_CHOICES = (DEFAULT_FUSION, 'observed-follower')
OBSERVED_ONLY_FUSION = 'observed-only'


def normalize_model_config(config):
    """Fill settings omitted by older checkpoints with their original values."""
    result = dict(config)
    fusion = result.setdefault('fusion', DEFAULT_FUSION)
    if fusion not in (*FUSION_CHOICES, OBSERVED_ONLY_FUSION):
        raise ValueError('Unknown fusion type')
    if fusion == OBSERVED_ONLY_FUSION and result.get('include_follower') is not False:
        raise ValueError('Observed-only projection excludes the follower branch')
    enabled = result.setdefault('retrieval_center_enabled', False)
    if not isinstance(enabled, bool) or (enabled and fusion not in ('observed-follower', OBSERVED_ONLY_FUSION)):
        raise ValueError('Retrieval center requires the observed-follower or observed-only projection')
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
                 fusion=DEFAULT_FUSION, retrieval_center_enabled=False):
    if route != 'variational':
        raise ValueError('Only the variational popularity route is supported')
    return normalize_model_config({'future_bins': task['future_bins'],
            'include_follower': fusion != OBSERVED_ONLY_FUSION, 'fusion': fusion,
            'attribute_graph_direction': attribute_graph_direction,
            'retrieval_center_enabled': retrieval_center_enabled,
            'observed_otreg_strength': observed_otreg_strength,
            'future_edges': list(task['tau_edges']), 'observation_seconds': task['observation_seconds'],
            'prediction_seconds': task['prediction_seconds'], 'rtol': future_ode_rtol, 'atol': future_ode_atol})
