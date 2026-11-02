"""Pure configuration validation, usable without torch."""
from dataclasses import asdict, dataclass
import math
import numbers


CHECKPOINT_SCHEMA = 'trend_popularity_training_v2'
DEFAULT_FUTURE_ODE_RTOL = 1e-5
DEFAULT_FUTURE_ODE_ATOL = 1e-7
DEFAULT_ATTRIBUTE_GRAPH_DIRECTION = 'bidirectional'


def normalize_model_config(config):
    """Old v2 runs omitted direction/tolerances: outward edges, VNOIP precision."""
    result = dict(config)
    direction = result.setdefault('attribute_graph_direction', 'outward')
    if direction not in ('outward', 'bidirectional'):
        raise ValueError('Attribute graph direction must be outward or bidirectional')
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
    prior_pop_beta: float = 0.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be finite and nonnegative')

    def to_dict(self):
        return asdict(self)


def normalize_objective_weights(config):
    """Formal checkpoints before direct prior supervision imply weight zero."""
    config = dict(config)
    if not {'kl_beta', 'mse_beta'}.issubset(config):
        raise ValueError('Checkpoint must record its KL and reconstruction weights')
    return ObjectiveWeights(**config).to_dict()


def model_config(route, task, *, future_ode_rtol=DEFAULT_FUTURE_ODE_RTOL,
                 future_ode_atol=DEFAULT_FUTURE_ODE_ATOL,
                 attribute_graph_direction=DEFAULT_ATTRIBUTE_GRAPH_DIRECTION):
    if route != 'variational':
        raise ValueError('Only the variational popularity route is supported')
    return normalize_model_config({'future_bins': task['future_bins'], 'include_follower': True,
            'attribute_graph_direction': attribute_graph_direction,
            'future_edges': list(task['tau_edges']), 'observation_seconds': task['observation_seconds'],
            'prediction_seconds': task['prediction_seconds'], 'rtol': future_ode_rtol, 'atol': future_ode_atol})
