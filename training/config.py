"""Pure configuration validation, usable without torch."""
from dataclasses import asdict, dataclass
import math
import numbers


CHECKPOINT_SCHEMA = 'trend_popularity_training_v2'


@dataclass(frozen=True)
class ObjectiveWeights:
    kl_beta: float = 0.4
    mse_beta: float = 0.5

    def __post_init__(self):
        for key, value in asdict(self).items():
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be finite and nonnegative')

    def to_dict(self):
        return asdict(self)


def model_config(route, task):
    if route != 'variational':
        raise ValueError('Only the variational popularity route is supported')
    return {'future_bins': task['future_bins'], 'include_follower': True,
            'future_edges': list(task['tau_edges']), 'observation_seconds': task['observation_seconds'],
            'prediction_seconds': task['prediction_seconds']}
