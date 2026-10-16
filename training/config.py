"""Pure configuration validation, usable without torch."""
from dataclasses import asdict, dataclass
import math
import numbers


@dataclass(frozen=True)
class ObjectiveWeights:
    bin_weight: float = 1.0
    gaussian_kl_weight: float = 1e-3
    terminal_alignment_weight: float = 1e-3
    posterior_reconstruction_weight: float = 1.0
    prior_reconstruction_weight: float = 1.0

    def __post_init__(self):
        for key, value in asdict(self).items():
            if (isinstance(value, bool) or not isinstance(value, numbers.Real)
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f'{key} must be finite and nonnegative')

    def to_dict(self):
        return asdict(self)


def model_config(route, task):
    config = {'future_bins': task['future_bins'], 'include_follower': True}
    if route == 'variational':
        config.update(future_edges=task['tau_edges'], observation_seconds=task['observation_seconds'],
                      prediction_seconds=task['prediction_seconds'])
    elif route != 'deterministic':
        raise ValueError('route must be deterministic or variational')
    return config
