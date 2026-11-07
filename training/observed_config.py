"""Branch identity for direct observed-state ablations (no neural imports)."""
import math
import numbers


BRANCH_READOUT = 'main_upper_no_graph_gate'
CHECKPOINT_SCHEMA = 'observed_popularity_training_v1'
READOUTS = ('h_obs', 'h_obs_integral', 'h_obs_integral_follower',
            'h_obs_integral_follower_graph', 'main_upper', 'main_upper_no_graph_gate')
GATED_READOUTS = ('main_upper', 'main_upper_no_graph_gate')
FOLLOWER_READOUTS = ('h_obs_integral_follower', 'h_obs_integral_follower_graph', *GATED_READOUTS)


def model_config(readout=BRANCH_READOUT, *, attribute_graph_direction='bidirectional',
                 observed_otreg_strength=0.1):
    if readout not in READOUTS:
        raise ValueError('Unknown observed readout')
    if attribute_graph_direction not in ('outward', 'bidirectional'):
        raise ValueError('Unknown attribute graph direction')
    if (isinstance(observed_otreg_strength, bool)
            or not isinstance(observed_otreg_strength, numbers.Real)
            or not math.isfinite(observed_otreg_strength) or observed_otreg_strength < 0):
        raise ValueError('Observed energy strength must be finite and nonnegative')
    return {'readout': readout, 'attribute_graph_direction': attribute_graph_direction,
            'observed_otreg_strength': observed_otreg_strength}


def input_width(readout=BRANCH_READOUT):
    model_config(readout)
    return {'h_obs': 64, 'h_obs_integral': 65, 'h_obs_integral_follower': 129,
            'h_obs_integral_follower_graph': 169, 'main_upper': 64,
            'main_upper_no_graph_gate': 64}[readout]


def validate_checkpoint_identity(saved, expected):
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ValueError('Checkpoint belongs to a different readout/code/data/recipe/device; start a new run')
