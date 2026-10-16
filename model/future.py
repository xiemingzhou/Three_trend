"""⑩ deterministic K-bin head and ⑪ count-space prediction readout."""
import torch
from torch import nn
from torch.nn import functional as F
from .prediction import summarize_bins


class DeterministicFutureHead(nn.Module):
    """Extracted from multitrend_reference.MultiTrendHead.future, lines 77-93.

    Returns real nonnegative bin predictions, not rounded integer counts.
    K must be provided and match the separately configured task labels.
    """
    def __init__(self, future_bins, hidden=64):
        super().__init__()
        if not isinstance(future_bins, int) or isinstance(future_bins, bool) or future_bins < 1:
            raise ValueError('future_bins K must be an explicit positive integer')
        if not isinstance(hidden, int) or isinstance(hidden, bool) or hidden < 1:
            raise ValueError('Condition dimension must be a positive integer')
        self.future_bins = future_bins
        self.hidden = hidden
        self.future = nn.Sequential(
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, future_bins)
        )

    def forward(self, condition):
        if not torch.is_tensor(condition) or condition.ndim != 2 or condition.shape[1] != self.hidden:
            raise ValueError(f'Expected observed condition [B,{self.hidden}]')
        if not torch.is_floating_point(condition) or not torch.isfinite(condition).all():
            raise ValueError('Observed condition must contain finite floating-point values')
        return F.softplus(self.future(condition))


class DeterministicTrendModel(nn.Module):
    """Observed encoder -> K-bin head -> parameter-free total/cumulative."""
    def __init__(self, encoder, future_bins):
        super().__init__()
        self.encoder = encoder
        self.head = DeterministicFutureHead(future_bins, hidden=encoder.fusion.graph.out_features)

    def forward(self, **observed_inputs):
        forbidden = {'target_bins', 'future_bin_counts', 'seq', 'cum_seq', 'label'}
        if forbidden.intersection(observed_inputs):
            raise TypeError('Future targets are not prediction inputs')
        inputs = dict(observed_inputs)
        # The inherited MMCas encoder signature still has a label placeholder.
        # Never pass a real future label into this prediction path; old batches
        # may contain the legacy field, but its value is explicitly discarded.
        inputs['cascade_label_data'] = None
        inputs.setdefault('cascade_id_data', None)
        encoded = self.encoder(**inputs)
        return {**encoded, **summarize_bins(self.head(encoded['condition']))}

    def predict(self, **observed_inputs):
        return self(**observed_inputs)


def build_deterministic_model(future_bins, include_follower=True, **encoder_options):
    """K is required; use the fixed ConCat encoder and three branches by default."""
    from .trends import build_upper_encoder
    encoder = build_upper_encoder(include_follower=include_follower, **encoder_options)
    return DeterministicTrendModel(encoder, future_bins)
