"""Deterministic scalar prediction from the original two-way condition."""
from torch import nn

from training.config import CONDITION_HEAD_WIDTHS, DETERMINISTIC_FUSION
from .trends import build_upper_encoder
from .variational_popularity import Predictor


class ConditionPopularityModel(nn.Module):
    def __init__(self, *, attribute_graph_direction, observed_otreg_strength):
        super().__init__()
        self.encoder = build_upper_encoder(
            include_follower=True, fusion=DETERMINISTIC_FUSION, fusion_hidden=CONDITION_HEAD_WIDTHS[0],
            attribute_graph_direction=attribute_graph_direction, observed_otreg_strength=observed_otreg_strength)
        self.head = Predictor(dim=CONDITION_HEAD_WIDTHS[0], dim_out=CONDITION_HEAD_WIDTHS[-1])

    def forward(self, **observed_inputs):
        forbidden = {'cascade_label_data', 'target_bins', 'targets', 'future_bin_counts', 'future_increment',
                     'future_cumulative', 'seq', 'cum_seq', 'label', 'observed_curve', 'observed_valid',
                     'retrieval_center', 'noise', 'prior_noise', 'posterior_noise'}
        if forbidden.intersection(observed_inputs):
            raise TypeError('Deterministic prediction accepts only the two-way encoder inputs')
        inputs = {'cascade_id_data': None, **observed_inputs, 'cascade_label_data': None}
        encoded = self.encoder(**inputs)
        return {**encoded, 'popularity': self.head(encoded['condition']).squeeze(-1),
                'prediction_source': 'deterministic'}

    def predict(self, **observed_inputs):
        return self(**observed_inputs)
