"""Use the inherited MMCas metric functions on full-split scalar predictions."""
import numpy as np


def mmcas_metrics(predictions, targets):
    # Lazy import: these are the actual baseline formulas, including its
    # four-decimal reporting and log2(+1)/log2(+2) conventions.
    from model.utils.utils import msle, male, pcc, mape, smape, r2
    prediction = np.asarray(predictions, dtype=np.float64).reshape(-1, 1)
    target = np.asarray(targets, dtype=np.float64).reshape(-1, 1)
    if (prediction.shape != target.shape or not len(target)
            or not np.isfinite(prediction).all() or not np.isfinite(target).all()
            or (prediction < 0).any() or (target < 0).any()):
        raise ValueError('Metrics require matching nonempty finite nonnegative counts')
    values = {}
    with np.errstate(divide='ignore', invalid='ignore'):
        for function in (msle, male, pcc, mape, smape, r2):
            value = float(np.asarray(function(prediction, target)).reshape(-1)[0])
            # Correlation/R2 can be undefined for a constant or single-item
            # split. Preserve that fact as JSON null rather than report zero.
            values[function.__name__] = value if np.isfinite(value) else None
    return values


def scalar_prediction_metrics(predictions, targets):
    """Unrounded log2/raw diagnostics; fixed bands follow the optimization plan.

    Fractions and WAPE are ratios, not percentages. Undefined R2, correlation
    and ratios with zero true total are JSON null. Labels must be raw counts.
    """
    prediction, target = np.asarray(predictions), np.asarray(targets)
    if (prediction.ndim != 1 or prediction.shape != target.shape or not len(target)
            or prediction.dtype.kind not in 'iuf' or target.dtype.kind not in 'iuf'):
        raise ValueError('Need matching nonempty numeric prediction/target vectors')
    prediction, target = prediction.astype(np.float64), target.astype(np.float64)
    if (not np.isfinite(prediction).all() or not np.isfinite(target).all()
            or (prediction < 0).any() or (target < 0).any() or (target != target.round()).any()):
        raise ValueError('Need finite nonnegative predictions and integer count targets')

    def r2(pred, true):
        variance = np.square(true - true.mean()).sum()
        return float(1 - np.square(pred - true).sum() / variance) if variance > 0 else None

    def correlation(pred, true):
        if len(true) < 2 or pred.std() == 0 or true.std() == 0:
            return None
        return float(np.corrcoef(pred, true)[0, 1])

    def summary(mask):
        pred, true = prediction[mask], target[mask]
        n = len(true)
        errors = pred - true
        log_pred, log_true = np.log2(1 + pred), np.log2(1 + true)
        absolute_sum = float(np.abs(errors).sum())
        squared_sum = float(np.square(errors).sum())
        log_squared_sum = float(np.square(log_pred - log_true).sum())
        true_total, predicted_total = float(true.sum()), float(pred.sum())
        return {
            'cascades': n,
            'log2': {'msle': log_squared_sum / n if n else None,
                     'mae': float(np.abs(log_pred - log_true).mean()) if n else None,
                     'r2': r2(log_pred, log_true) if n else None,
                     'pcc': correlation(log_pred, log_true) if n else None},
            'raw': {'mae': absolute_sum / n if n else None,
                    'rmse': (squared_sum / n) ** .5 if n else None,
                    'r2': r2(pred, true) if n else None,
                    'pcc': correlation(pred, true) if n else None,
                    'wape': absolute_sum / true_total if true_total else None,
                    'relative_total_bias': (predicted_total - true_total) / true_total if true_total else None,
                    'prediction_to_target_ratio': predicted_total / true_total if true_total else None,
                    'true_total': true_total, 'predicted_total': predicted_total,
                    'underestimate_fraction': float((pred < true).mean()) if n else None,
                    'overestimate_fraction': float((pred > true).mean()) if n else None},
            'sums': {'absolute_error': absolute_sum, 'squared_error': squared_sum,
                     'log2_squared_error': log_squared_sum}}

    total = summary(np.ones(len(target), dtype=bool))
    bands = {'zero': target == 0, '1_to_3': (target >= 1) & (target <= 3),
             '4_to_7': (target >= 4) & (target <= 7),
             '8_to_15': (target >= 8) & (target <= 15), 'ge16': target >= 16}
    groups = {name: summary(mask) for name, mask in bands.items()}
    for group in groups.values():
        denominator = total['sums']['squared_error']
        group['raw_squared_error_fraction'] = group['sums']['squared_error'] / denominator if denominator else None
    return {**total, 'groups': groups, 'tail_ge64': summary(target >= 64)}
