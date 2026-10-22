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
