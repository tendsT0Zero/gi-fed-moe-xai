"""Evaluation metrics matching the base paper for comparability.

Computes: Accuracy, Precision, Recall, F1, AUC-ROC, Specificity.
Also provides bootstrap 95% confidence intervals.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                              roc_auc_score, confusion_matrix)


def per_class_specificity(cm):
    """Per-class specificity from a confusion matrix."""
    specificities = []
    for i in range(cm.shape[0]):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        specificities.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return specificities


def evaluate(y_true, y_pred, y_prob):
    """Full metric set identical to the base paper.

    Args:
        y_true: (N,) ground-truth labels.
        y_pred: (N,) predicted labels.
        y_prob: (N, C) predicted probabilities.

    Returns:
        dict with accuracy, precision, recall, f1, auc, specificity,
        confusion_matrix.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0)

    try:
        auc = (roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
               if y_prob.ndim == 2 and y_prob.shape[1] > 1 else 0.0)
    except ValueError:
        auc = 0.0

    cm = confusion_matrix(y_true, y_pred)
    avg_spec = float(np.mean(per_class_specificity(cm)))

    return dict(accuracy=float(acc), precision=float(p), recall=float(r),
                f1=float(f1), auc=float(auc), specificity=avg_spec,
                confusion_matrix=cm.tolist())


def bootstrap_ci(y_true, y_pred, y_prob,
                  n_bootstrap=1000, confidence=0.95, seed=42):
    """Bootstrap confidence intervals for all metrics.

    Returns:
        dict  metric_name -> (mean, lower, upper).
    """
    rng = np.random.RandomState(seed)
    n = len(y_true)
    y_true, y_pred, y_prob = (np.asarray(y_true), np.asarray(y_pred),
                               np.asarray(y_prob))

    collected = {}
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        m = evaluate(y_true[idx], y_pred[idx], y_prob[idx])
        for k, v in m.items():
            if k == 'confusion_matrix':
                continue
            collected.setdefault(k, []).append(v)

    alpha = 1.0 - confidence
    result = {}
    for k, vals in collected.items():
        vals = np.array(vals)
        result[k] = (float(np.mean(vals)),
                      float(np.percentile(vals, 100 * alpha / 2)),
                      float(np.percentile(vals, 100 * (1 - alpha / 2))))
    return result
