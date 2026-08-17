"""Statistical validation: Friedman test + Holm-adjusted post-hoc.

Used for comparing FL aggregation strategies across multiple
experimental conditions (alpha × client-count blocks).
"""
import numpy as np
import pandas as pd
import scipy.stats as stats
import scikit_posthocs as sp


def friedman_test(data_matrix):
    """Friedman chi-square test.

    Args:
        data_matrix: (n_blocks, n_treatments) numpy array.
                     Rows = experimental conditions, columns = strategies.

    Returns:
        (chi2_statistic, p_value)
    """
    treatments = [data_matrix[:, i] for i in range(data_matrix.shape[1])]
    if len(treatments) < 3:
        raise ValueError("Friedman test requires >= 3 treatments")
    chi2, p = stats.friedmanchisquare(*treatments)
    return float(chi2), float(p)


def holm_posthoc(data_matrix, strategy_names=None):
    """Post-hoc Conover-Friedman test with Holm p-value adjustment.

    Run only if Friedman rejects H0 (p < 0.05).

    Args:
        data_matrix:    (n_blocks, n_treatments) numpy array.
        strategy_names: list of strategy labels (length = n_treatments).

    Returns:
        DataFrame of pairwise adjusted p-values.
    """
    result = sp.posthoc_conover_friedman(data_matrix, p_adjust='holm')

    if strategy_names and len(strategy_names) == data_matrix.shape[1]:
        result.index = strategy_names
        result.columns = strategy_names
    return result


def run_full_statistical_analysis(results_df, metric='accuracy',
                                   block_col='block_id',
                                   treatment_col='strategy'):
    """End-to-end: Friedman + Holm post-hoc on a results DataFrame.

    Args:
        results_df:    one row per (block, treatment) with the target metric.
        metric:        column name of the metric to compare.
        block_col:     column identifying experimental conditions.
        treatment_col: column identifying strategies.

    Returns:
        dict with friedman_stat, friedman_p, posthoc_df, summary.
    """
    pivot = results_df.pivot(index=block_col, columns=treatment_col,
                              values=metric).dropna()

    if pivot.empty or pivot.shape[0] < 2 or pivot.shape[1] < 3:
        return dict(friedman_stat=None, friedman_p=None, posthoc_df=None,
                    summary='Insufficient data for statistical testing.')

    data = pivot.values
    names = pivot.columns.tolist()

    chi2, p = friedman_test(data)
    result = dict(friedman_stat=chi2, friedman_p=p, posthoc_df=None,
                  summary=f'Friedman χ²={chi2:.4f}, p={p:.6f}')

    if p < 0.05:
        result['summary'] += ' → Significant difference found.'
        ph = holm_posthoc(data, names)
        result['posthoc_df'] = ph
        result['summary'] += f'\n{ph.to_string()}'
    else:
        result['summary'] += ' → No significant difference at α=0.05.'

    return result
