import numpy as np
import scipy.stats as stats
import scikit_posthocs as sp
import pandas as pd

def friedman_aligned_ranks_test(*args):
    """
    Wrapper for Friedman test.
    Input: Arrays of accuracies/F1s for different strategies across multiple seeds/datasets.
    """
    # Requires multiple datasets/seeds as blocks.
    # We will use scipy.stats.friedmanchisquare
    stat, p = stats.friedmanchisquare(*args)
    return stat, p

def holm_posthoc(data_matrix):
    """
    Post-hoc Nemenyi or Holm test after Friedman.
    data_matrix: num_blocks x num_strategies
    """
    # Convert to standard format for scikit_posthocs
    # Using Conover or Nemenyi as alternatives since scikit_posthocs handles them well.
    return sp.posthoc_conover(data_matrix, p_adjust='holm')
