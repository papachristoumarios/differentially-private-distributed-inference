"""Cox proportional-hazards primitives.

Partial-likelihood score and log-likelihood used by the distributed survival
analysis. Both take the design matrix in the *unsorted* order and sort by time
internally, so callers can pass raw dataframe columns.
"""

import numpy as np


# get the score function for the cox proportional hazard model
def get_score_function_cox(X, T, D, beta, penalizer=0):
    indices = np.argsort(T)

    X = X[indices]
    T = T[indices]
    D = D[indices]

    theta = np.exp(X @ beta)

    score = np.zeros_like(beta)

    den_sum = np.cumsum(theta[::-1])[::-1]
    num_sum = np.cumsum((X[:, 0]*theta)[::-1])[::-1]

    score = np.sum(D * (X[:, 0] - num_sum / den_sum) - penalizer * beta)

    return score


def get_log_likelihood_cox(X, T, D, beta):
    indices = np.argsort(T)

    X = X[indices]
    T = T[indices]
    D = D[indices]

    theta = np.exp(X @ beta)

    log_likelihood = 0

    temp_sum = np.cumsum(theta[::-1])[::-1] + 1e-10

    log_likelihood = np.sum(D * (X @ beta) - np.log(temp_sum))

    return log_likelihood
