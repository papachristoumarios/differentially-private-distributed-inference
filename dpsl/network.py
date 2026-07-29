"""Communication network for the federated centers.

``build_network`` turns a networkx graph into the doubly-stochastic
Metropolis-Hastings weight matrix ``A`` that the log-linear belief exchange
left-multiplies by.
"""

import networkx as nx
import numpy as np


def build_network(G):
    A = nx.to_numpy_array(G).astype(np.float64)
    n = A.shape[0]

    d = A.sum(0)

    for i in range(n):
        A[i, i] = 0
        for j in range(i):
            if A[i, j] != 0:
                A[i, j] = 1.0 / max(d[i], d[j])
                A[j, i] = A[i, j]

    for i in range(n):
        A[i, i] = 1 - A[i, :].sum()

    return A, n
