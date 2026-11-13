"""dpsl -- differentially private distributed (social) learning.

Shared library for the clinical-trials / survival half of the paper. The
notebook (``clinical_trials.ipynb``) and ``heterogeneous_federation.py`` both
import from here, so the inference lives in exactly one place.

The GWAS half of the paper lives in the separate ``dp_gwas`` package.
"""

from .data import fetch_samstein2019
from .cox import get_log_likelihood_cox, get_score_function_cox
from .network import build_network
from .plotting import PALETTE, apply_style, panel_label, plot_beliefs_barplot, plot_beliefs_graph
from .survival import distributed_survival_analysis, likelihood_ratio_test, tvd

__all__ = [
    'PALETTE',
    'apply_style',
    'panel_label',
    'build_network',
    'distributed_survival_analysis',
    'fetch_samstein2019',
    'get_log_likelihood_cox',
    'get_score_function_cox',
    'likelihood_ratio_test',
    'plot_beliefs_barplot',
    'plot_beliefs_graph',
    'tvd',
]
