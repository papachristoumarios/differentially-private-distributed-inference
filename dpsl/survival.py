"""Differentially private distributed survival analysis.

``distributed_survival_analysis`` is the §4.1 driver: each center computes a
Cox partial log-likelihood under null and alternative, adds Laplace noise, and
the centers run the log-linear belief exchange over the communication matrix
``A``. It supports three methods:

  ``MLE``   -- the main distributed-MLE algorithm (GM / AM / two-threshold)
  ``OL``    -- online learning from intermittent streams
  ``Rizk``  -- (``Rizk-MLE`` / ``Rizk-OL``) first-order private baselines

Moved verbatim out of ``clinical_trials.ipynb`` cell 8 so that both the
notebook and ``heterogeneous_federation.py`` can import it instead of the
latter taking it by dependency injection.
"""

import time

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import scipy.stats
import seaborn as sns
from lifelines import CoxPHFitter
from scipy.special import expit

from .cox import get_log_likelihood_cox, get_score_function_cox
from .network import build_network
from .plotting import plot_beliefs_barplot


def tvd(p, q):
    return 0.5 * np.sum(np.abs(p - q))


def distributed_survival_analysis(df, num_hospitals, epsilon, alpha, beta, covariate, G, time_col, event_col, alternative, rho=0.01, plot=True, node_layout='spring', suffix='', network_protection=False, method='MLE', balanced_survivals=True, generalized_lrt=False, **kwargs):
    eta = max(alpha, 1 - beta)

    threshold = 1 / (1 + np.exp(rho))

    start_time = time.time()

    np.random.seed(kwargs.get('seed', 0))

    if kwargs.get('use_existing_partition', False) and 'Hospital' in df.columns:
        # Respect an externally supplied heterogeneous partition
        # (see heterogeneous_federation.assign_hospitals); do not overwrite it.
        df = df.copy()
    elif balanced_survivals:
        median = df[covariate].median()

        df_trt = df.query(f'{covariate} > {median}')
        df_ctrl = df.query(f'{covariate} <= {median}')

        df_trt['Hospital'] = df_trt.index % num_hospitals
        df_ctrl['Hospital'] = df_ctrl.index % num_hospitals

        df = pd.concat([df_trt, df_ctrl])
    else:
        df['Hospital'] = df.index % num_hospitals

    # Create a network of hospitals
    if not G:
        G = nx.complete_graph(num_hospitals)

    # Get communication matrix
    A, _ = build_network(G)
    I = np.eye(num_hospitals)

    if method in ['OL', 'Rizk-OL']:
        intermittent_period = kwargs.get('intermittent_period', 10)
        df['Period'] = df[time_col] // intermittent_period + 1
        num_iterations = df['Period'].max()
        if method == 'OL':
            log_likelihood_null_hospitals = np.zeros(shape=(num_hospitals, num_iterations))
            log_likelihood_alternative_hospitals = np.zeros(shape=(num_hospitals, num_iterations))
    elif method == 'MLE':
        log_likelihood_null_hospitals = np.zeros(num_hospitals)
        log_likelihood_alternative_hospitals = np.zeros(num_hospitals)

    Gamma_global = -np.inf
    l_global = 0
    num_hypotheses = kwargs.get('num_hypotheses', 2)

    # get sorted eigenvalues of A + I
    eigenvalues = np.sort(np.linalg.eigvals(A + I))[::-1]
    slem = np.max(np.abs(eigenvalues[1:]))
    alpha_star = 1/2 * slem

    if network_protection:
        Delta_global = np.max(A * (1 - np.eye(num_hospitals)))
    else:
        Delta_global = -np.inf

    start_time = time.time()

    max_covar = np.abs(df[covariate].values).max()
    max_theta = -np.inf

    cph_fits = []

    penalizer = kwargs.get('penalizer', 0.1)

    if method == 'MLE' or method.startswith('Rizk'):
        if not isinstance(alternative, np.ndarray) and alternative == 'composite':
            cph_fit_all = CoxPHFitter(penalizer=penalizer)
            cph_fit_all.fit(df[[time_col, event_col, covariate]], duration_col=time_col, event_col=event_col, formula=covariate)
            lbr_test_global = cph_fit_all.log_likelihood_ratio_test()
            test_statistic_global = lbr_test_global.test_statistic / 2

        else:
            log_likelihood_null_global = get_log_likelihood_cox(df[[covariate]].values, df[time_col].values, df[event_col].values, np.zeros_like(alternative))
            log_likelihood_alternative_global = get_log_likelihood_cox(df[[covariate]].values, df[time_col].values, df[event_col].values, alternative)

            test_statistic_global = log_likelihood_alternative_global - log_likelihood_null_global

    for i in range(num_hospitals):
        if method == 'OL':
            for t in range(1, 1 + num_iterations):
                df_period = df[df['Period'] == t]

                log_likelihood_null_hospitals[i, t-1] = get_log_likelihood_cox(df_period[[covariate]][df_period['Hospital'] == i].values, df_period[time_col][df_period['Hospital'] == i].values, df_period[event_col][df_period['Hospital'] == i].values, np.zeros_like(alternative))
                log_likelihood_alternative_hospitals[i, t-1] = get_log_likelihood_cox(df_period[[covariate]][df_period['Hospital'] == i].values, df_period[time_col][df_period['Hospital'] == i].values, df_period[event_col][df_period['Hospital'] == i].values, alternative)

                Gamma_global = max([Gamma_global, np.abs(log_likelihood_alternative_hospitals[i, t-1]), np.abs(log_likelihood_null_hospitals[i, t-1])])
                l_global += log_likelihood_alternative_hospitals[i, t-1] - log_likelihood_null_hospitals[i, t-1]
                n_i = len(df_period)
                max_theta = max(max_theta, np.abs(alternative).max())

        elif method == 'MLE':
            if not isinstance(alternative, np.ndarray) and alternative == 'composite':
                cph_fit = CoxPHFitter(penalizer=penalizer)
                cph_fit.fit(df[[time_col, event_col, covariate]][df['Hospital'] == i], duration_col=time_col, event_col=event_col, formula=covariate)
                log_likelihood_null_hospitals[i] = cph_fit._trivial_log_likelihood()
                log_likelihood_alternative_hospitals[i] = cph_fit.log_likelihood_ratio_test().test_statistic / 2 + log_likelihood_null_hospitals[i]
                max_theta = max(max_theta, np.abs(cph_fit.summary['coef'].values[0]))

                cph_fits.append(cph_fit)
            else:
                log_likelihood_null_hospitals[i] = get_log_likelihood_cox(df[[covariate]][df['Hospital'] == i].values, df[time_col][df['Hospital'] == i].values, df[event_col][df['Hospital'] == i].values, np.zeros_like(alternative))
                log_likelihood_alternative_hospitals[i] = get_log_likelihood_cox(df[[covariate]][df['Hospital'] == i].values, df[time_col][df['Hospital'] == i].values, df[event_col][df['Hospital'] == i].values, alternative)
                max_theta = max(max_theta, np.abs(alternative).max())

            Gamma_global = max([Gamma_global, np.abs(log_likelihood_alternative_hospitals[i]), np.abs(log_likelihood_null_hospitals[i])])
            l_global += log_likelihood_alternative_hospitals[i] - log_likelihood_null_hospitals[i]
            n_i = len(df[df['Hospital'] == i])
            Delta_global = max(Delta_global, n_i * (2 + np.log(n_i)))

    Delta_global = 2 * max_covar * max_theta

    l_global = np.abs(l_global)

    if method == 'OL':
        num_runs = 1
        log_likelihood_null_hospitals_private = np.zeros(shape=(num_hospitals, num_iterations))
        log_likelihood_alternative_hospitals_private = np.zeros(shape=(num_hospitals, num_iterations))
    elif method == 'MLE':
        num_runs = kwargs.get('num_runs', int(np.ceil(num_hypotheses * np.log(num_hypotheses / eta))))
        log_likelihood_null_hospitals_private = np.zeros(shape=(num_hospitals, num_runs))
        log_likelihood_alternative_hospitals_private = np.zeros(shape=(num_hospitals, num_runs))
    elif method.startswith('Rizk'):
        num_runs = 1

    for i in range(num_hospitals):
        if method == 'OL':
            for t in range(1, 1 + num_iterations):
                noise_alternative = np.random.laplace(loc=0, scale=2 * num_runs * Delta_global / epsilon)
                noise_null = np.random.laplace(loc=0, scale=2 * num_runs * Delta_global / epsilon)
                log_likelihood_alternative_hospitals_private[i, t-1] = log_likelihood_alternative_hospitals[i, t-1] + noise_alternative
                log_likelihood_null_hospitals_private[i, t-1] = log_likelihood_null_hospitals[i, t-1] + noise_null
        elif method == 'MLE':
            for j in range(num_runs):
                noise_alternative = np.random.laplace(loc=0, scale=2 * num_runs * num_hypotheses * Delta_global / epsilon)
                noise_null = np.random.laplace(loc=0, scale=2 * num_runs * num_hypotheses * Delta_global / epsilon)

                log_likelihood_alternative_hospitals_private[i, j] = log_likelihood_alternative_hospitals[i] + noise_alternative
                log_likelihood_null_hospitals_private[i, j] = log_likelihood_null_hospitals[i] + noise_null

    runtime_likelihoods = time.time() - start_time

    start_time = time.time()

    if method == 'OL':
        log_belief_ratio_distributed = log_likelihood_alternative_hospitals - log_likelihood_null_hospitals
        log_belief_ratio_private_distributed = log_likelihood_alternative_hospitals_private - log_likelihood_null_hospitals_private
    elif method == 'MLE':
        num_iterations = kwargs.get('num_iterations', int(np.ceil(num_hypotheses * max(np.log(num_hospitals / l_global), np.log((num_hypotheses * (Gamma_global + Delta_global / epsilon))/ (rho * eta)) / np.log(1 / alpha_star)))))

        log_belief_ratio_distributed = np.zeros(shape=(num_hospitals, num_iterations))
        log_belief_ratio_private_distributed = np.zeros(shape=(num_hospitals, num_runs, num_iterations))

        log_belief_ratio_distributed[:, 0] = log_likelihood_alternative_hospitals - log_likelihood_null_hospitals

        for j in range(num_runs):
            log_belief_ratio_private_distributed[:, j, 0] = log_likelihood_alternative_hospitals_private[:, j] - log_likelihood_null_hospitals_private[:, j]

    elif method.startswith('Rizk'):
        num_iterations = kwargs.get('num_iterations', 100)
        lr = kwargs.get('lr', 0.001)

        log_belief_ratio_distributed = np.zeros(shape=(num_hospitals, num_iterations))
        log_belief_ratio_private_distributed = np.zeros(shape=(num_hospitals, num_iterations))

        thetas = np.zeros(shape=(num_hospitals, num_iterations))
        thetas[:, 0] = np.random.uniform(-1, 1, size=num_hospitals)
        thetas_private = thetas.copy()
        max_theta = 1

    for i in range(1, num_iterations):
        if method == 'OL':
            log_belief_ratio_distributed[:, i] += A @ log_belief_ratio_distributed[:, i-1]
            log_belief_ratio_private_distributed[:,  i] += A @ log_belief_ratio_private_distributed[:, i-1]
        elif method == 'MLE':
            log_belief_ratio_distributed[:, i] = (A + I) @ log_belief_ratio_distributed[:, i-1]

            for j in range(num_runs):
                log_belief_ratio_private_distributed[:, j, i] = (A + I) @ log_belief_ratio_private_distributed[:, j, i-1]

        elif method.startswith('Rizk'):
            grad = np.zeros(num_hospitals)
            grad_private = np.zeros(num_hospitals)
            noise = np.random.laplace(loc=0, scale= lr * num_iterations * max_theta * max_covar / epsilon, size=num_hospitals)

            for j in range(num_hospitals):
                if method == 'Rizk-MLE':
                    grad[j] = get_score_function_cox(df[[covariate]][df['Hospital'] == j].values, df[time_col][df['Hospital'] == j].values, df[event_col][df['Hospital'] == j].values, thetas[j, i-1] * np.ones(1), penalizer=penalizer)
                    grad_private[j] = get_score_function_cox(df[[covariate]][df['Hospital'] == j].values, df[time_col][df['Hospital'] == j].values, df[event_col][df['Hospital'] == j].values, thetas_private[j, i-1] * np.ones(1), penalizer=penalizer)
                elif method == 'Rizk-OL':
                    df_period = df[df['Period'] == i]
                    grad[j] = get_score_function_cox(df_period[[covariate]][df_period['Hospital'] == j].values, df_period[time_col][df_period['Hospital'] == j].values, df_period[event_col][df_period['Hospital'] == j].values, thetas[j, i-1] * np.ones(1), penalizer=penalizer)
                    grad_private[j] = get_score_function_cox(df_period[[covariate]][df_period['Hospital'] == j].values, df_period[time_col][df_period['Hospital'] == j].values, df_period[event_col][df_period['Hospital'] == j].values, thetas_private[j, i-1] * np.ones(1), penalizer=penalizer)

            grad_private_norm = np.linalg.norm(grad_private, ord=1)
            grad_private = grad_private * min(1, max_theta * max_covar / grad_private_norm)

            thetas[:, i] += A @ thetas[:, i-1] + lr * grad

            thetas_private[:, i] += A @ thetas_private[:, i-1] + lr * grad_private + noise

            for j in range(num_hospitals):
                log_belief_ratio_distributed[j, i] = get_log_likelihood_cox(df[[covariate]][df['Hospital'] == j].values, df[time_col][df['Hospital'] == j].values, df[event_col][df['Hospital'] == j].values, thetas[j, i] * np.ones(1)) - get_log_likelihood_cox(df[[covariate]][df['Hospital'] == j].values, df[time_col][df['Hospital'] == j].values, df[event_col][df['Hospital'] == j].values, np.zeros(1))
                log_belief_ratio_private_distributed[j, i] = get_log_likelihood_cox(df[[covariate]][df['Hospital'] == j].values, df[time_col][df['Hospital'] == j].values, df[event_col][df['Hospital'] == j].values, thetas_private[j, i] * np.ones(1)) - get_log_likelihood_cox(df[[covariate]][df['Hospital'] == j].values, df[time_col][df['Hospital'] == j].values, df[event_col][df['Hospital'] == j].values, np.zeros(1))

    runtime_communication = time.time() - start_time

    T_range = np.arange(1, num_iterations + 1)

    if method == 'OL':
        belief_null = expit(-log_belief_ratio_distributed / num_iterations)
        belief_null_private = expit(-log_belief_ratio_private_distributed / num_iterations)

        belief_alternative = 1 - belief_null
        belief_alternative_private = 1 - belief_null_private

        if plot:
            fig, ax = plt.subplots(1, 1, figsize=(3, 3))

            fig.supxlabel('Iteration (t)')
            fig.supylabel('Log-Belief Ratio / $t$')

            avg_log_belief_ratio_no_dp = (log_belief_ratio_distributed[:, -1] / T_range[-1]).mean()

            for i in range(num_hospitals):
                ax.plot(T_range, log_belief_ratio_private_distributed[i, :] / T_range)

            ax.axhline(avg_log_belief_ratio_no_dp, color='black', linestyle='--', label=f'Centralized ({avg_log_belief_ratio_no_dp:.2f})', linewidth=2)

            ax.legend()

            ax.set_xlim(1, num_iterations)

            ax.grid(False)

            ax.set_xscale('log')

            sns.despine()

            fig.tight_layout()

            fig.savefig(f'figures/distributed_cox_regression_ol_{num_hospitals}_{epsilon}_{eta}{suffix}.pdf', bbox_inches='tight')

            theta_labels = ['$\\theta = 0$', f'$\\theta = {alternative[0]:.2g}$']

            plot_beliefs_barplot([belief_null_private, belief_alternative_private], theta_labels, threshold=threshold, suptitle='With DP', outfile=f'figures/dp_ol{suffix}.pdf')

        tvd_ol = np.abs(belief_alternative_private[:, -1] - belief_alternative[:, -1]).mean()

        return log_belief_ratio_private_distributed, log_belief_ratio_distributed, runtime_likelihoods, runtime_communication, tvd_ol

    elif method == 'MLE':
        belief_alternative_global = expit(test_statistic_global)

        log_belief_ratio_private_distributed_geometric_mean = log_belief_ratio_private_distributed.mean(1)

        belief_null = expit(-log_belief_ratio_distributed)
        belief_null_private = expit(-log_belief_ratio_private_distributed)

        belief_null_private_geometric_mean = expit(-log_belief_ratio_private_distributed_geometric_mean)
        belief_null_private_arithmetric_mean = belief_null_private.mean(1)

        belief_alternative = 1 - belief_null
        belief_alternative_private_geometric_mean = 1 - belief_null_private_geometric_mean
        belief_alternative_private_arihtmetic_mean = 1 - belief_null_private_arithmetric_mean
        belief_alternative_private = 1 - belief_null_private

        log_belief_ratio_private_distributed_arithmetic_mean = np.log(belief_null_private_arithmetric_mean / belief_alternative_private_arihtmetic_mean)

        belief_null_private_count = (belief_null_private > 0).mean(1)
        belief_alternative_private_count = (belief_alternative_private > 0).mean(1)

        log_belief_ratio_private_distributed_count = np.log(belief_null_private_count / belief_alternative_private_count)

        # recovery of sets

        theta_gm_alternative = belief_alternative_private_geometric_mean[:, -1] > threshold
        theta_gm_null = belief_null_private_geometric_mean[:, -1] > threshold

        theta_am_alternative = belief_alternative_private_arihtmetic_mean[:, -1] > threshold
        theta_am_null = belief_null_private_arithmetric_mean[:, -1] > threshold

        # GM should recover a subset of {1}: {} -> 1, {1} -> 1, {0} -> 0, {1, 0} -> 0
        type_1_gm = 1 - ((theta_gm_alternative & ~theta_gm_null) | (~theta_gm_alternative & ~theta_gm_null)).mean()

        # AM should always recover a superset of {1} : {} -> 0, {1} -> 1, {0} -> 0, {1, 0} -> 1
        type_2_am = 1 - ((theta_am_alternative & ~theta_am_null) | (theta_am_alternative & theta_am_null)).mean()

        tvd_gm = np.abs(belief_alternative_private_geometric_mean[:, -1] - belief_alternative[:, -1]).mean()
        tvd_am = np.abs(belief_alternative_private_arihtmetic_mean[:, -1] - belief_alternative[:, -1]).mean()
        tvd_count = np.abs(belief_alternative_private_count - belief_alternative).mean()

        if plot:

            fig, ax = plt.subplots(1, 2, figsize=(6, 3), squeeze=False, sharey=True)

            ax[0, 0].set_title(f'Geometric Mean')
            ax[0, 1].set_title(f'Arithmetic Mean')

            fig.supxlabel('Iteration (t)')
            fig.supylabel('Total Variation Distance')

            tvd_no_dp = tvd(belief_alternative, belief_alternative_global).mean()

            for i in range(num_hospitals):
                ax[0, 0].plot(T_range, np.abs(belief_alternative_private_geometric_mean[i, :] - belief_alternative_global))
                ax[0, 1].plot(T_range, np.abs(belief_alternative_private_arihtmetic_mean[i, :] - belief_alternative_global))

            ax[0, 0].set_xlim(1, num_iterations)
            ax[0, 1].set_xlim(1, num_iterations)

            # handles, labels = ax[0, 1].get_legend_handles_labels()
            # fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.05), ncol=1)

            ax[0, 1].legend()

            ax[0, 0].grid(False)
            sns.despine()
            ax[0, 1].grid(False)
            sns.despine()

            ax[0, 0].set_xscale('log')
            ax[0, 1].set_xscale('log')

            fig.tight_layout()

            fig.savefig(f'figures/distributed_cox_regression_tvd_{num_hospitals}_{epsilon}_{eta}{suffix}.pdf', bbox_inches='tight')

            fig, ax = plt.subplots(1, 1, figsize=(3, 3), sharey=True)

            fig.supxlabel('Iteration (t)')
            fig.supylabel('Total Variation Distance')

            for i in range(num_hospitals):
                ax.plot(T_range, np.abs(belief_alternative_private_count[i, :] - 1))

            ax.set_xlim(1, num_iterations)
            ax.grid(False)
            sns.despine()

            ax.set_xscale('log')

            fig.tight_layout()

            fig.savefig(f'figures/distributed_cox_regression_count_tvd_{num_hospitals}_{epsilon}_{eta}{suffix}.pdf', bbox_inches='tight')

            if not isinstance(alternative, np.ndarray) and alternative == 'composite':
                theta_labels = ['$\\tilde \\Theta_0$', '$\\tilde \\Theta_1$']
            else:
                theta_labels = ['$\\theta = 0$', f'$\\theta = {alternative[0]:.2g}$']

            plot_beliefs_barplot([belief_null_private_geometric_mean, belief_alternative_private_geometric_mean], theta_labels, threshold, suptitle=f'Geometric Mean', outfile=f'figures/geometric_mean{suffix}.pdf')
            plot_beliefs_barplot([belief_null_private_arithmetric_mean, belief_alternative_private_arihtmetic_mean], theta_labels, threshold, suptitle=f'Arithmetic Mean', outfile=f'figures/arithmetic_mean{suffix}.pdf')
            plot_beliefs_barplot([belief_null_private_count, belief_alternative_private_count], theta_labels, threshold, suptitle='Two Threshold', outfile=f'figures/count{suffix}.pdf')
            plot_beliefs_barplot([belief_null, belief_alternative], theta_labels, threshold, suptitle='No DP', outfile=f'figures/nodp{suffix}.pdf')

        return log_belief_ratio_private_distributed, log_belief_ratio_distributed, runtime_likelihoods, runtime_communication, tvd_gm, tvd_am, tvd_count, type_1_gm, type_2_am

    elif method.startswith('Rizk'):
        belief_alternative_global = expit(test_statistic_global)

        belief_null_private = expit(-log_belief_ratio_private_distributed)
        belief_alternative_private = 1 - belief_null_private

        belief_null = expit(-log_belief_ratio_distributed)
        belief_alternative = 1 - belief_null

        tvd_rizk = np.abs(belief_alternative_private[:, -1] - belief_alternative[:, -1]).mean()

        if plot:
            fig, ax = plt.subplots(1, 2, figsize=(6, 3), sharey=True)
            T_range = np.arange(1, num_iterations + 1)

            for i in range(num_hospitals):
                ax[0].plot(T_range, thetas[i, :])
                ax[1].plot(T_range, thetas_private[i, :])

            ax[0].set_ylabel('No DP')
            sns.despine()
            ax[1].set_ylabel('With DP')
            sns.despine()

            ax[0].set_xlim(1, num_iterations)
            ax[1].set_xlim(1, num_iterations)

            fig.supxlabel('Iteration (t)')
            fig.supylabel('Parameter Values $\\theta_{i, t}$')

            fig.tight_layout()

            fig.savefig(f'figures/rizk_parameters_{num_hospitals}_{epsilon}_{eta}{suffix}.pdf', bbox_inches='tight')

            fig, ax = plt.subplots(1, 2, figsize=(6, 3))

            for i in range(num_hospitals):
                ax[0].plot(T_range, np.abs(belief_alternative[i, :] - belief_alternative_global))
                ax[1].plot(T_range, np.abs(belief_alternative_private[i, :] - belief_alternative_global))

            ax[0].set_ylabel('No DP')
            sns.despine()
            ax[1].set_ylabel('With DP')
            sns.despine()

            ax[0].set_xlim(1, num_iterations)
            ax[1].set_xlim(1, num_iterations)

            fig.supxlabel('Iteration (t)')
            fig.supylabel('Total Variation Distance')

            fig.tight_layout()

            fig.savefig(f'figures/rizk_tvd_{num_hospitals}_{epsilon}_{eta}{suffix}.pdf', bbox_inches='tight')

        return log_belief_ratio_private_distributed, log_belief_ratio_distributed, runtime_likelihoods, runtime_communication, tvd_rizk


def likelihood_ratio_test(df, num_hospitals, epsilon, alpha, covariate, G, time_col, event_col, bootstrap=False, balanced_survivals=False, suffix='', **kwargs):

    # Centralized test
    cph_fit_all = CoxPHFitter(penalizer=0.1)
    cph_fit_all.fit(df[[time_col, event_col, covariate]], duration_col=time_col, event_col=event_col, formula=covariate)

    lbr_test_centralized = cph_fit_all.log_likelihood_ratio_test()

    lbr_centralized = lbr_test_centralized.test_statistic

    p_value_centralized = lbr_test_centralized.p_value

    threshold_centralized = scipy.stats.chi2.ppf(1 - alpha, 1)

    if bootstrap:
        num_null_samples = kwargs.get('num_null_samples', int(np.ceil(1.1 / alpha)))
        log_belief_ratios_private_distributed_geometric_mean_null = np.zeros((num_hospitals, num_null_samples))
        frac = kwargs.get('frac', 0.5)

        # Calculate p-values
        cph_fit_all_null = CoxPHFitter()
        cph_fit_all_null.fit(df[[time_col, event_col]], duration_col=time_col, event_col=event_col)
        baseline_hazard_rate = cph_fit_all_null.baseline_hazard_.values[0]

        for i in range(num_null_samples):
            df_null = df.copy().sample(frac=frac, replace=True)

            U = np.random.uniform(size=len(df_null))

            df_null['time'] = -np.log(U) / baseline_hazard_rate

            log_belief_ratio_private_distributed_null, _, _, _, _, _, _, _, _ = distributed_survival_analysis(df_null, num_hospitals, epsilon, alpha/2, 1 - alpha/2, covariate=covariate, G=G, time_col=time_col, event_col=event_col, alternative='composite', rho=1, plot=False, suffix=suffix, balanced_survivals=balanced_survivals)

            log_belief_ratios_private_distributed_geometric_mean_null[:, i] = num_hospitals / 2**(1 + log_belief_ratio_private_distributed_null.shape[-1]) * log_belief_ratio_private_distributed_null.mean(1)[:, -1]

        threshold_distributed = np.percentile(log_belief_ratios_private_distributed_geometric_mean_null.flatten(), 100 * (1 - alpha / 2))
    else:
        threshold_distributed = scipy.stats.chi2.ppf(1 - alpha / 2, num_hospitals) - 1

    log_belief_ratio_private_distributed, log_belief_ratio_distributed, _, _, _, _, _, _, _ = distributed_survival_analysis(df, num_hospitals=num_hospitals, epsilon=epsilon, alpha=alpha/2, beta=1 - alpha/2, covariate=covariate, G=G, time_col=time_col, event_col=event_col, alternative='composite', rho=1, plot=False, suffix=suffix, balanced_survivals=balanced_survivals)

    log_belief_ratio_private_distributed_geometric_mean = num_hospitals / 2**(log_belief_ratio_private_distributed.shape[-1]) * log_belief_ratio_private_distributed.mean(1)[:, -1]
    log_belief_ratio_distributed = num_hospitals / 2**(log_belief_ratio_distributed.shape[-1]) * log_belief_ratio_distributed[:, -1]

    p_values = np.zeros(num_hospitals)

    for i in range(num_hospitals):
        if bootstrap:
            p_values[i] = np.mean(log_belief_ratios_private_distributed_geometric_mean_null[i, :] > log_belief_ratio_private_distributed_geometric_mean[i])
        else:
            p_values[i] = 1 - scipy.stats.chi2.cdf(log_belief_ratio_private_distributed_geometric_mean[i] + 1, num_hospitals)

    print(f'Decentralized test: Test statistics = {log_belief_ratio_private_distributed_geometric_mean}, No DP statistics: {log_belief_ratio_distributed}, Threshold (alpha = {alpha}) = {threshold_distributed}, P-values = {p_values}')
    print(f'Centralized test: Test statistic = {lbr_centralized}, Threshold (alpha = {alpha}) = {threshold_centralized}, P-value: {p_value_centralized}')

    fig, ax = plt.subplots(1, 2, figsize=(6, 3))

    sns.histplot(p_values, ax=ax[0], kde=True)
    ax[0].set_title('P-values')
    sns.despine()

    sns.histplot(log_belief_ratio_private_distributed_geometric_mean, ax=ax[1], kde=True)
    ax[1].set_title('Test Statistics')
    sns.despine()

    fig.tight_layout()
