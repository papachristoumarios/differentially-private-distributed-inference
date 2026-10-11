"""Shared figure styling and belief-plot helpers.

``PALETTE`` / ``apply_style`` are the seaborn setup shared by the notebook and
the driver scripts, so every figure renders with the paper's colors.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PALETTE = ['#e67e22', '#f1c40f', '#3498db', '#7f8c8d', '#c0392b', '#34495e', '#2980b9']


def apply_style():
    """Set the seaborn palette used by every figure in the paper."""
    sns.set_palette(PALETTE)


def plot_beliefs_graph(G, A, beliefs, log_belief_ratios, titles, suptitle='', outfile=None, node_layout='circular', t=-1):
    # Imported lazily: netgraph is needed only by this one figure, and keeping it
    # off the module import path lets the rest of dpsl run without it.
    import netgraph

    fig, ax = plt.subplots(1, len(beliefs), figsize=(3 * len(beliefs), 3))

    cmap = plt.cm.get_cmap('Reds')

    n = len(G)

    for i, belief in enumerate(beliefs):

        node_color = {i: 'white' for i in range(n)}
        edge_color = {(i, j): cmap(A[i, j]) for i, j in G.edges()}

        node_labels = {i: f'{i + 1}\n({belief[i, t]:.2f})' for i in range(n)}
        node_label_fontdict=dict(color='black', weight='bold')

        netgraph.Graph(G, ax=ax[i], node_size=10, edge_width=1.5, node_labels=node_labels, node_label_fontdict=node_label_fontdict, node_color=node_color, edge_color=edge_color, node_layout=node_layout)

        plt.Normalize(vmin=0, vmax=1)

        ax[i].set_title(titles[i])

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    plt.colorbar(sm)

    fig.suptitle(suptitle)

    fig.tight_layout()

    if outfile is not None:
        fig.savefig(outfile, bbox_inches='tight')


def plot_beliefs_barplot(beliefs, labels, threshold, suptitle='', outfile=None, t=-1):
    fig, ax = plt.subplots(1, 1, figsize=(3, 3))

    records = []

    for i, (belief, label) in enumerate(zip(beliefs, labels)):
        for j in range(belief.shape[0]):
            record = {
                'Hospital' : j + 1,
                'Belief' : belief[j, t],
                'Hypothesis' : label
            }

            records.append(record)

    records = pd.DataFrame(records)

    if threshold:
        ax.axhline(threshold, color='black', linestyle='--', label='Threshold')

    sns.barplot(x='Hospital', y='Belief', hue='Hypothesis', data=records, ax=ax)

    ax.set_title(suptitle)

    ax.set_ylim([0, 1])

    sns.despine()

    fig.tight_layout()

    if outfile is not None:
        fig.savefig(outfile, bbox_inches='tight')


def panel_label(ax, letter, x=-0.18, y=1.04, fontsize=14):
    """Bold panel letter ("A", "B", ...) at the top-left corner of `ax`, outside the axes box.
    Coordinates are axes fractions, so the letter scales with the panel when figures are
    composed into the paper's multi-panel figures (see dpsl.compose)."""
    return ax.text(x, y, letter, transform=ax.transAxes, fontsize=fontsize, fontweight="bold",
                   va="bottom", ha="left", clip_on=False)
