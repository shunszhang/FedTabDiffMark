"""Reproduce the Philadelphia non-federated fidelity heatmap in Fig. 2(a)."""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


CLIENT_LABELS = [r'$\omega_1$', r'$\omega_2$', r'$\omega_3$', r'$\omega_4$', r'$\omega_5$', 'all']
FIDELITY_SCORES = np.array([
    [0.83, 0.05, 0.07, 0.08, 0.05, 0.27],
    [0.09, 0.76, 0.09, 0.11, 0.05, 0.26],
    [0.04, 0.05, 0.63, 0.11, 0.07, 0.21],
    [0.05, 0.05, 0.07, 0.67, 0.06, 0.39],
    [0.04, 0.06, 0.07, 0.08, 0.62, 0.24],
    [0.84, 0.78, 0.70, 0.70, 0.67, 0.76],
])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='nonfederated_fidelity_philadelphia.png')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()

    sns.set_theme(style='white')
    figure, axis = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        FIDELITY_SCORES,
        annot=True,
        fmt='.2f',
        cmap='coolwarm_r',
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5,
        xticklabels=CLIENT_LABELS,
        yticklabels=CLIENT_LABELS,
        cbar_kws={'label': 'Fidelity score'},
        ax=axis,
    )
    axis.set_title('Non-Federated (FinDiff)\nPhiladelphia')
    axis.set_xlabel('client eval')
    axis.set_ylabel('client train')
    figure.tight_layout()
    figure.savefig(args.output, dpi=300, bbox_inches='tight')
    if args.show:
        plt.show()


if __name__ == '__main__':
    main()
