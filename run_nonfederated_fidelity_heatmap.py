"""Train non-federated FinDiff models and compute the Fig. 2(a) fidelity matrix."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, QuantileTransformer
from torch.utils.data import DataLoader, TensorDataset

from FlowerClient import FlowerClient
from fedtabdiff_modules import init_model
from utils import get_parameters


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', default='data/city_payments_fy2017.csv.zip')
    parser.add_argument('--rounds', type=int, default=1000)
    parser.add_argument('--test-size', type=float, default=0.0)
    parser.add_argument('--output-dir', type=Path, default=Path('results/nonfederated_fidelity'))
    parser.add_argument('--show', action='store_true')
    return parser.parse_args()


def build_experiment_parameters():
    return {
        'seed': 111,
        'batch_size': 512,
        'n_cat_emb': 2,
        'learning_rate': 1e-4,
        'mlp_layers': [1024, 1024, 1024, 1024],
        'activation': 'lrelu',
        'diffusion_steps': 500,
        'diffusion_beta_start': 1e-4,
        'diffusion_beta_end': 0.02,
        'scheduler': 'linear',
        'client_rounds': 20,
        'eval_rate_client': 1,
        'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
    }


def prepare_data(data_path, test_size, exp_params):
    train_raw = pd.read_csv(data_path)
    train_raw.columns = [column.replace('_', ' ') for column in train_raw.columns]
    categorical_columns = [
        'fm',
        'check date',
        'department title',
        'character title',
        'sub obj title',
        'vendor name',
        'contract description',
    ]
    numerical_columns = ['transaction amount']
    label_column = 'doc ref no prefix definition'
    top_labels = train_raw[label_column].value_counts().nlargest(5).index
    train_raw = train_raw[train_raw[label_column].isin(top_labels)].reset_index(drop=True)

    for column_name in categorical_columns:
        train_raw[column_name] = column_name + '_' + train_raw[column_name].astype(str)

    class_encoder = LabelEncoder().fit(train_raw[label_column].fillna('NA'))
    labels = class_encoder.transform(train_raw[label_column].fillna('NA'))
    train = train_raw[[*categorical_columns, *numerical_columns]].copy()
    train[categorical_columns] = train[categorical_columns].astype(str)

    numerical_scaler = QuantileTransformer(
        output_distribution='normal',
        random_state=exp_params['seed'],
    )
    numerical_scaled = numerical_scaler.fit_transform(train[numerical_columns])
    vocabulary = np.unique(train[categorical_columns])
    categorical_encoder = LabelEncoder().fit(vocabulary)
    categorical_scaled = train[categorical_columns].apply(categorical_encoder.transform)

    exp_params.update({
        'n_cat_tokens': len(vocabulary),
        'n_classes': len(np.unique(labels)),
        'cat_dim': exp_params['n_cat_emb'] * len(categorical_columns),
        'encoded_dim': exp_params['n_cat_emb'] * len(categorical_columns) + len(numerical_columns),
        'vocab_per_attr': {
            column_name: set(categorical_scaled[column_name])
            for column_name in categorical_columns
        },
        'num_scaler': numerical_scaler,
        'num_attrs': numerical_columns,
        'cat_attrs': categorical_columns,
        'label_encoder': categorical_encoder,
    })

    all_indices = np.arange(len(labels))
    if test_size == 0:
        client_indices = all_indices
        evaluation_indices = all_indices
    else:
        client_indices, evaluation_indices = train_test_split(
            all_indices,
            test_size=test_size,
            random_state=exp_params['seed'],
            stratify=labels,
        )
    label_keys = np.unique(labels)
    train_partitions = {
        key: client_indices[labels[client_indices] == key]
        for key in label_keys
    }
    evaluation_partitions = {
        key: evaluation_indices[labels[evaluation_indices] == key]
        for key in label_keys
    }
    tensors = {
        'categorical': torch.LongTensor(categorical_scaled.values),
        'numerical': torch.FloatTensor(numerical_scaled),
        'labels': torch.LongTensor(labels),
    }
    return train, tensors, label_keys, train_partitions, evaluation_partitions


def make_train_loader(tensors, indices, batch_size):
    dataset = TensorDataset(
        tensors['categorical'][indices],
        tensors['numerical'][indices],
        tensors['labels'][indices],
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def make_evaluation_set(train, labels, indices):
    return train.iloc[indices].reset_index(drop=True), labels[indices]


def train_model(client_id, train_loader, evaluation_set, initial_parameters, rounds, exp_params):
    client = FlowerClient(client_id, train_loader, evaluation_set, exp_params)
    parameters = [parameter.copy() for parameter in initial_parameters]
    for server_round in range(1, rounds + 1):
        parameters, _, _ = client.fit(parameters, {'server_round': server_round})
    return client, parameters


def evaluate_model(client, parameters, evaluation_set, train_label, evaluation_label, exp_params):
    client.test_loader = evaluation_set
    print(
        f'[Heatmap] train model={train_label}, '
        f'evaluate data={evaluation_label}, n_samples={len(evaluation_set[0])}'
    )
    _, _, metrics = client.evaluate(
        parameters,
        {'server_round': exp_params['eval_rate_client']},
    )
    fidelity_score = metrics['fidelity']
    print(
        f'[Heatmap] train model={train_label}, '
        f'evaluate data={evaluation_label}, fidelity={fidelity_score:.6f}'
    )
    return fidelity_score


def plot_heatmap(fidelity_scores, labels, output_path, show):
    sns.set_theme(style='white')
    figure, axis = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        fidelity_scores,
        annot=True,
        fmt='.2f',
        cmap='coolwarm_r',
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5,
        xticklabels=labels,
        yticklabels=labels,
        cbar_kws={'label': 'Fidelity score'},
        ax=axis,
    )
    axis.set_title('Non-Federated (FinDiff)\nPhiladelphia')
    axis.set_xlabel('client eval')
    axis.set_ylabel('client train')
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches='tight')
    if show:
        plt.show()


def main():
    args = parse_arguments()
    exp_params = build_experiment_parameters()
    np.random.seed(exp_params['seed'])
    torch.manual_seed(exp_params['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(exp_params['seed'])

    train, tensors, label_keys, train_partitions, evaluation_partitions = prepare_data(
        args.data_path,
        args.test_size,
        exp_params,
    )
    all_train_indices = np.concatenate(list(train_partitions.values()))
    all_evaluation_indices = np.concatenate(list(evaluation_partitions.values()))
    evaluation_sets = [
        make_evaluation_set(train, tensors['labels'], evaluation_partitions[key])
        for key in label_keys
    ]
    evaluation_sets.append(
        make_evaluation_set(train, tensors['labels'], all_evaluation_indices)
    )
    initial_synthesizer, _ = init_model(exp_params)
    initial_parameters = get_parameters(initial_synthesizer)

    trained_models = []
    for client_id, key in enumerate(label_keys):
        train_loader = make_train_loader(
            tensors,
            train_partitions[key],
            exp_params['batch_size'],
        )
        trained_models.append(train_model(
            client_id,
            train_loader,
            evaluation_sets[client_id],
            initial_parameters,
            args.rounds,
            exp_params,
        ))

    all_train_loader = make_train_loader(
        tensors,
        all_train_indices,
        exp_params['batch_size'],
    )
    trained_models.append(train_model(
        'all',
        all_train_loader,
        evaluation_sets[-1],
        initial_parameters,
        args.rounds,
        exp_params,
    ))

    plot_labels = [rf'$\omega_{index + 1}$' for index in range(len(label_keys))] + ['all']
    fidelity_scores = np.empty((len(trained_models), len(evaluation_sets)))
    for train_index, (client, parameters) in enumerate(trained_models):
        for evaluation_index, evaluation_set in enumerate(evaluation_sets):
            fidelity_scores[train_index, evaluation_index] = evaluate_model(
                client,
                parameters,
                evaluation_set,
                plot_labels[train_index],
                plot_labels[evaluation_index],
                exp_params,
            )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(fidelity_scores, index=plot_labels, columns=plot_labels).to_csv(
        args.output_dir / 'fidelity_scores.csv'
    )
    plot_heatmap(
        fidelity_scores,
        plot_labels,
        args.output_dir / 'fidelity_heatmap.png',
        args.show,
    )
    print(pd.DataFrame(fidelity_scores, index=plot_labels, columns=plot_labels))


if __name__ == '__main__':
    main()
