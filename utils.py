import numpy as np
from collections import OrderedDict
from typing import List
import torch
from sdmetrics.single_column import KSComplement, TVComplement
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier


def get_parameters(net) -> List[np.ndarray]:
    """ Get the parameters of a model.

    Args:
        net (torch model): torch model

    Returns:
        List[np.ndarray]: extracted model parameters
    """
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_parameters(net, parameters: List[np.ndarray]):
    """ Set the parameters of a model.

    Args:
        net (torch model): torch model
        parameters (List[np.ndarray]): model parameters
    """
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)


def collect_fidelity(real_data, synthetic_data, metadata):
    """ Collect column fidelity scores.
        TVComplement used for categorical columns (https://docs.sdv.dev/sdmetrics/metrics/metrics-glossary/tvcomplement)
        KSComplement used for numerical columns (https://docs.sdv.dev/sdmetrics/metrics/metrics-glossary/kscomplement)
        
    Args:
        real_data (pd.DataFrame): original data
        synthetic_data (pd.DataFrame): synthetic data
        metadata (sdv object): sdv metadata

    Returns:
        dict: column fidelity scores
    """
    fidelity = {}

    for col_name, col_meta in metadata.columns.items():
        if col_meta['sdtype'] == 'categorical':
            score = TVComplement.compute(real_data=real_data[col_name], synthetic_data=synthetic_data[col_name])
        elif col_meta['sdtype'] == 'numerical':
            score = KSComplement.compute(real_data=real_data[col_name], synthetic_data=synthetic_data[col_name])
        else:
            raise Exception('undefined column type')

        fidelity[col_name] = score
    fidelity_score = {'fidelity': np.mean(list(fidelity.values()))}

    return fidelity_score
def collect_utility(synthetic_data, synthetic_labels, real_data, real_labels, exp_params):
    """Measure TSTR utility with the five classifiers used in FedTabDiff."""
    classifiers = {
        'random_forest': RandomForestClassifier(random_state=exp_params['seed']),
        'decision_tree': DecisionTreeClassifier(random_state=exp_params['seed']),
        'logistic_regression': LogisticRegression(
            max_iter=1000,
            random_state=exp_params['seed'],
        ),
        'adaboost': AdaBoostClassifier(random_state=exp_params['seed']),
        'naive_bayes': GaussianNB(),
    }
    synthetic_labels = synthetic_labels.detach().cpu().numpy()
    real_labels = real_labels.detach().cpu().numpy()
    synthetic_features = synthetic_data.copy()
    real_features = real_data.copy()
    for column_name in exp_params['cat_attrs']:
        synthetic_features[column_name] = exp_params['label_encoder'].transform(
            synthetic_features[column_name]
        )
        real_features[column_name] = exp_params['label_encoder'].transform(
            real_features[column_name]
        )

    utility_scores = {}
    for classifier_name, classifier in classifiers.items():
        classifier.fit(synthetic_features, synthetic_labels)
        utility_scores[f'utility_{classifier_name}'] = float(
            accuracy_score(real_labels, classifier.predict(real_features))
        )

    utility_scores['utility'] = float(sum(utility_scores.values()) / len(classifiers))
    return utility_scores


def collect_coverage(real_data, synthetic_data, metadata):
    """Measure column coverage using the FedTabDiff categorical and numeric formulas."""
    coverage_scores = []

    for column_name, column_metadata in metadata.columns.items():
        real_column = real_data[column_name]
        synthetic_column = synthetic_data[column_name]

        if column_metadata['sdtype'] == 'categorical':
            real_values = set(real_column.dropna())
            synthetic_values = set(synthetic_column.dropna())
            if not real_values:
                score = 1.0
            else:
                score = len(real_values & synthetic_values) / len(real_values)
        elif column_metadata['sdtype'] == 'numerical':
            real_minimum = real_column.min()
            real_maximum = real_column.max()
            synthetic_minimum = synthetic_column.min()
            synthetic_maximum = synthetic_column.max()
            real_range = real_maximum - real_minimum

            if real_range == 0:
                score = float(synthetic_minimum <= real_minimum <= synthetic_maximum)
            else:
                lower_gap = (synthetic_minimum - real_minimum) / real_range
                upper_gap = (real_maximum - synthetic_maximum) / real_range
                score = max(0.0, 1.0 - max(lower_gap, 0.0) - max(upper_gap, 0.0))
        else:
            raise Exception('undefined column type')

        coverage_scores.append(score)

    return {'coverage': float(np.mean(coverage_scores))}
