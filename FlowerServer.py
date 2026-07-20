from typing import Dict

import torch
from utils import set_parameters, collect_fidelity,collect_coverage, collect_fidelity, collect_utility
from fedtabdiff_modules import init_model, generate_samples, decode_samples, invert_published_samples
from watermark import detect_noise_watermark
import flwr as fl
from sdv.metadata import SingleTableMetadata
from sdmetrics.single_table import DCRBaselineProtection
from logging import INFO, DEBUG
from flwr.common.logger import log
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier



def get_evaluate_server_fn(test_loader, exp_params):
    """The evaluate function for the server. It will be executed by Flower after every round.

    Args:
        test_loader (torch.utils.data.DataLoader): test data loader
        exp_params (dict): experiment parameters

    Returns:
        function: evaluate function
    """
    def evaluate_server(
            server_round: int,
            parameters: fl.common.NDArrays,
            config: Dict[str, fl.common.Scalar],
    ):
        """Evaluate the centralized model (server) on the locally held test set.

        Args:
            server_round (int): server iteration round 
            parameters (fl.common.NDArrays): model parameters
            config (Dict[str, fl.common.Scalar]): configuration dictionary

        Returns:
            dict: Server-side fidelity score
        """
        fidelity_score = {}
        # evaluate server every eval_rate_server rounds
        if server_round==10:
        # if (server_round % exp_params['eval_rate_server'] == 0) and (server_round > 0):

            # initialize model
            synthesizer, diffuser = init_model(exp_params=exp_params)
            synthesizer = synthesizer.to(exp_params['device'])

            # Update model with the latest parameters
            log(INFO, f"[Server evaluation, server round: {server_round}")
            set_parameters(synthesizer, parameters)  
            
            # get test set and label
            # print(f"Loading eval set")
            test_set, test_label = test_loader
            
            # generate new samples
            watermark_method = exp_params.get('watermark_method', 'none')
            watermark_sampler = exp_params.get('watermark_sampler', 'ddpm')

            if watermark_method != 'none' and watermark_sampler not in {'ddim', 'bdia', 'dia'}:
                raise ValueError('Watermarked releases require the deterministic DDIM or BDIA sampler')
            
            generated_samples,initial_noise, _ = generate_samples(
                synthesizer=synthesizer,
                diffuser=diffuser,
                encoded_dim=exp_params['encoded_dim'],
                last_diff_step=exp_params['diffusion_steps'],
                label=test_label,
                watermark_method=watermark_method,
                watermark_key=exp_params.get('watermark_key', 217),
                return_initial_noise=True,
                sampler=watermark_sampler,
            )

            if exp_params.get('watermark_method', 'none') == 'none' or exp_params.get('watermark_method', 'none') == 'tabwak':
                ori_watermark_score = detect_noise_watermark(
                    initial_noise,
                    method=exp_params['watermark_method'],
                    key=exp_params.get('watermark_key', 217),
                )
                fidelity_score.update({f'watermark_{k}': v for k, v in ori_watermark_score.items() if k != 'method'})
                log(INFO, f"Watermark accuracy {ori_watermark_score['accuracy']:.4f}, z {ori_watermark_score['z_score']:.2f}")

            # decode generated samples, i.e. numeric upscaling + categorical inverse encoding
            generated_features_df = decode_samples(
                samples=generated_samples,
                cat_dim=exp_params['cat_dim'],
                n_cat_emb=exp_params['n_cat_emb'],
                num_attrs=exp_params['num_attrs'],
                cat_attrs=exp_params['cat_attrs'],
                num_scaler=exp_params['num_scaler'],
                vocab_per_attr=exp_params['vocab_per_attr'],
                label_encoder=exp_params['label_encoder'],
                embeddings=synthesizer.get_embeddings()
            )
            generated_samples_df = generated_features_df.copy()
            generated_samples_df[exp_params['label_name']] = exp_params[
                'class_encoder'
            ].inverse_transform(test_label.detach().cpu().numpy())

            if watermark_method == 'none'  or  watermark_method == 'tabwak':
                recovered_noise = invert_published_samples(
                    samples=generated_samples_df,
                    synthesizer=synthesizer,
                    diffuser=diffuser,
                    last_diff_step=exp_params['diffusion_steps'],
                    num_attrs=exp_params['num_attrs'],
                    cat_attrs=exp_params['cat_attrs'],
                    num_scaler=exp_params['num_scaler'],
                    label_encoder=exp_params['label_encoder'],
                    class_encoder=exp_params['class_encoder'],
                    label_column=exp_params['label_name'],
                    labels=test_label,
                    sampler=watermark_sampler,
                )
                
                cosine = torch.nn.functional.cosine_similarity(
                initial_noise.flatten(), recovered_noise.flatten(), dim=0
                )
                mse = torch.mean((initial_noise - recovered_noise) ** 2)
                sign_accuracy = (initial_noise.sign() == recovered_noise.sign()).float().mean()

                watermark_score = detect_noise_watermark(
                    recovered_noise,
                    method=watermark_method,
                    key=exp_params.get('watermark_key', 217),
                )
                fidelity_score.update({
                    f'watermark_{key}': value
                    for key, value in watermark_score.items()
                    if key != 'method'
                })
                log(
                    INFO,
                    f"Recovered watermark accuracy {watermark_score['accuracy']:.4f}, "
                    f"z {watermark_score['z_score']:.2f}",
                )



            # initialize svd metadata
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(data=test_set)

            # collect Privacy
            dcr_num_rows_subsample = min(
                exp_params.get('dcr_num_rows_subsample', 1000),
                len(test_set),
                len(generated_samples_df),
            )
            dcr_breakdown = DCRBaselineProtection.compute_breakdown(
                real_data=test_set,
                synthetic_data=generated_features_df,
                metadata=metadata.to_dict(),
                num_rows_subsample=dcr_num_rows_subsample,
                num_iterations=exp_params.get('dcr_num_iterations', 1),
            )
            fidelity_score.update({
                'dcr_baseline_protection': float(dcr_breakdown['score']),
                'dcr_median_to_real_synthetic': float(
                    dcr_breakdown['median_DCR_to_real_data']['synthetic_data']
                ),
                'dcr_median_to_real_random': float(
                    dcr_breakdown['median_DCR_to_real_data']['random_data_baseline']
                ),
            })

            # collect utility score
            fidelity_score.update(collect_utility(
                synthetic_data=generated_features_df,
                synthetic_labels=test_label,
                real_data=test_set,
                real_labels=test_label,
                exp_params=exp_params,
            ))
             # collect coverage score
            fidelity_score.update(collect_coverage(
                real_data=test_set,
                synthetic_data=generated_features_df,
                metadata=metadata,
            ))

            # collect fidelity score
            fidelity_score.update(collect_fidelity(
                real_data=test_set,
                synthetic_data=generated_features_df,
                metadata=metadata)
                )

            log(
                INFO,
                f"Server-side fidelity {fidelity_score.get('fidelity')}, "
                f"utility {fidelity_score.get('utility')}, "
                f"coverage {fidelity_score.get('coverage')}",
            )
        
        return None, fidelity_score

    return evaluate_server
