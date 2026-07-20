import pandas as pd
from tqdm import tqdm
# models
from MLPSynthesizer import MLPSynthesizer
from BaseDiffuser import BaseDiffuser
import numpy as np
from torch import optim
import torch
from torch import nn
from flwr.common.logger import log
from logging import INFO, DEBUG
from watermark import watermark_noise

def init_model(exp_params):
    """ Initialize model

    Args:
        exp_params (dict): experiment parameters

    Returns:
        synthesizer: synthesizer model
        diffuser: diffuser model
    """
    log(INFO, f"Initializing FedTabDiff model")
    # define synthesizer
    synthesizer = MLPSynthesizer(
        d_in=exp_params['encoded_dim'],
        hidden_layers=exp_params['mlp_layers'],
        activation=exp_params['activation'],
        n_cat_tokens=exp_params['n_cat_tokens'],
        n_cat_emb=exp_params['n_cat_emb'],
        n_classes=exp_params['n_classes'],
        embedding_learned=False
    )
    device = torch.device(exp_params['device'])
    synthesizer = synthesizer.to(device)

    # define diffuser
    diffuser = BaseDiffuser(
        total_steps=exp_params['diffusion_steps'],
        beta_start=exp_params['diffusion_beta_start'],
        beta_end=exp_params['diffusion_beta_end'],
        device=device,
        scheduler=exp_params['scheduler'])

    return synthesizer, diffuser


def train_model(synthesizer, diffuser, train_loader, exp_params, optimizer=None):
    """ Training function for FedTabDiff

    Args:
        synthesizer: synthesizer model
        diffuser: diffuser model
        train_loader (torch data loader): training data loader
        exp_params (dict): experiment parameters
        optimizer (torch optimizer, optional): optimizer. Defaults to None.

    Returns:
        float: training loss
    """
    device = exp_params['device']
    client_rounds = exp_params['client_rounds']
    
    # init optimizer
    parameters = filter(lambda p: p.requires_grad, synthesizer.parameters())
    if optimizer is None:
        optimizer = optim.Adam(parameters, lr=exp_params['learning_rate'])
    
    # init loss function
    loss_fnc = nn.MSELoss()
    total_losses = []
    
    # iterate over client rounds
    round = 0

    # iterate over distinct mini-batches
    for _, (batch_cat, batch_num, batch_y) in enumerate(train_loader):
        
        # set network in training mode
        synthesizer.train()
        synthesizer.to(device)

        # move batch to device
        batch_cat = batch_cat.to(device)
        batch_num = batch_num.to(device)
        batch_y = batch_y.to(device)

        # sample timestamps t
        timesteps = diffuser.sample_timesteps(n=batch_cat.shape[0])

        # get cat embeddings
        batch_cat_emb = synthesizer.embed_categorical(x_cat=batch_cat)

        # concat cat & num
        batch_cat_num = torch.cat((batch_cat_emb, batch_num), dim=1)
        
        # add noise
        batch_noise_t, noise_t = diffuser.add_gauss_noise(x_num=batch_cat_num, t=timesteps)
        
        # conduct forward encoder/decoder pass
        predicted_noise = synthesizer(x=batch_noise_t, timesteps=timesteps, label=batch_y)

        # compute train loss
        train_losses = loss_fnc(
            input=noise_t,
            target=predicted_noise,
        )

        # reset encoder and decoder gradients
        optimizer.zero_grad()

        # run error back-propagation
        train_losses.backward()

        # optimize encoder and decoder parameters
        optimizer.step()

        # collect rec error losses
        total_losses.append(train_losses.detach().cpu().numpy())

        round += 1
        if round >= client_rounds:
            break

    # average of rec errors
    total_losses_mean = np.mean(np.array(total_losses)).item()

    return total_losses_mean


@torch.no_grad()
def generate_samples(
        synthesizer,
        diffuser,
        encoded_dim,
        last_diff_step,
        n_samples=None, 
        label=None,
        watermark_method="none",
        watermark_key=217,
        return_initial_noise=False,
        sampler="ddpm",
    ):
    """ Generation of samples. 
        For unconditional sampling use n_samples, for conditional sampling provide label.

    Args:
        synthesizer (_type_): synthesizer model
        diffuser (_type_): diffuzer model
        encoded_dim (int): transformed data dimension 
        last_diff_step (int): total number of diffusion steps
        n_samples (int, optional): number of samples to sample. Defaults to None.
        label (tensor, optional): list of labels for conditional sampling. Defaults to None.

    Returns:
        torch.Tensor: matrix of generated samples
    """
    device = next(synthesizer.parameters()).device
    if (n_samples is None) and (label is None):
        raise Exception("either n_samples or label needs to be given")

    if label is not None:
        n_samples = len(label)
        
    # Watermarking is deliberately a sampling-side operation: only the server
    # (or another authorized model owner) needs the key, and client training and
    # FedAvg aggregation remain unchanged.

    z_norm = torch.randn((n_samples, encoded_dim)).float()

    if watermark_method.lower() == 'none':
        watermark_metadata = {
            'method': 'none',
            'key': int(watermark_key),
            'paired_dim': 0,
        }
    else:
        z_norm, watermark_metadata = watermark_noise(
            z_norm, method=watermark_method, key=watermark_key
        )
    z_norm = z_norm.to(device)
    initial_noise = z_norm.detach().clone() if return_initial_noise else None

    if label is not None:
        label = label.to(device)

    sampler = sampler.lower()
    if sampler == 'dia':
        sampler = 'bdia'
    if sampler not in {'ddpm', 'ddim', 'bdia'}:
        raise ValueError("sampler must be one of: ddpm, ddim, bdia")

    synthesizer.eval()

    z_pairs = [z_norm, z_norm] if sampler == 'bdia' else None

    # iterate over diffusion steps
    pbar = tqdm(iterable=reversed(range(0, last_diff_step)))
    for i in pbar:

        # update progress bar
        pbar.set_description(f"SAMPLING STEP: {i:4d}")

        # sample timestamps t
        t = torch.full((n_samples,), i, dtype=torch.long).to(device)

        # conduct forward encoder/decoder pass
        model_out = synthesizer(z_norm, t, label)

        model_input = z_pairs[1] if sampler == 'bdia' else z_norm
        model_out = synthesizer(model_input, t, label)

        # reverse diffusion step, i.e. noise removal
        if sampler == 'bdia':
            if i == last_diff_step - 1:
                z_pairs[1] = diffuser.ddim_sample_step(model_out, z_pairs[0], t)
            else:
                previous_sample = diffuser.bdia_sample_step(model_out, z_pairs, t)
                z_pairs[0] = z_pairs[1]
                z_pairs[1] = previous_sample
        elif sampler == 'ddim':
            z_norm = diffuser.ddim_sample_step(model_out, z_norm, t)
        else:
            z_norm = diffuser.p_sample_gauss(model_out, z_norm, t)

    if sampler == 'bdia':
        z_norm = z_pairs[0]

    if return_initial_noise:
        return z_norm, initial_noise, watermark_metadata
    return z_norm


@torch.no_grad()
def invert_published_samples(
        samples,
        synthesizer,
        diffuser,
        last_diff_step,
        num_attrs=None,
        cat_attrs=None,
        num_scaler=None,
        label_encoder=None,
        class_encoder=None,
        label_column=None,
        labels=None,
        sampler='ddim',
        latents_aux=None,
    ):
    """Recover approximate initial DDIM noise from a table or latent tensor.

    A tensor input is intended only for inversion diagnostics before table
    decoding. Published-table inversion requires the conditional label column.
    """
    device = next(synthesizer.parameters()).device
    if isinstance(samples, torch.Tensor):
        if labels is None:
            raise ValueError(
                "Latent-tensor inversion requires the generation labels via 'labels'."
            )
        z_norm = samples.detach().to(device=device, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    else:
        required_args = {
            'num_attrs': num_attrs,
            'cat_attrs': cat_attrs,
            'num_scaler': num_scaler,
            'label_encoder': label_encoder,
            'class_encoder': class_encoder,
            'label_column': label_column,
        }
        missing_args = [name for name, value in required_args.items() if value is None]
        if missing_args:
            raise ValueError(
                f"Table inversion requires: {', '.join(missing_args)}"
            )
        if label_column not in samples.columns:
            raise ValueError(
                f"Published samples must include the conditional label column '{label_column}'"
            )

        numeric_values = num_scaler.transform(samples[num_attrs])
        numeric_latent = torch.as_tensor(
            numeric_values,
            dtype=torch.float32,
            device=device,
        )
        categorical_tokens = samples[cat_attrs].astype(str).apply(label_encoder.transform)
        categorical_tokens = torch.as_tensor(
            categorical_tokens.values,
            dtype=torch.long,
            device=device,
        )
        categorical_latent = synthesizer.embed_categorical(categorical_tokens)
        z_norm = torch.cat((categorical_latent, numeric_latent), dim=1)
        labels = class_encoder.transform(samples[label_column].fillna('NA'))
        labels = torch.as_tensor(labels, dtype=torch.long, device=device)

    if z_norm.shape[0] != labels.shape[0]:
        raise ValueError("The number of latent samples and labels must match.")

    sampler = sampler.lower()
    if sampler == 'dia':
        sampler = 'bdia'
    if sampler not in {'ddim', 'bdia'}:
        raise ValueError("inversion sampler must be one of: ddim, bdia")

    if latents_aux is not None:
        latents_aux = torch.as_tensor(
            latents_aux,
            dtype=torch.float32,
            device=device,
        )
        if latents_aux.shape != z_norm.shape:
            raise ValueError("latents_aux must have the same shape as samples")

    synthesizer.eval()
    pbar = tqdm(iterable=range(0, last_diff_step - 1))
    z_pairs = None
    for step in pbar:
        pbar.set_description(f"INVERSION STEP: {step:4d}")
        timesteps = torch.full(
            (len(samples),),
            step,
            dtype=torch.long,
            device=device,
        )
        
        if sampler == 'bdia':
            if step == 0:
                z_pairs = [z_norm if latents_aux is None else latents_aux, z_norm]
                continue
            model_out = synthesizer(z_pairs[1], timesteps, labels)
            next_sample = diffuser.bdia_inverse_step(model_out, z_pairs, timesteps)
            z_pairs[0] = z_pairs[1]
            z_pairs[1] = next_sample
        else:
            model_out = synthesizer(z_norm, timesteps, labels)
            z_norm = diffuser.ddim_inverse_step(model_out, z_norm, timesteps)

    if sampler == 'bdia':
        z_norm = z_pairs[1]


    return z_norm

def decode_samples(
        samples,
        cat_dim,
        n_cat_emb,
        num_attrs,
        cat_attrs,
        num_scaler,
        vocab_per_attr,
        label_encoder,
        embeddings,
    ):
    """ Decoding function for unscaling numeric attributes and inverse encoding of categorical attributes.
        Used once synthetic data is generated. 

    Args:
        sample (tensor): input samples for decoding
        cat_dim (int): categorical dimension
        n_cat_emb (int): size of categorical embeddings
        num_attrs (list): numeric attributes
        cat_attrs (list): categorical attributes
        num_scaler (_type_): numeric scaler from sklearn
        vocab_per_attr (dict): vocabulary of distinct values in attribute
        label_encoder (_type_): categorical encoder
        embeddings (_type_): embeddings

    Returns:
        pandas DataFrame: decoded samples
    """

    # split sample into numeric and categorical parts
    # samples = samples.cpu().numpy()
    samples_num = samples[:, cat_dim:]
    samples_cat = samples[:, :cat_dim]

    # denormalize numeric attributes
    z_norm_upscaled = num_scaler.inverse_transform(samples_num.cpu().numpy())
    z_norm_df = pd.DataFrame(z_norm_upscaled, columns=num_attrs)

    # reshape back to batch_size * n_dim_cat * cat_emb_dim
    samples_cat = samples_cat.reshape(-1, len(cat_attrs), n_cat_emb)

    # compute batch-wise calculation of distances because for datasets with large number of embedding tokens can be memory costly
    batch_size = 2048
    n_samples = len(samples)
    z_cat_df_list = []

    # iterate over generated categorical samples
    for i in range(0, n_samples, batch_size):
        # get batch of samples
        samples_cat_subset = samples_cat[i: i+batch_size]
        
        # compute pairwise distances between embeddings and generated samples
        distances = torch.cdist(x1=embeddings, x2=samples_cat_subset)

        # create temp dataframes for collection of intermediate results
        z_cat_df_temp = pd.DataFrame(index=range(len(samples_cat_subset)), columns=cat_attrs)

        for attr_idx, attr_name in enumerate(cat_attrs):
        
            # get vocab indices for attribute
            attr_emb_idx = list(vocab_per_attr[attr_name])
        
            # get distances for attribute
            attr_distances = distances[:, attr_emb_idx, attr_idx]
        
            # get nearest embedding index
            _, nearest_idx = torch.min(attr_distances, dim=1)
        
            # convert to numpy
            nearest_idx = nearest_idx.cpu().numpy()
        
            # map emb indices back to column indices
            z_cat_df_temp[attr_name] = np.array(attr_emb_idx)[nearest_idx]

        # collect temp DFs            
        z_cat_df_list.append(z_cat_df_temp)

    # concat DFs
    z_cat_df = pd.concat(z_cat_df_list, ignore_index=True)

    # inverse transform categorical attributes
    z_cat_df = z_cat_df.apply(label_encoder.inverse_transform)
    
    # concat numeric and categorical attributes
    sample_decoded = pd.concat([z_cat_df, z_norm_df], axis=1)

    return sample_decoded
