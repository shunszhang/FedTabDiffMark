# FedTabDiff + sampling-time TabWak watermark

This directory implements federated diffusion synthesis for mixed-type tabular
data and adds a keyed sampling-time watermark to the final aggregated model.

`main.py` controls it with `watermark_method` (`none`, `tabwak`, or `gs`) and
`watermark_key`.  The default `tabwak` creates paired, key-permuted signs in
the initial Gaussian noise before server-side reverse diffusion.  No client
data, local optimizer, or FedAvg parameter is modified.

At server evaluation rounds the returned Flower metrics include
`watermark_accuracy`, `watermark_z_score`, and `watermark_p_value`.  These are
latent-noise detection metrics.  For detection from a released CSV, first use a
model-specific diffusion inversion to recover the initial noise, then call
`detect_noise_watermark` in `watermark.py`; the original stochastic DDPM
sampler has no exact CSV-to-noise inverse.

Implementation of the paper: "FedTabDiff: Federated Learning of Diffusion Models for Synthetic Mixed-Type Tabular Data Generation" [link](https://arxiv.org/abs/2401.06263)

