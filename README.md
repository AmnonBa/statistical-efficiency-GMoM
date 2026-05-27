# Statistical Efficiency of GMoM: Numerical Validation Code

This repository contains MATLAB code for the numerical experiments accompanying the manuscript

**The generalized method of moments is (almost) statistically efficient in low-SNR Gaussian latent-variable models**

by Amnon Balanov, Tamir Bendory, and Dan Edidin.

The code validates the low-SNR Fisher-information mechanism developed in the manuscript. In particular, it compares the observed Fisher information with the information captured by optimally weighted generalized method-of-moments (GMoM) estimators built from low-order Hermite features, and it includes finite-sample experiments comparing MLE with feasible and unweighted GMoM.

## Repository structure

```text
.
├── FisherGMoM_discrepancy/
│   ├── validate_fisher_gmom_identity_gmm.m
│   ├── validate_fisher_gmom_identity_mra.m
│   ├── validate_fisher_gmom_identity_permutation_group.m
│   ├── plot_fisher_gmom_runs_snr.m
│   └── print_plots.m
│
├── LayerwiseExpansion/
│   ├── validate_normalized_whole_space_scaling_gmm3.m
│   ├── validate_normalized_whole_space_scaling_mra.m
│   └── validate_block_scaling_permutation.m
│
└── FiniteSample/
    └── finite_sample_low_snr_gmom.m
```

## Requirements

The code is written in MATLAB.

Recommended:

- MATLAB R2020b or later;
- Optimization Toolbox, for `fminunc` in the finite-sample experiment.

If the Optimization Toolbox is unavailable, the finite-sample code falls back to `fminsearch`, but this may be slower and less reliable for the local optimization experiments.

## Quick start

From the repository root, add all subfolders to the MATLAB path:

```matlab
addpath(genpath(pwd));
```

Run the main Fisher--GMoM discrepancy experiments:

```matlab
out = validate_fisher_gmom_identity_gmm('K', 3, 'd', 3, 'L', 3, 'make_plots', true);
out = validate_fisher_gmom_identity_mra('d', 4, 'L', 3, 'make_plots', true);
out = validate_fisher_gmom_identity_permutation_group('d', 3, 'L', 3, 'make_plots', true);
```

Run the script that generates the discrepancy plots for several moment cutoffs:

```matlab
print_plots
```

Run the layerwise scaling experiments:

```matlab
out = validate_normalized_whole_space_scaling_gmm3();
out = validate_normalized_whole_space_scaling_mra();
out = validate_block_scaling_permutation();
```

Run the finite-sample comparison:

```matlab
results = finite_sample_low_snr_gmom();
```

## Experiments

### 1. Fisher--GMoM discrepancy

Folder: `FisherGMoM_discrepancy/`

These scripts compare the observed Fisher information matrix
\[
I_{\mathrm{obs}}
\]
with the GMoM information matrix
\[
I_{\mathrm{GMoM}} = D^\top \Sigma^{-1}D,
\]
where \(D\) is the Jacobian of the population Hermite moment vector and \(\Sigma\) is the covariance matrix of the selected Hermite feature vector.

The main prediction tested numerically is
\[
\|I_{\mathrm{obs}} - I_{\mathrm{GMoM}}\|_{\mathrm{op}} = O(\mathrm{SNR}^{L+1}),
\]
when Hermite moments up to order \(L\) are used.

Main entry points:

```matlab
out = validate_fisher_gmom_identity_gmm();
out = validate_fisher_gmom_identity_mra();
out = validate_fisher_gmom_identity_permutation_group();
```

### 2. Layerwise Fisher-information scaling

Folder: `LayerwiseExpansion/`

These scripts validate the layered low-SNR structure of the Fisher information. The code constructs informative layers from the differential moment maps and checks the predicted scaling of the Fisher and GMoM information operators after layerwise normalization.

Main entry points:

```matlab
out = validate_normalized_whole_space_scaling_gmm3();
out = validate_normalized_whole_space_scaling_mra();
out = validate_block_scaling_permutation();
```

### 3. Finite-sample comparison of MLE and GMoM

Folder: `FiniteSample/`

The finite-sample experiment compares:

1. MLE;
2. feasible GMoM using moments up to order 3;
3. unweighted GMoM using moments up to order 3;
4. feasible GMoM using moments up to order 2;
5. unweighted GMoM using moments up to order 2.

The model is a small equal-weight spherical Gaussian mixture,
\[
X \sim \frac{1}{K}\sum_{k=1}^K N(t\mu_k,I_d).
\]
The estimators are compared after permutation alignment of the component means. The output reports ordinary normalized MSE, scaled MSE under \(r=3\) and \(r=2\) normalizations, covariance traces, relative efficiency proxies, and covariance gaps relative to MLE.

Main entry point:

```matlab
results = finite_sample_low_snr_gmom();
```

## Numerical notes

The scripts use small dimensions because full Hermite tensor features grow rapidly with the ambient dimension \(d\) and maximal moment order \(L\). The feature dimension scales as
\[
d+d^2+\cdots+d^L.
\]

Several scripts use tensor-product Gauss--Hermite quadrature to approximate expectations under Gaussian mixtures or orbit models. This becomes expensive as the dimension increases.

The finite-sample experiment uses local initialization near the ground truth. This is intentional: the goal is to compare local asymptotic covariance behavior of MLE and GMoM, not to study global nonconvex optimization.

## Output conventions

Most validation functions return a struct `out` containing model parameters, tested SNR values, information matrices, operator-norm discrepancies, empirical slopes, and plotting data.

The finite-sample script returns a struct array `results`, with one entry for each pair of \(t\) and \(n\). Each entry contains normalized MSEs, scaled error summaries, covariance matrices, relative efficiency ratios, objective values, and raw squared errors.

## Reproducibility

The finite-sample script sets a fixed random seed using

```matlab
rng(1);
```

The Fisher--GMoM and layerwise scripts also use deterministic default configurations unless changed by the user. For publication-quality figures, record the MATLAB version, parameter values, and random seed used for each run.

## Citation


