function out = validate_fisher_gmom_identity_mra(varargin)
%VALIDATE_FISHER_GMOM_IDENTITY_MRA
% Numerical validation of the finite-beta Fisher--moment information identity
% for discrete cyclic multi-reference alignment (MRA).
%
% Model:
%   Y = t * T_S(theta) + X,
%   S ~ Unif{0,1,...,d-1},   X ~ N(0, I_d),
%
% where T_S is the circular-shift operator on R^d.
%
% The function compares:
%   I_obs  = observed Fisher information,
%   I_gmm  = D' * Sigma^{-1} * D,
%
% where:
%   - Sigma is the covariance matrix of the selected Hermite feature vector,
%   - D is the Jacobian of the population moment vector.
%
% The Hermite feature vector contains the full tensor-valued probabilists'
% Hermite features up to order L.
%
% -------------------------------------------------------------------------
% Usage
% -------------------------------------------------------------------------
%   out = validate_fisher_gmom_identity_mra();
%
%   out = validate_fisher_gmom_identity_mra('d', 4);
%
%   out = validate_fisher_gmom_identity_mra( ...
%       'd', 6, ...
%       'theta', [1; -0.4; 0.7; 0.2; -0.1; 0.9], ...
%       't_list', [0.30 0.25 0.20 0.15 0.10], ...
%       'L', 5, ...
%       'nGH', 9, ...
%       'make_plots', true, ...
%       'verbose', true);
%
% -------------------------------------------------------------------------
% Inputs
% -------------------------------------------------------------------------
% Name-value parameters:
%
%   'd'          : Ambient dimension. Default: 4.
%
%   'theta'      : Signal vector in R^d. Must be a numeric vector of length d.
%                  If omitted, a generic default signal is generated.
%
%   't_list'     : Vector of t = beta / sigma values. Default:
%                  [0.35 0.30 0.25 0.20 0.15 0.12 0.10 0.08]
%
%   'L'          : Maximal Hermite feature order. Default: 4.
%                  This implementation supports arbitrary positive integer L,
%                  but the cost grows very quickly with d^L.
%
%   'nGH'        : 1D Gauss-Hermite order used in tensor-product quadrature.
%                  Default: 11.
%
%   'make_plots' : Whether to generate plots. Default: true.
%
%   'verbose'    : Whether to print progress to the command window.
%                  Default: true.
%
%   'reg_factor' : Relative ridge regularization factor for Sigma.
%                  Default: 1e-12.
%
% -------------------------------------------------------------------------
% Output
% -------------------------------------------------------------------------
% The function returns a struct 'out' with fields:
%
%   out.d          : Dimension d.
%   out.L          : Hermite cutoff.
%   out.theta      : Signal used in the experiment.
%   out.t_list     : t values.
%   out.results    : Numeric array with columns:
%                    [t, SNR, ||I_obs||, ||I_gmm||, ||I_obs-I_gmm||,
%                     normalized_difference]
%   out.table      : Same information as a MATLAB table.
%   out.slope      : Fitted slope of log(||I_obs-I_gmm||) vs log(t).
%   out.ref_power  : Reference power used for normalization and plotting.
%   out.I_obs_cell : Cell array of observed Fisher matrices.
%   out.I_gmm_cell : Cell array of GMM information matrices.
%   out.diff_cell  : Cell array of differences I_obs - I_gmm.
%   out.params     : Struct containing the run parameters.
%
% -------------------------------------------------------------------------
% Notes
% -------------------------------------------------------------------------
% 1. The quadrature cost grows exponentially with d because the rule is a
%    tensor-product Gauss-Hermite rule. The feature dimension also grows as
%    d + d^2 + ... + d^L. This implementation is intended for small d and
%    moderate L.
%
% 2. For generic cyclic MRA, order 3 is often the first informative one,
%    but enlarging the selected Hermite span beyond order 3 can still reduce
%    the Fisher--GMM discrepancy.
%
% 3. If theta has accidental symmetries, the information structure may be
%    degenerate or numerically unstable. A generic signal is recommended.

    %% -------------------- Parse inputs --------------------
    p = inputParser;

    p.addParameter('d', 3, @(x) isnumeric(x) && isscalar(x) && x >= 2 && x == round(x));
    p.addParameter('theta', [], @(x) isnumeric(x) && isvector(x));
    p.addParameter('t_list', [0.50 0.45 0.40 0.35 0.30 0.25 0.20 0.15], ...
        @(x) isnumeric(x) && isvector(x) && all(x > 0));
    p.addParameter('L', 2, @(x) isnumeric(x) && isscalar(x) && x >= 1 && x == round(x));
    p.addParameter('nGH', 11, @(x) isnumeric(x) && isscalar(x) && x >= 2 && x == round(x));
    p.addParameter('make_plots', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('verbose', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('reg_factor', 1e-12, @(x) isnumeric(x) && isscalar(x) && x > 0);

    p.parse(varargin{:});

    d          = p.Results.d;
    t_list     = p.Results.t_list(:).';
    L          = p.Results.L;
    nGH        = p.Results.nGH;
    make_plots = logical(p.Results.make_plots);
    verbose    = logical(p.Results.verbose);
    reg_factor = p.Results.reg_factor;

    if isempty(p.Results.theta)
        theta = default_generic_theta(d);
    else
        theta = p.Results.theta(:);
        if numel(theta) ~= d
            error('The input theta must have length d.');
        end
    end

    ref_power = 2*L + 2;

    %% -------------------- Header --------------------
    if verbose
        fprintf('============================================================\n');
        fprintf('Validation of Fisher--GMM information identity for cyclic MRA\n');
        fprintf('Dimension d = %d, Hermite order L = %d\n', d, L);
        fprintf('============================================================\n\n');
    end

    %% -------------------- Quadrature --------------------
    [Xnodes, Wnodes] = gh_tensor_product_normal(d, nGH);
    nNodes = size(Xnodes, 1);

    if verbose
        fprintf('d = %d, parameter dimension = %d, GH nodes = %d\n', d, d, nNodes);
        fprintf('Feature dimension = %d\n\n', feature_dimension(d, L));
    end

    %% -------------------- Main loop --------------------
    nT = numel(t_list);
    results = zeros(nT, 6);

    I_obs_cell = cell(nT, 1);
    I_gmm_cell = cell(nT, 1);
    diff_cell  = cell(nT, 1);

    for it = 1:nT
        t = t_list(it);

        I_obs = observed_fisher_mra(theta, t, Xnodes, Wnodes);
        Sigma = feature_covariance_mra(theta, t, L, Xnodes, Wnodes);
        Dmat  = jacobian_population_moments_mra(theta, t, L);

        Sigma = (Sigma + Sigma.') / 2;
        reg = reg_factor * max(1, norm(Sigma, 'fro'));
        Sigma_reg = Sigma + reg * eye(size(Sigma));

        I_gmm = Dmat' * (Sigma_reg \ Dmat);

        I_obs = (I_obs + I_obs.') / 2;
        I_gmm = (I_gmm + I_gmm.') / 2;

        diffMat = I_obs - I_gmm;

        nIobs = opnorm_sym(I_obs);
        nIgmm = opnorm_sym(I_gmm);
        nDiff = opnorm_sym(diffMat);

        results(it,1) = t;
        results(it,2) = t^2;
        results(it,3) = nIobs;
        results(it,4) = nIgmm;
        results(it,5) = nDiff;
        results(it,6) = nDiff / (t^ref_power);

        I_obs_cell{it} = I_obs;
        I_gmm_cell{it} = I_gmm;
        diff_cell{it}  = diffMat;

        if verbose
            fprintf(['t = %.3f, SNR = %.4e | ||I_obs|| = %.4e, ' ...
                     '||I_gmm|| = %.4e, ||diff|| = %.4e, ' ...
                     '||diff||/t^%d = %.4e\n'], ...
                     t, t^2, nIobs, nIgmm, nDiff, ref_power, results(it,6));
        end
    end

    %% -------------------- Fit slope --------------------
    x = log(results(:,1));
    y = log(results(:,5));
    coeff = polyfit(x, y, 1);
    slope = coeff(1);

    if verbose
        fprintf('\nEstimated log-log slope for ||I_obs - I_gmm|| vs t: %.4f\n', slope);
        fprintf('Reference power used for normalization: %d\n\n', ref_power);
    end

    %% -------------------- Table --------------------
    T = array2table(results, 'VariableNames', ...
        {'t','SNR','norm_Iobs','norm_Igmm','norm_diff','normalized_diff'});

    if verbose
        disp(T);
    end

    %% -------------------- Plots --------------------
    if make_plots
        figure('Name', sprintf('MRA d=%d L=%d Fisher-GMM scaling', d, L));
        loglog(results(:,1), results(:,5), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
        refC = results(end,5) / (results(end,1)^ref_power);
        loglog(results(:,1), refC * results(:,1).^ref_power, '--', 'LineWidth', 1.5);
        grid on;
        xlabel('t = \beta / \sigma');
        ylabel('||I_{obs} - I_{GMM}||_{op}');
        title(sprintf('Cyclic MRA, d=%d, L=%d, slope = %.3f', d, L, slope));
        legend('Numerical difference', sprintf('Reference t^{%d}', ref_power), 'Location', 'best');

        figure('Name', sprintf('MRA d=%d L=%d normalized diff', d, L));
        plot(results(:,1), results(:,6), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8);
        grid on;
        xlabel('t = \beta / \sigma');
        ylabel(sprintf('||I_{obs} - I_{GMM}||_{op} / t^{%d}', ref_power));
        title(sprintf('Cyclic MRA, d=%d, L=%d', d, L));
    end

    %% -------------------- Output --------------------
    out = struct();
    out.d = d;
    out.L = L;
    out.theta = theta;
    out.t_list = t_list;
    out.results = results;
    out.table = T;
    out.slope = slope;
    out.ref_power = ref_power;
    out.I_obs_cell = I_obs_cell;
    out.I_gmm_cell = I_gmm_cell;
    out.diff_cell = diff_cell;
    out.params = struct( ...
        'd', d, ...
        'L', L, ...
        'nGH', nGH, ...
        'make_plots', make_plots, ...
        'verbose', verbose, ...
        'reg_factor', reg_factor);
end

%% ========================================================================
function theta = default_generic_theta(d)
% Construct a generic deterministic signal of length d.

    theta = zeros(d,1);
    for j = 1:d
        theta(j) = cos(0.73*j) + 0.37*sin(1.21*j) + 0.11*j;
    end

    theta = theta / norm(theta);
    theta = theta + 0.05*(1:d)';
end

%% ========================================================================
function qdim = feature_dimension(d, L)
% Total dimension d + d^2 + ... + d^L.

    qdim = 0;
    for m = 1:L
        qdim = qdim + d^m;
    end
end

%% ========================================================================
function [X, W] = gh_tensor_product_normal(d, n)
% Tensor-product Gauss-Hermite quadrature for standard normal expectation.

    [x1, w1] = gh_1d_standard_normal(n);

    grids = cell(1, d);
    wgts  = cell(1, d);
    [grids{:}] = ndgrid(x1);
    [wgts{:}]  = ndgrid(w1);

    N = numel(grids{1});
    X = zeros(N, d);
    W = ones(N, 1);

    for j = 1:d
        X(:,j) = grids{j}(:);
        W = W .* wgts{j}(:);
    end
end

%% ========================================================================
function [x, w] = gh_1d_standard_normal(n)
% 1D Gauss-Hermite quadrature for standard normal expectation.

    i = (1:n-1)';
    a = sqrt(i/2);
    J = diag(a,1) + diag(a,-1);
    [V, D] = eig(J);
    [x_raw, idx] = sort(diag(D));
    V = V(:, idx);

    w_raw = sqrt(pi) * (V(1,:).^2)';

    x = sqrt(2) * x_raw;
    w = w_raw / sqrt(pi);
end

%% ========================================================================
function Iobs = observed_fisher_mra(theta, t, Xnodes, Wnodes)
% Compute observed Fisher information for cyclic MRA by quadrature.

    d = numel(theta);
    Iobs = zeros(d, d);

    for s = 0:(d-1)
        theta_s = circshift(theta, s);

        for i = 1:numel(Wnodes)
            x = Xnodes(i, :).';
            y = t * theta_s + x;
            sc = score_mra(y, theta, t);
            Iobs = Iobs + (Wnodes(i) / d) * (sc * sc.');
        end
    end

    Iobs = (Iobs + Iobs.') / 2;
end

%% ========================================================================
function s = score_mra(y, theta, t)
% Score for cyclic MRA with respect to theta.

    d = numel(theta);
    logphi = zeros(d, 1);
    shifted = zeros(d, d);

    for sidx = 0:(d-1)
        ths = circshift(theta, sidx);
        shifted(:, sidx+1) = ths;
        diff_s = y - t * ths;
        logphi(sidx+1) = -0.5 * (diff_s.' * diff_s);
    end

    a = softmax_stable(logphi);
    s = zeros(d, 1);

    for sIdx = 1:d
        ths = shifted(:, sIdx);
        diff_s = y - t * ths;
        backproj = circshift(diff_s, -(sIdx-1));
        s = s + t * a(sIdx) * backproj;
    end
end

%% ========================================================================
function a = softmax_stable(v)
    vmax = max(v);
    u = exp(v - vmax);
    a = u / sum(u);
end

%% ========================================================================
function Sigma = feature_covariance_mra(theta, t, L, Xnodes, Wnodes)
% Covariance of the stacked Hermite feature vector under cyclic MRA.

    muPsi = population_feature_mean_mra(theta, t, L);
    qdim = numel(muPsi);
    Sigma = zeros(qdim, qdim);

    d = numel(theta);

    for s = 0:(d-1)
        theta_s = circshift(theta, s);

        for i = 1:numel(Wnodes)
            x = Xnodes(i, :).';
            y = t * theta_s + x;
            psi = hermite_feature_stack(y, L);
            z = psi - muPsi;
            Sigma = Sigma + (Wnodes(i) / d) * (z * z.');
        end
    end

    Sigma = (Sigma + Sigma.') / 2;
end

%% ========================================================================
function muPsi = population_feature_mean_mra(theta, t, L)
% Mean of Hermite features under cyclic MRA:
% E[H_m(t u + X)] = t^m u^{\otimes m}, X ~ N(0,I).

    d = numel(theta);
    muPsi = [];

    for m = 1:L
        Tm = zeros(d^m, 1);
        for s = 0:(d-1)
            ths = circshift(theta, s);
            Tm = Tm + tensor_power_vec(ths, m);
        end
        Tm = Tm / d;
        muPsi = [muPsi; (t^m) * Tm];
    end
end

%% ========================================================================
function psi = hermite_feature_stack(y, L)
% Stacked full tensor-valued probabilists' Hermite features up to order L.

    d = numel(y);
    H = cell(L+1, 1);
    psi = [];

    H{1} = 1;

    if L >= 1
        H{2} = y(:);
        psi = [psi; H{2}(:)];
    end

    for m = 2:L
        H{m+1} = hermite_next_tensor(y, H{m}, H{m-1}, m, d);
        psi = [psi; H{m+1}(:)];
    end
end

%% ========================================================================
function Hnext = hermite_next_tensor(x, Hn, Hnm1, m, d)
% Construct H_m from H_{m-1} and H_{m-2}.
%
% Recurrence:
% H_m(i1,...,im) =
%   x(i1) H_{m-1}(i2,...,im)
%   - sum_{r=2}^m delta(i1,ir) H_{m-2}(i2,...,i_{r-1},i_{r+1},...,im)

    sizeHn = size(Hn);
    if isscalar(Hn)
        Hnext = reshape(x(:), [d, 1]);
    else
        Hnext = reshape(x(:), [d, ones(1, m-1)]) .* reshape(Hn, [1, sizeHn]);
    end

    for r = 2:m
        Hnext = Hnext - delta_insert_tensor(Hnm1, r, m, d);
    end
end

%% ========================================================================
function T = delta_insert_tensor(Hprev, r, m, d)
% Build tensor T of order m:
% T(i1,...,im) = delta(i1,ir) * Hprev(i2,...,i_{r-1},i_{r+1},...,im)

    outSize = d * ones(1, m);
    T = zeros(outSize);

    prevOrder = m - 2;

    if prevOrder == 0
        if m == 2
            T = reshape(eye(d) * Hprev, outSize);
            return;
        end
        error('Unexpected prevOrder == 0 with m > 2.');
    end

    prevSize = d * ones(1, prevOrder);
    subsPrev = cell(1, prevOrder);

    for lin = 1:numel(Hprev)
        [subsPrev{:}] = ind2sub(prevSize, lin);
        val = Hprev(lin);

        for a = 1:d
            idx = cell(1, m);
            idx{1} = a;
            idx{r} = a;

            for j = 2:(r-1)
                idx{j} = subsPrev{j-1};
            end

            for j = (r+1):m
                idx{j} = subsPrev{j-2};
            end

            T(idx{:}) = T(idx{:}) + val;
        end
    end
end

%% ========================================================================
function vpow = tensor_power_vec(v, m)
% Vectorized tensor power v^{\otimes m} in MATLAB column-major convention.

    if m == 0
        vpow = 1;
        return;
    end

    vpow = v(:);
    for j = 2:m
        vpow = kron(vpow, v(:));
    end
end

%% ========================================================================
function D = jacobian_population_moments_mra(theta, t, L)
% Jacobian of the population feature mean M(theta;t) for cyclic MRA.
% Uses centered finite differences.

    p = numel(theta);
    M0 = population_feature_mean_mra(theta, t, L);
    q = numel(M0);
    D = zeros(q, p);

    epsFD = 1e-7;

    for j = 1:p
        e = zeros(p,1);
        e(j) = 1;

        Mp = population_feature_mean_mra(theta + epsFD*e, t, L);
        Mm = population_feature_mean_mra(theta - epsFD*e, t, L);

        D(:,j) = (Mp - Mm) / (2*epsFD);
    end
end

%% ========================================================================
function nrm = opnorm_sym(A)
% Operator norm of a symmetric matrix.

    A = (A + A.') / 2;
    ev = eig(A);
    nrm = max(abs(ev));
end