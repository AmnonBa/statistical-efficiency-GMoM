function out = validate_fisher_gmom_identity_gmm(varargin)
%VALIDATE_FISHER_GMOM_IDENTITY_GMM
% Numerical validation of the finite-beta Fisher--moment information identity
% for an equal-weight spherical Gaussian mixture model.
%
% Model:
%   Y = t * mu_Z + X,
%   Z ~ Unif{1,...,K},   X ~ N(0, I_d),
%
% where the unknown parameter is the stacked vector of component means
% theta = vec([mu_1; ...; mu_K]) in R^{K d}.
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
%   out = validate_fisher_gmom_identity_gmm();
%
%   out = validate_fisher_gmom_identity_gmm('K', 2, 'd', 4);
%
%   out = validate_fisher_gmom_identity_gmm( ...
%       'K', 3, ...
%       'd', 3, ...
%       'L', 5, ...
%       't_list', [0.35 0.30 0.25 0.20 0.15 0.12 0.10 0.08], ...
%       'nGH', 11, ...
%       'make_plots', true, ...
%       'verbose', true);
%
%   MU = [ 1.0  0.0  0.0;
%         -0.6  0.9  0.2;
%         -0.3 -0.4  1.1 ];
%   out = validate_fisher_gmom_identity_gmm('MU', MU, 'L', 4);
%
% -------------------------------------------------------------------------
% Inputs
% -------------------------------------------------------------------------
% Name-value parameters:
%
%   'K'          : Number of mixture components. Default: 3.
%
%   'd'          : Ambient dimension. Default: 3.
%
%   'MU'         : K-by-d matrix of component means. If omitted, a generic
%                  deterministic set of means is generated automatically.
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
%   out.K          : Number of components.
%   out.d          : Dimension.
%   out.L          : Hermite cutoff.
%   out.MU         : K-by-d matrix of means used in the experiment.
%   out.theta      : Stacked parameter vector.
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
% 2. The quantity I_gmm = D' * Sigma^{-1} * D depends on the selected
%    feature cutoff L. For meaningful comparison, L should be large enough
%    to capture the relevant informative orders.
%
% 3. If the component means are not generic, the information structure may
%    be degenerate or numerically unstable.

    %% -------------------- Parse inputs --------------------
    p = inputParser;

    p.addParameter('K', 3, @(x) isnumeric(x) && isscalar(x) && x >= 2 && x == round(x));
    p.addParameter('d', 3, @(x) isnumeric(x) && isscalar(x) && x >= 1 && x == round(x));
    p.addParameter('MU', [], @(x) isnumeric(x) && ismatrix(x));
    p.addParameter('t_list', [0.50 0.45 0.40 0.35 0.30 0.25 0.20 0.15], ...
        @(x) isnumeric(x) && isvector(x) && all(x > 0));
    p.addParameter('L', 4, @(x) isnumeric(x) && isscalar(x) && x >= 1 && x == round(x));
    p.addParameter('nGH', 11, @(x) isnumeric(x) && isscalar(x) && x >= 2 && x == round(x));
    p.addParameter('make_plots', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('verbose', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('reg_factor', 1e-12, @(x) isnumeric(x) && isscalar(x) && x > 0);

    p.parse(varargin{:});

    K          = p.Results.K;
    d          = p.Results.d;
    t_list     = p.Results.t_list(:).';
    L          = p.Results.L;
    nGH        = p.Results.nGH;
    make_plots = logical(p.Results.make_plots);
    verbose    = logical(p.Results.verbose);
    reg_factor = p.Results.reg_factor;

    if isempty(p.Results.MU)
        MU = default_generic_means(K, d);
    else
        MU = p.Results.MU;
        if ~isequal(size(MU), [K, d])
            error('MU must be a K-by-d matrix.');
        end
    end

    theta = reshape(MU.', [], 1);
    pdim  = numel(theta);

    ref_power = 2*L + 2;

    %% -------------------- Header --------------------
    if verbose
        fprintf('============================================================\n');
        fprintf('Validation of Fisher--GMM information identity for equal-weight GMM\n');
        fprintf('K = %d, d = %d, L = %d\n', K, d, L);
        fprintf('============================================================\n\n');
    end

    %% -------------------- Quadrature --------------------
    [Xnodes, Wnodes] = gh_tensor_product_normal(d, nGH);
    nNodes = size(Xnodes, 1);

    if verbose
        fprintf('Parameter dimension = %d, GH nodes = %d\n', pdim, nNodes);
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

        I_obs = observed_fisher_gmm_equalweights(theta, K, d, t, Xnodes, Wnodes);

        Sigma = feature_covariance_gmm_equalweights(theta, K, d, t, L, Xnodes, Wnodes);
        Dmat  = jacobian_population_moments(theta, K, d, t, L);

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
        figure('Name', sprintf('GMM K=%d d=%d L=%d Fisher-GMM scaling', K, d, L));
        loglog(results(:,1), results(:,5), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
        refC = results(end,5) / (results(end,1)^ref_power);
        loglog(results(:,1), refC * results(:,1).^ref_power, '--', 'LineWidth', 1.5);
        grid on;
        xlabel('t = \beta / \sigma');
        ylabel('||I_{obs} - I_{GMM}||_{op}');
        title(sprintf('Equal-weight GMM, K=%d, d=%d, L=%d, slope = %.3f', K, d, L, slope));
        legend('Numerical difference', sprintf('Reference t^{%d}', ref_power), 'Location', 'best');

        figure('Name', sprintf('GMM K=%d d=%d L=%d normalized diff', K, d, L));
        plot(results(:,1), results(:,6), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8);
        grid on;
        xlabel('t = \beta / \sigma');
        ylabel(sprintf('||I_{obs} - I_{GMM}||_{op} / t^{%d}', ref_power));
        title(sprintf('Equal-weight GMM, K=%d, d=%d, L=%d', K, d, L));
    end

    %% -------------------- Output --------------------
    out = struct();
    out.K = K;
    out.d = d;
    out.L = L;
    out.MU = MU;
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
        'K', K, ...
        'd', d, ...
        'L', L, ...
        'nGH', nGH, ...
        'make_plots', make_plots, ...
        'verbose', verbose, ...
        'reg_factor', reg_factor);
end

%% ========================================================================
function MU = default_generic_means(K, d)
% Construct a generic deterministic K-by-d matrix of means.

    MU = zeros(K, d);

    for k = 1:K
        for j = 1:d
            MU(k,j) = ...
                0.85*cos(0.61*k + 0.47*j) + ...
                0.55*sin(0.83*k - 0.29*j) + ...
                0.18*k - 0.11*j + ...
                0.07*k*j;
        end
    end

    MU = MU - mean(MU, 1);

    for k = 1:K
        MU(k,:) = MU(k,:) + 0.03*k*(1:d);
    end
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
function Iobs = observed_fisher_gmm_equalweights(theta, K, d, t, Xnodes, Wnodes)
% Compute observed Fisher information by quadrature.

    MU = reshape(theta, d, K).';
    p = numel(theta);
    Iobs = zeros(p, p);

    for k = 1:K
        mu_k = MU(k, :).';
        for i = 1:numel(Wnodes)
            x = Xnodes(i, :).';
            y = t * mu_k + x;
            s = score_gmm_equalweights(y, MU, t);
            Iobs = Iobs + (Wnodes(i) / K) * (s * s.');
        end
    end

    Iobs = (Iobs + Iobs.') / 2;
end

%% ========================================================================
function s = score_gmm_equalweights(y, MU, t)
% Score with respect to stacked means theta = (mu_1,...,mu_K).

    [K, d] = size(MU);
    logphi = zeros(K, 1);

    for k = 1:K
        diffk = y - t * MU(k,:).';
        logphi(k) = -0.5 * (diffk.' * diffk);
    end

    a = softmax_stable(logphi);
    s = zeros(K*d, 1);

    for k = 1:K
        diffk = y - t * MU(k,:).';
        gradk = t * a(k) * diffk;
        idx = (k-1)*d + (1:d);
        s(idx) = gradk;
    end
end

%% ========================================================================
function a = softmax_stable(v)
    vmax = max(v);
    u = exp(v - vmax);
    a = u / sum(u);
end

%% ========================================================================
function Sigma = feature_covariance_gmm_equalweights(theta, K, d, t, L, Xnodes, Wnodes)
% Covariance of stacked Hermite features psi(Y) under the mixture.

    muPsi = population_feature_mean(theta, K, d, t, L);
    qdim = numel(muPsi);
    Sigma = zeros(qdim, qdim);

    MU = reshape(theta, d, K).';

    for k = 1:K
        mu_k = MU(k, :).';
        for i = 1:numel(Wnodes)
            x = Xnodes(i, :).';
            y = t * mu_k + x;
            psi = hermite_feature_stack(y, L);
            z = psi - muPsi;
            Sigma = Sigma + (Wnodes(i) / K) * (z * z.');
        end
    end

    Sigma = (Sigma + Sigma.') / 2;
end

%% ========================================================================
function muPsi = population_feature_mean(theta, K, d, t, L)
% Mean of Hermite features under the mixture:
% E[H_m(t mu + X)] = t^m mu^{\otimes m}, X ~ N(0,I).

    MU = reshape(theta, d, K).';
    muPsi = [];

    for m = 1:L
        Tm = zeros(d^m, 1);
        for k = 1:K
            mu = MU(k,:).';
            Tm = Tm + tensor_power_vec(mu, m);
        end
        Tm = Tm / K;
        muPsi = [muPsi; (t^m) * Tm];
    end
end

%% ========================================================================
function psi = hermite_feature_stack(y, L)
% Stacked full tensor-valued probabilists' Hermite features up to order L.

    d = numel(y);
    H = cell(L+1, 1);
    psi = [];

    % H_0(y) = 1
    H{1} = 1;

    if L >= 1
        % H_1(y) = y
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

    % First term: x \otimes H_{m-1}
    sizeHn = size(Hn);
    if isscalar(Hn)
        Hnext = reshape(x(:), [d, 1]);
    else
        Hnext = reshape(x(:), [d, ones(1, m-1)]) .* reshape(Hn, [1, sizeHn]);
    end

    % Subtract contraction terms
    for r = 2:m
        Hnext = Hnext - delta_insert_tensor(Hnm1, r, m, d);
    end
end

%% ========================================================================
function T = delta_insert_tensor(Hprev, r, m, d)
% Build tensor T of order m:
% T(i1,...,im) = delta(i1,ir) * Hprev(i2,...,i_{r-1},i_{r+1},...,im)
%
% Here Hprev has order m-2.

    outSize = d * ones(1, m);
    T = zeros(outSize);

    prevOrder = m - 2;

    if prevOrder == 0
        % Hprev is scalar, output is identity inserted in positions 1 and r
        val = Hprev;
        for a = 1:d
            idx = cell(1, m);
            idx(:) = {1};
            idx{1} = a;
            idx{r} = a;
            for j = 2:m
                if j ~= r
                    idx{j} = ':';
                end
            end
            % Need explicit fill over free indices
        end

        % Easier special-case for m = 2
        if m == 2
            T = reshape(eye(d) * val, outSize);
            return;
        end

        % General prevOrder = 0 does not occur except m = 2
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

            % Fill positions 2,...,r-1 using subsPrev{1},...,subsPrev{r-2}
            for j = 2:(r-1)
                idx{j} = subsPrev{j-1};
            end

            % Fill positions r+1,...,m using remaining subsPrev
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
function D = jacobian_population_moments(theta, K, d, t, L)
% Jacobian of the population feature mean M(theta; t).
% Uses centered finite differences.

    p = numel(theta);
    M0 = population_feature_mean(theta, K, d, t, L);
    q = numel(M0);
    D = zeros(q, p);

    epsFD = 1e-7;

    for j = 1:p
        e = zeros(p,1);
        e(j) = 1;
        Mp = population_feature_mean(theta + epsFD*e, K, d, t, L);
        Mm = population_feature_mean(theta - epsFD*e, K, d, t, L);
        D(:,j) = (Mp - Mm) / (2*epsFD);
    end
end

%% ========================================================================
function nrm = opnorm_sym(A)
% Operator norm for a symmetric matrix.

    A = (A + A.') / 2;
    ev = eig(A);
    nrm = max(abs(ev));
end