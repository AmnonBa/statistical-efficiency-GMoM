function out = validate_fisher_gmom_identity_permutation_group(varargin)
%VALIDATE_FISHER_GMOM_IDENTITY_PERMUTATION_GROUP_FULLHERMITE
% Numerical validation of the finite-beta Fisher--GMM information identity
% for the permutation-group orbit model, using the FULL stacked Hermite
% tensor feature map.
%
% Model:
%   Y = t * P_pi * theta + X,
%   pi ~ Unif(S_d),   X ~ N(0, I_d),
%
% where P_pi is the permutation matrix associated with pi.
%
% The function compares:
%   I_obs  = observed Fisher information,
%   I_gmm  = D' * Sigma^{-1} * D,
%
% where the GMOM feature vector is the stacked full Hermite tensor map
%   psi(y) = [ H_1(y); H_2(y); ...; H_L(y) ],
% with H_j the full multivariate probabilists' Hermite tensor of order j,
% vectorized in the standard ordered tensor basis.
%
% -------------------------------------------------------------------------
% Usage
% -------------------------------------------------------------------------
%   out = validate_fisher_gmom_identity_permutation_group_fullHermite();
%
%   out = validate_fisher_gmom_identity_permutation_group_fullHermite('d', 4);
%
%   out = validate_fisher_gmom_identity_permutation_group_fullHermite( ...
%       'd', 4, ...
%       'L', 4, ...
%       'theta', [1.0; -0.6; 0.3; 0.9], ...
%       't_list', [0.35 0.30 0.25 0.20 0.15 0.12 0.10], ...
%       'nGH', 5, ...
%       'make_plots', true, ...
%       'verbose', true);
%
% -------------------------------------------------------------------------
% Inputs
% -------------------------------------------------------------------------
% Name-value parameters:
%
%   'd'          : Ambient dimension. Default: 3.
%
%   'theta'      : Signal vector in R^d. If omitted, a generic deterministic
%                  signal is generated automatically.
%
%   't_list'     : Vector of t = beta / sigma values. Default:
%                  [0.35 0.30 0.25 0.20 0.15 0.12 0.10]
%
%   'L'          : Maximal Hermite feature order. Default: d.
%                  This implementation supports arbitrary positive integer L,
%                  but the cost grows very quickly with d^L.
%
%   'nGH'        : 1D Gauss-Hermite order used in tensor-product quadrature.
%                  Default: 9 for d <= 3, otherwise 5.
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
%   out.d          : Dimension.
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
% 1. This implementation averages exactly over all permutations, so the cost
%    grows like d!.
%
% 2. The Gaussian expectation is evaluated with tensor-product Gauss-Hermite
%    quadrature, so the cost also grows exponentially with d.
%
% 3. The feature dimension is d + d^2 + ... + d^L, so large L can become
%    very expensive.
%
% 4. This is a full-tensor validation code, not a reduced invariant-feature
%    implementation.

    %% -------------------- Parse inputs --------------------
    p = inputParser;

    p.addParameter('d', 3, @(x) isnumeric(x) && isscalar(x) && x >= 2 && x == round(x));
    p.addParameter('theta', [], @(x) isnumeric(x) && isvector(x));
    p.addParameter('t_list', [0.50 0.45 0.40 0.35 0.30 0.25 0.20 0.15], ...
        @(x) isnumeric(x) && isvector(x) && all(x > 0));
    p.addParameter('L', 1, @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x >= 1 && x == round(x)));
    p.addParameter('nGH', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x >= 2 && x == round(x)));
    p.addParameter('make_plots', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('verbose', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('reg_factor', 1e-12, @(x) isnumeric(x) && isscalar(x) && x > 0);

    p.parse(varargin{:});

    d          = p.Results.d;
    t_list     = p.Results.t_list(:).';
    make_plots = logical(p.Results.make_plots);
    verbose    = logical(p.Results.verbose);
    reg_factor = p.Results.reg_factor;

    if isempty(p.Results.L)
        L = d;
    else
        L = p.Results.L;
    end

    if isempty(p.Results.nGH)
        if d <= 3
            nGH = 9;
        else
            nGH = 5;
        end
    else
        nGH = p.Results.nGH;
    end

    if isempty(p.Results.theta)
        theta = default_generic_theta(d);
    else
        theta = p.Results.theta(:);
        if numel(theta) ~= d
            error('The input theta must have length d.');
        end
    end

    perms_mat = perms(1:d);   % d! x d
    nPerm = size(perms_mat, 1);

    ref_power = 2*L + 2;

    %% -------------------- Header --------------------
    if verbose
        fprintf('============================================================\n');
        fprintf('Validation of Fisher--GMM identity for permutation-group model\n');
        fprintf('FULL stacked Hermite tensor feature map\n');
        fprintf('Model: Y = t * P_pi * theta + X, pi ~ Unif(S_d), X ~ N(0,I_d)\n');
        fprintf('============================================================\n\n');
    end

    %% -------------------- Quadrature --------------------
    [Xnodes, Wnodes] = gh_tensor_product_normal(d, nGH);
    nNodes = size(Xnodes, 1);

    if verbose
        fprintf('d = %d, parameter dimension = %d, L = %d\n', d, d, L);
        fprintf('#permutations = %d, GH order = %d, GH nodes = %d\n', nPerm, nGH, nNodes);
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

        if verbose
            fprintf('t = %.3f ...\n', t);
        end

        I_obs = observed_fisher_perm_gh(theta, t, perms_mat, Xnodes, Wnodes);
        Sigma = feature_covariance_perm_gh(theta, t, L, perms_mat, Xnodes, Wnodes);
        Dmat  = jacobian_population_moments_perm(theta, t, L, perms_mat);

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
            fprintf(['  SNR = %.4e | ||I_obs|| = %.4e, ||I_gmm|| = %.4e, ' ...
                     '||diff|| = %.4e, ||diff||/t^%d = %.4e\n'], ...
                     t^2, nIobs, nIgmm, nDiff, ref_power, results(it,6));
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
        figure('Name', sprintf('Permutation model d=%d L=%d Fisher-GMM scaling', d, L));
        loglog(results(:,1), results(:,5), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
        refC = results(end,5) / (results(end,1)^ref_power);
        loglog(results(:,1), refC * results(:,1).^ref_power, '--', 'LineWidth', 1.5);
        grid on;
        xlabel('t = \beta / \sigma');
        ylabel('||I_{obs} - I_{GMM}||_{op}');
        title(sprintf('Permutation model, d=%d, L=%d, slope = %.3f', d, L, slope));
        legend('Numerical difference', sprintf('Reference t^{%d}', ref_power), ...
            'Location', 'best');

        figure('Name', sprintf('Permutation model d=%d L=%d normalized diff', d, L));
        plot(results(:,1), results(:,6), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8);
        grid on;
        xlabel('t = \beta / \sigma');
        ylabel(sprintf('||I_{obs} - I_{GMM}||_{op} / t^{%d}', ref_power));
        title(sprintf('Permutation model, d=%d, L=%d', d, L));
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
% Returns nodes X (N x d) and weights W (N x 1) such that
%   E[f(Z)] approx sum_i W_i f(X_i),  Z ~ N(0, I_d).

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
function Iobs = observed_fisher_perm_gh(theta, t, perms_mat, Xnodes, Wnodes)
% Observed Fisher information by exact permutation averaging +
% Gauss-Hermite quadrature over Gaussian noise.

    d = numel(theta);
    nPerm = size(perms_mat, 1);
    Iobs = zeros(d, d);

    MU = zeros(d, nPerm);
    for j = 1:nPerm
        MU(:,j) = theta(perms_mat(j,:));
    end

    for j = 1:nPerm
        mu_j = MU(:,j);

        for i = 1:numel(Wnodes)
            x = Xnodes(i, :).';
            y = t * mu_j + x;

            s = score_perm_model(y, t, perms_mat, MU);
            Iobs = Iobs + (Wnodes(i) / nPerm) * (s * s.');
        end
    end

    Iobs = (Iobs + Iobs.') / 2;
end

%% ========================================================================
function s = score_perm_model(y, t, perms_mat, MU)
% Score for the permutation model:
%   p_theta(y) = (1/d!) sum_pi phi(y - t P_pi theta)
%
% Gradient wrt theta:
%   s(y) = sum_pi w_pi * t * P_pi' (y - t P_pi theta)

    d = size(MU, 1);
    nPerm = size(MU, 2);

    logphi = zeros(nPerm, 1);
    for j = 1:nPerm
        diffj = y - t * MU(:,j);
        logphi(j) = -0.5 * (diffj.' * diffj);
    end

    w = softmax_stable(logphi);

    s = zeros(d,1);
    for j = 1:nPerm
        pj = perms_mat(j,:);
        diffj = y - t * MU(:,j);

        contrib = zeros(d,1);
        contrib(pj) = diffj;

        s = s + t * w(j) * contrib;
    end
end

%% ========================================================================
function Sigma = feature_covariance_perm_gh(theta, t, L, perms_mat, Xnodes, Wnodes)
% Covariance of the FULL stacked Hermite tensor feature map.

    muPsi = population_feature_mean_perm_full(theta, t, L, perms_mat);
    qdim = numel(muPsi);
    Sigma = zeros(qdim, qdim);

    nPerm = size(perms_mat, 1);
    d = numel(theta);

    MU = zeros(d, nPerm);
    for j = 1:nPerm
        MU(:,j) = theta(perms_mat(j,:));
    end

    for j = 1:nPerm
        mu_j = MU(:,j);

        for i = 1:numel(Wnodes)
            x = Xnodes(i, :).';
            y = t * mu_j + x;

            psi = hermite_feature_stack_full(y, L);
            z = psi - muPsi;
            Sigma = Sigma + (Wnodes(i) / nPerm) * (z * z.');
        end
    end

    Sigma = (Sigma + Sigma.') / 2;
end

%% ========================================================================
function muPsi = population_feature_mean_perm_full(theta, t, L, perms_mat)
% Population mean of the FULL Hermite feature stack:
%   E[H_m(t mu + X)] = t^m * mu^{\otimes m}
% and then average over permutations.

    nPerm = size(perms_mat, 1);
    d = numel(theta);

    muPsi = zeros(feature_dimension(d, L), 1);

    for pidx = 1:nPerm
        mu = theta(perms_mat(pidx,:)).';

        block = [];
        for m = 1:L
            block = [block; (t^m) * tensor_power_vec(mu(:), m)];
        end

        muPsi = muPsi + block;
    end

    muPsi = muPsi / nPerm;
end

%% ========================================================================
function D = jacobian_population_moments_perm(theta, t, L, perms_mat)
% Jacobian of the full population moment map, computed by central finite differences.

    p = numel(theta);
    M0 = population_feature_mean_perm_full(theta, t, L, perms_mat);
    q = numel(M0);
    D = zeros(q, p);

    epsFD = 1e-7;

    for j = 1:p
        e = zeros(p,1);
        e(j) = 1;

        Mp = population_feature_mean_perm_full(theta + epsFD*e, t, L, perms_mat);
        Mm = population_feature_mean_perm_full(theta - epsFD*e, t, L, perms_mat);

        D(:,j) = (Mp - Mm) / (2*epsFD);
    end
end

%% ========================================================================
function v = hermite_feature_stack_full(y, L)
% FULL stacked Hermite tensor features:
%   [ H_1(y); H_2(y); ...; H_L(y) ]
% each vectorized in the ordered tensor basis.

    d = numel(y);
    H = cell(L+1, 1);
    v = [];

    H{1} = 1;

    if L >= 1
        H{2} = y(:);
        v = [v; H{2}(:)];
    end

    for m = 2:L
        H{m+1} = hermite_next_tensor(y, H{m}, H{m-1}, m, d);
        v = [v; H{m+1}(:)];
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
function a = softmax_stable(v)
    vmax = max(v);
    u = exp(v - vmax);
    a = u / sum(u);
end

%% ========================================================================
function nrm = opnorm_sym(A)
% Operator norm for a symmetric matrix.
    A = (A + A.') / 2;
    ev = eig(A);
    nrm = max(abs(ev));
end