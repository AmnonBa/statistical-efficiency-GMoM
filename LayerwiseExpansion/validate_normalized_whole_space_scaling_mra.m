function out = validate_normalized_whole_space_scaling_mra(varargin)
% VALIDATE_NORMALIZED_WHOLE_SPACE_SCALING_MRA
%
% Validate the normalized whole-space statement
%
%   Lambda(t)^(-1) * U' * I_obs * U * Lambda(t)^(-1) = Gamma + O(t^2),
%   Lambda(t)^(-1) * U' * I_gmm * U * Lambda(t)^(-1) = Gamma + O(t^2),
%
% for cyclic multi-reference alignment (MRA), using Hermite features
% up to order L = 3.
%
% Model:
%   Y = t * T_S(theta) + X,
%   S ~ Unif{0,1,...,d-1},   X ~ N(0, I_d).
%
% This function:
%   1) extracts the informative layers U_k from J_1, J_2, J_3,
%   2) builds the whole-space basis U = [U_1 ... U_rmax],
%   3) builds Gamma = blkdiag(Gamma_1,...,Gamma_rmax),
%   4) checks the normalized operator differences.
%
% Usage examples:
%
%   out = validate_normalized_whole_space_scaling_mra();
%
%   out = validate_normalized_whole_space_scaling_mra( ...
%       'dims_to_run', [4 5 6], ...
%       't_list', [0.30 0.25 0.20 0.15 0.10], ...
%       'make_plots', true, ...
%       'verbose', true);
%
%   theta_map = containers.Map('KeyType','double','ValueType','any');
%   theta_map(4) = [1; -0.4; 0.7; 0.2];
%   out = validate_normalized_whole_space_scaling_mra('theta_map', theta_map);
%
% Outputs:
%   out is a struct with one entry per dimension. Each entry contains:
%     - d
%     - L
%     - theta
%     - U_cells
%     - dimsU
%     - Uall
%     - Gamma
%     - results
%     - table
%     - slopes
%
% Notes:
%   - This code is for cyclic MRA with uniform shifts.
%   - For generic MRA signals, one often expects the first informative
%     order to be 3, but the extracted r_max may depend on d and theta.
%   - The implementation supports arbitrary d, but the Gauss-Hermite
%     quadrature becomes expensive as d grows.

    %% -------------------- Parse inputs --------------------
    p = inputParser;

    default_theta_map = containers.Map('KeyType','double','ValueType','any');
    default_theta_map(4) = [1.0; -0.4; 0.7; 0.2];
    default_theta_map(5) = [1.0; -0.4; 0.7; 0.2; -0.1];
    default_theta_map(6) = [1.0; -0.4; 0.7; 0.2; -0.1; 0.9];

    default_nGH_map = containers.Map('KeyType','double','ValueType','double');
    default_nGH_map(4) = 7;
    default_nGH_map(5) = 5;
    default_nGH_map(6) = 5;

    p.addParameter('dims_to_run', [4 5], @(x) isnumeric(x) && isvector(x) && all(x >= 2));
    p.addParameter('t_list', [0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.10 0.07 0.05 0.04 0.03 0.02 0.01], ...
        @(x) isnumeric(x) && isvector(x) && all(x > 0));
    p.addParameter('L', 3, @(x) isnumeric(x) && isscalar(x) && x >= 1 && x == round(x));
    p.addParameter('theta_map', default_theta_map, @(x) isa(x, 'containers.Map'));
    p.addParameter('nGH_map', default_nGH_map, @(x) isa(x, 'containers.Map'));
    p.addParameter('tol_rank', 1e-8, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('tol_null', 1e-8, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('reg_factor', 1e-12, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('make_plots', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('verbose', true, @(x) islogical(x) || isnumeric(x));

    p.parse(varargin{:});

    dims_to_run = p.Results.dims_to_run(:).';
    t_list      = p.Results.t_list(:).';
    L           = p.Results.L;
    theta_map   = p.Results.theta_map;
    nGH_map     = p.Results.nGH_map;
    tol_rank    = p.Results.tol_rank;
    tol_null    = p.Results.tol_null;
    reg_factor  = p.Results.reg_factor;
    make_plots  = logical(p.Results.make_plots);
    verbose     = logical(p.Results.verbose);

    if verbose
        fprintf('============================================================\n');
        fprintf('Whole-space normalized Fisher/GMM scaling validation for MRA\n');
        fprintf('Cyclic MRA, Hermite features up to L = %d\n', L);
        fprintf('Target statement: Lambda^{-1} U'' I U Lambda^{-1} = Gamma + O(t^2)\n');
        fprintf('============================================================\n\n');
    end

    out = struct();
    out.params = struct( ...
        'dims_to_run', dims_to_run, ...
        't_list', t_list, ...
        'L', L, ...
        'tol_rank', tol_rank, ...
        'tol_null', tol_null, ...
        'reg_factor', reg_factor, ...
        'make_plots', make_plots, ...
        'verbose', verbose);

    out.by_dimension = cell(numel(dims_to_run), 1);

    %% -------------------- Main loop over dimensions --------------------
    for id = 1:numel(dims_to_run)
        d = dims_to_run(id);

        if verbose
            fprintf('------------------------------------------------------------\n');
            fprintf('Running normalized whole-space MRA experiment for d = %d\n', d);
            fprintf('------------------------------------------------------------\n');
        end

        if ~isKey(theta_map, d)
            error('theta_map does not contain an entry for d = %d.', d);
        end
        if ~isKey(nGH_map, d)
            error('nGH_map does not contain an entry for d = %d.', d);
        end

        theta = theta_map(d);
        theta = theta(:);
        if numel(theta) ~= d
            error('theta_map(%d) must be a vector of length %d.', d, d);
        end

        nGH = nGH_map(d);
        [Xnodes, Wnodes] = gh_tensor_product_normal(d, nGH);

        if verbose
            fprintf('d = %d, parameter dimension = %d, GH nodes = %d\n', ...
                d, d, size(Xnodes,1));
        end

        %% Build layer decomposition from J1,J2,J3
        J1 = jacobian_Tk_mra(theta, d, 1);
        J2 = jacobian_Tk_mra(theta, d, 2);
        J3 = jacobian_Tk_mra(theta, d, 3);

        [U_cells, V_cells] = build_layers_from_J({J1, J2, J3}, d, tol_rank, tol_null);

        rmax = numel(U_cells);

        if verbose
            fprintf('Extracted r_max = %d\n', rmax);
        end

        dimsU = zeros(rmax,1);
        for k = 1:rmax
            dimsU(k) = size(U_cells{k}, 2);
            if verbose
                fprintf('dim(U_%d) = %d\n', k, dimsU(k));
            end
        end
        if verbose
            fprintf('\n');
        end

        %% Build Gamma blocks and whole-space basis U
        Jk_all = {J1, J2, J3};
        Gamma_cells = cell(rmax,1);

        Uall = [];
        for k = 1:rmax
            Uk = U_cells{k};
            Uall = [Uall, Uk]; %#ok<AGROW>
            Gk = (1/factorial(k)) * (Uk' * (Jk_all{k}' * Jk_all{k}) * Uk);
            Gk = (Gk + Gk') / 2;
            Gamma_cells{k} = Gk;
        end

        Gamma = blkdiag(Gamma_cells{:});
        qW = size(Uall,2);

        if verbose
            fprintf('Total dimension of W from extracted layers = %d\n\n', qW);
        end

        %% Results storage
        results = zeros(numel(t_list), 8);
        % cols:
        % 1 t
        % 2 SNR = t^2
        % 3 ||Lambda^{-1} U'I_obs U Lambda^{-1} - Gamma||
        % 4 same / t^2
        % 5 ||Lambda^{-1} U'I_gmm U Lambda^{-1} - Gamma||
        % 6 same / t^2
        % 7 ||Lambda^{-1} U'(I_obs - I_gmm)U Lambda^{-1}||
        % 8 same / t^2

        I_obs_cell = cell(numel(t_list),1);
        I_gmm_cell = cell(numel(t_list),1);
        Nobs_cell  = cell(numel(t_list),1);
        Ngmm_cell  = cell(numel(t_list),1);
        Ndiff_cell = cell(numel(t_list),1);

        for it = 1:numel(t_list)
            t = t_list(it);
            snr = t^2;

            %% Fisher and GMM information
            I_obs = observed_fisher_mra(theta, t, Xnodes, Wnodes);
            Sigma = feature_covariance_mra(theta, t, L, Xnodes, Wnodes);
            Dmat  = jacobian_population_moments_mra(theta, t, L);

            Sigma = (Sigma + Sigma') / 2;
            reg = reg_factor * max(1, norm(Sigma, 'fro'));
            Sigma_reg = Sigma + reg * eye(size(Sigma));

            I_gmm = Dmat' * (Sigma_reg \ Dmat);

            I_obs = (I_obs + I_obs') / 2;
            I_gmm = (I_gmm + I_gmm') / 2;

            %% Restrict to W in basis Uall
            Iobs_W = Uall' * I_obs * Uall;
            Igmm_W = Uall' * I_gmm * Uall;

            Iobs_W = (Iobs_W + Iobs_W') / 2;
            Igmm_W = (Igmm_W + Igmm_W') / 2;

            %% Build anisotropic scaling Lambda(t)
            Lambda = build_lambda_from_dims(dimsU, t);

            %% Normalized operators
            Nobs = Lambda \ Iobs_W / Lambda;
            Ngmm = Lambda \ Igmm_W / Lambda;
            Ndiff = Lambda \ (Iobs_W - Igmm_W) / Lambda;

            Nobs = (Nobs + Nobs') / 2;
            Ngmm = (Ngmm + Ngmm') / 2;
            Ndiff = (Ndiff + Ndiff') / 2;

            errObs = opnorm_sym(Nobs - Gamma);
            errGmm = opnorm_sym(Ngmm - Gamma);
            errDiff = opnorm_sym(Ndiff);

            results(it,1) = t;
            results(it,2) = snr;
            results(it,3) = errObs;
            results(it,4) = errObs / t^2;
            results(it,5) = errGmm;
            results(it,6) = errGmm / t^2;
            results(it,7) = errDiff;
            results(it,8) = errDiff / t^2;

            I_obs_cell{it} = I_obs;
            I_gmm_cell{it} = I_gmm;
            Nobs_cell{it} = Nobs;
            Ngmm_cell{it} = Ngmm;
            Ndiff_cell{it} = Ndiff;

            if verbose
                fprintf(['t = %.3f, SNR = %.4e | ' ...
                         'obs err = %.4e, obs/t^2 = %.4e | ' ...
                         'gmm err = %.4e, gmm/t^2 = %.4e | ' ...
                         'diff err = %.4e, diff/t^2 = %.4e\n'], ...
                         t, snr, errObs, results(it,4), errGmm, results(it,6), ...
                         errDiff, results(it,8));
            end
        end

        %% Slopes
        slopeObs  = polyfit(log(results(:,1)), log(results(:,3)), 1);
        slopeGmm  = polyfit(log(results(:,1)), log(results(:,5)), 1);
        slopeDiff = polyfit(log(results(:,1)), log(results(:,7)), 1);

        if verbose
            fprintf('\nEstimated log-log slopes vs t:\n');
            fprintf('  obs normalized error slope  = %.4f\n', slopeObs(1));
            fprintf('  gmm normalized error slope  = %.4f\n', slopeGmm(1));
            fprintf('  obs-gmm normalized slope    = %.4f\n', slopeDiff(1));
            fprintf('Predicted slope for normalized convergence to Gamma: 2\n\n');
        end

        T = array2table(results, 'VariableNames', ...
            {'t','SNR','obs_err','obs_err_over_t2', ...
             'gmm_err','gmm_err_over_t2', ...
             'diff_err','diff_err_over_t2'});

        if verbose
            disp(T);
        end

        %% Plots
        if make_plots
            figure('Name', sprintf('MRA d=%d normalized whole-space errors', d));
            loglog(results(:,1), results(:,3), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
            loglog(results(:,1), results(:,5), 's-', 'LineWidth', 1.5, 'MarkerSize', 8);
            loglog(results(:,1), results(:,7), 'd-', 'LineWidth', 1.5, 'MarkerSize', 8);
            refC = results(end,3) / (results(end,1)^2);
            loglog(results(:,1), refC * results(:,1).^2, '--', 'LineWidth', 1.5);
            grid on;
            xlabel('t = \beta/\sigma');
            ylabel('operator norm');
            title(sprintf('MRA normalized whole-space errors, d=%d', d));
            legend('||N_{obs}-\Gamma||', '||N_{gmm}-\Gamma||', ...
                   '||N_{obs}-N_{gmm}||', 'reference t^2', 'Location', 'best');

            figure('Name', sprintf('MRA d=%d normalized ratios over t^2', d));
            plot(results(:,1), results(:,4), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
            plot(results(:,1), results(:,6), 's-', 'LineWidth', 1.5, 'MarkerSize', 8);
            plot(results(:,1), results(:,8), 'd-', 'LineWidth', 1.5, 'MarkerSize', 8);
            grid on;
            xlabel('t = \beta/\sigma');
            ylabel('error / t^2');
            title(sprintf('MRA normalized whole-space ratios, d=%d', d));
            legend('obs/t^2', 'gmm/t^2', 'diff/t^2', 'Location', 'best');
        end

        %% Save output for this dimension
        out.by_dimension{id} = struct( ...
            'd', d, ...
            'L', L, ...
            'theta', theta, ...
            'nGH', nGH, ...
            'U_cells', {U_cells}, ...
            'V_cells', {V_cells}, ...
            'dimsU', dimsU, ...
            'Uall', Uall, ...
            'Gamma_cells', {Gamma_cells}, ...
            'Gamma', Gamma, ...
            'results', results, ...
            'table', T, ...
            'slopes', struct('obs', slopeObs(1), 'gmm', slopeGmm(1), 'diff', slopeDiff(1)), ...
            'I_obs_cell', {I_obs_cell}, ...
            'I_gmm_cell', {I_gmm_cell}, ...
            'Nobs_cell', {Nobs_cell}, ...
            'Ngmm_cell', {Ngmm_cell}, ...
            'Ndiff_cell', {Ndiff_cell});

        if verbose
            fprintf('\n');
        end
    end
end

%% ========================= Local functions =========================

function Lambda = build_lambda_from_dims(dimsU, t)
% Build Lambda(t) = blkdiag(t I_{U1}, t^2 I_{U2}, ..., t^r I_{Ur})
    rmax = numel(dimsU);
    blocks = cell(rmax,1);
    for k = 1:rmax
        blocks{k} = (t^k) * eye(dimsU(k));
    end
    Lambda = blkdiag(blocks{:});
end

function [U_cells, V_cells] = build_layers_from_J(Jcells, p, tol_rank, tol_null)
    rmax = numel(Jcells);
    V_cells = cell(rmax+1,1);

    V_cells{1} = eye(p);

    for k = 2:(rmax+1)
        A = [];
        for j = 1:(k-1)
            A = [A; Jcells{j}]; %#ok<AGROW>
        end
        V_cells{k} = null_space_basis(A, tol_null);
    end

    U_cells = cell(rmax,1);
    for k = 1:rmax
        Vk = V_cells{k};
        Vk1 = V_cells{k+1};
        U_cells{k} = orth_complement_subspace(Vk, Vk1, tol_rank);
    end
end

function U = orth_complement_subspace(Vbig, Vsmall, tol_rank)
% U spans the orthogonal complement of span(Vsmall) inside span(Vbig).
    if isempty(Vbig)
        U = zeros(size(Vbig,1),0);
        return;
    end

    [Qbig, ~] = qr(Vbig, 0);
    b = size(Qbig, 2);

    if isempty(Vsmall)
        U = Qbig;
        return;
    end

    C = Qbig' * Vsmall;
    [Qc, Rc] = qr(C, 0);
    if isempty(Rc)
        U = Qbig;
        return;
    end

    diagR = abs(diag(Rc));
    keep = diagR > tol_rank * max(1, max(diagR));
    Qc = Qc(:, keep);

    if isempty(Qc)
        Qperp = eye(b);
    else
        Qperp = null(Qc');
    end

    U = Qbig * Qperp;

    if isempty(U)
        U = zeros(size(Vbig,1),0);
    else
        [U, Ru] = qr(U, 0);
        du = abs(diag(Ru));
        keepu = du > tol_rank * max(1, max(du));
        U = U(:, keepu);
    end
end

function N = null_space_basis(A, tol_null)
    if isempty(A)
        N = [];
        return;
    end

    [~,S,V] = svd(A);
    s = diag(S);

    if isempty(s)
        N = V;
        return;
    end

    r = sum(s > tol_null * max(s));
    N = V(:, r+1:end);
end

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

function [x, w] = gh_1d_standard_normal(n)
% 1D Gauss-Hermite quadrature for standard normal expectation.
    i = (1:n-1)';
    a = sqrt(i/2);
    J = diag(a,1) + diag(a,-1);
    [V,D] = eig(J);
    [x_raw, idx] = sort(diag(D));
    V = V(:, idx);
    w_raw = sqrt(pi) * (V(1,:).^2)';
    x = sqrt(2) * x_raw;
    w = w_raw / sqrt(pi);
end

function Iobs = observed_fisher_mra(theta, t, Xnodes, Wnodes)
% Observed Fisher information for cyclic MRA by exact shift averaging +
% Gauss-Hermite quadrature over Gaussian noise.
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

function a = softmax_stable(v)
    vmax = max(v);
    u = exp(v - vmax);
    a = u / sum(u);
end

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

function muPsi = population_feature_mean_mra(theta, t, L)
% Mean of Hermite features under cyclic MRA:
% E[H_m(t u + X)] = t^m u^{\otimes m}, then average over cyclic shifts.
    d = numel(theta);
    muPsi = [];

    if L >= 1
        T1 = zeros(d, 1);
        for s = 0:(d-1)
            T1 = T1 + circshift(theta, s);
        end
        T1 = T1 / d;
        muPsi = [muPsi; t * T1];
    end

    if L >= 2
        T2 = zeros(d*d, 1);
        for s = 0:(d-1)
            ths = circshift(theta, s);
            T2 = T2 + kron(ths, ths);
        end
        T2 = T2 / d;
        muPsi = [muPsi; t^2 * T2];
    end

    if L >= 3
        T3 = zeros(d*d*d, 1);
        for s = 0:(d-1)
            ths = circshift(theta, s);
            T3 = T3 + kron(kron(ths, ths), ths);
        end
        T3 = T3 / d;
        muPsi = [muPsi; t^3 * T3];
    end
end

function psi = hermite_feature_stack(y, L)
    psi = [];

    if L >= 1
        psi = [psi; y];
    end
    if L >= 2
        H2 = kron(y,y) - reshape(eye(numel(y)), [], 1);
        psi = [psi; H2];
    end
    if L >= 3
        psi = [psi; hermite3_fullvec(y)];
    end
end

function h3 = hermite3_fullvec(y)
    d = numel(y);
    H3 = zeros(d,d,d);
    for i = 1:d
        for j = 1:d
            for k = 1:d
                H3(i,j,k) = y(i)*y(j)*y(k) ...
                    - y(i)*(j==k) ...
                    - y(j)*(i==k) ...
                    - y(k)*(i==j);
            end
        end
    end
    h3 = H3(:);
end

function D = jacobian_population_moments_mra(theta, t, L)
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

function J = jacobian_Tk_mra(theta, d, k)
    p = numel(theta);
    T0 = Tk_mean_mra(theta, d, k);
    q = numel(T0);
    J = zeros(q, p);

    epsFD = 1e-7;
    for j = 1:p
        e = zeros(p,1);
        e(j) = 1;
        Tp = Tk_mean_mra(theta + epsFD*e, d, k);
        Tm = Tk_mean_mra(theta - epsFD*e, d, k);
        J(:,j) = (Tp - Tm) / (2*epsFD);
    end
end

function Tk = Tk_mean_mra(theta, d, k)
    switch k
        case 1
            Tk = zeros(d,1);
            for s = 0:(d-1)
                Tk = Tk + circshift(theta, s);
            end
            Tk = Tk / d;

        case 2
            Tk = zeros(d*d,1);
            for s = 0:(d-1)
                ths = circshift(theta, s);
                Tk = Tk + kron(ths, ths);
            end
            Tk = Tk / d;

        case 3
            Tk = zeros(d*d*d,1);
            for s = 0:(d-1)
                ths = circshift(theta, s);
                Tk = Tk + kron(kron(ths, ths), ths);
            end
            Tk = Tk / d;

        otherwise
            error('Only k=1,2,3 supported.');
    end
end

function nrm = opnorm_sym(A)
    if isempty(A)
        nrm = 0;
        return;
    end
    A = (A + A.') / 2;
    ev = eig(A);
    nrm = max(abs(ev));
end