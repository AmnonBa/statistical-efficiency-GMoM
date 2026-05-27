function out = validate_block_scaling_permutation(varargin)
% VALIDATE_BLOCK_SCALING_PERMUTATION
%
% Numerical validation of the corrected layerwise block asymptotics for the
% permutation-group model:
%
%   Y = t * P_pi * theta + X,
%   pi ~ Unif(S_d),   X ~ N(0, I_d).
%
% The code validates:
%
% 1) Diagonal blocks:
%    Pi_{U_k} I Pi_{U_k} = t^(2k) Gamma_k + O(t^(2k+2)).
%
%    Equivalently,
%    (1/t^(2k)) Pi_{U_k} I Pi_{U_k} - Gamma_k = O(t^2).
%
% 2) Off-diagonal blocks:
%    Pi_{U_k} I Pi_{U_l} = O(t^(k+l+1))   if |k-l| = 1,
%    Pi_{U_k} I Pi_{U_l} = O(t^(k+l+2))   if |k-l| >= 2.
%
%    Equivalently,
%    (1/t^(k+l)) Pi_{U_k} I Pi_{U_l} = O(t)   if |k-l| = 1,
%    (1/t^(k+l)) Pi_{U_k} I Pi_{U_l} = O(t^2) if |k-l| >= 2.
%
% The code computes these quantities for both:
%   - observed Fisher information
%   - GMM information
%
% Default intended usage:
%   - d = 3 uses L = 3
%   - d = 4 uses L = 4
%
% Main update relative to the earlier version:
%   - blocks whose norms stay below a numerical threshold across the tested
%     t-range are marked as "numerically zero" and no slope is fit for them;
%   - slope fitting uses only points above a fitting threshold;
%   - the printed summary distinguishes between nondegenerate blocks and
%     numerically unresolved/vanishing ones.
%
% Usage:
%   out = validate_block_scaling_permutation();
%
%   out = validate_block_scaling_permutation( ...
%       'dims_to_run', [3 4], ...
%       't_list', [0.35 0.30 0.25 0.20 0.15 0.10 0.07 0.05 0.03], ...
%       'make_plots', true, ...
%       'verbose', true);

    %% -------------------- Parse inputs --------------------
    p = inputParser;

    default_theta_map = containers.Map('KeyType','double','ValueType','any');
    default_theta_map(3) = [1.0; -0.6; 0.3];
    default_theta_map(4) = [1.0; -0.6; 0.3; 0.9];

    default_nGH_map = containers.Map('KeyType','double','ValueType','double');
    default_nGH_map(3) = 11;
    default_nGH_map(4) = 7;

    default_L_map = containers.Map('KeyType','double','ValueType','double');
    default_L_map(3) = 3;
    default_L_map(4) = 4;

    p.addParameter('dims_to_run', [3 4], @(x) isnumeric(x) && isvector(x) && all(x >= 2));
    p.addParameter('t_list', [0.12, 0.10, 0.07, 0.05, 0.03], ...
        @(x) isnumeric(x) && isvector(x) && all(x > 0));
    p.addParameter('theta_map', default_theta_map, @(x) isa(x, 'containers.Map'));
    p.addParameter('nGH_map', default_nGH_map, @(x) isa(x, 'containers.Map'));
    p.addParameter('L_map', default_L_map, @(x) isa(x, 'containers.Map'));
    p.addParameter('tol_rank', 1e-8, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('tol_null', 1e-8, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('reg_factor', 1e-12, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('fd_eps', 1e-7, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('zero_block_tol', 1e-8, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('slope_fit_tol', 1e-8, @(x) isnumeric(x) && isscalar(x) && x > 0);
    p.addParameter('min_points_for_slope', 4, @(x) isnumeric(x) && isscalar(x) && x >= 2);
    p.addParameter('make_plots', true, @(x) islogical(x) || isnumeric(x));
    p.addParameter('verbose', true, @(x) islogical(x) || isnumeric(x));

    p.parse(varargin{:});

    dims_to_run = p.Results.dims_to_run(:).';
    t_list      = p.Results.t_list(:).';
    theta_map   = p.Results.theta_map;
    nGH_map     = p.Results.nGH_map;
    L_map       = p.Results.L_map;
    tol_rank    = p.Results.tol_rank;
    tol_null    = p.Results.tol_null;
    reg_factor  = p.Results.reg_factor;
    fd_eps      = p.Results.fd_eps;
    zero_block_tol = p.Results.zero_block_tol;
    slope_fit_tol  = p.Results.slope_fit_tol;
    min_points_for_slope = p.Results.min_points_for_slope;
    make_plots  = logical(p.Results.make_plots);
    verbose     = logical(p.Results.verbose);

    out = struct();
    out.params = struct( ...
        'dims_to_run', dims_to_run, ...
        't_list', t_list, ...
        'tol_rank', tol_rank, ...
        'tol_null', tol_null, ...
        'reg_factor', reg_factor, ...
        'fd_eps', fd_eps, ...
        'zero_block_tol', zero_block_tol, ...
        'slope_fit_tol', slope_fit_tol, ...
        'min_points_for_slope', min_points_for_slope, ...
        'make_plots', make_plots, ...
        'verbose', verbose);

    out.by_dimension = cell(numel(dims_to_run), 1);

    if verbose
        fprintf('============================================================\n');
        fprintf('Blockwise scaling validation for permutation-group model\n');
        fprintf('Diagonal blocks: O(t^2) after normalization\n');
        fprintf('Adjacent off-diagonal blocks: O(t) after normalization\n');
        fprintf('Separated off-diagonal blocks: O(t^2) after normalization\n');
        fprintf('Blocks below numerical threshold are marked as numerically zero\n');
        fprintf('============================================================\n\n');
    end

    %% -------------------- Main loop --------------------
    for id = 1:numel(dims_to_run)
        d = dims_to_run(id);

        if ~isKey(theta_map, d), error('Missing theta_map(%d).', d); end
        if ~isKey(nGH_map, d), error('Missing nGH_map(%d).', d); end
        if ~isKey(L_map, d), error('Missing L_map(%d).', d); end

        theta = theta_map(d);
        theta = theta(:);
        if numel(theta) ~= d
            error('theta_map(%d) must have length %d.', d, d);
        end

        nGH = nGH_map(d);
        L   = L_map(d);
        perms_mat = perms(1:d);
        nPerm = size(perms_mat,1);

        [Xnodes, Wnodes] = gh_tensor_product_normal(d, nGH);

        if verbose
            fprintf('------------------------------------------------------------\n');
            fprintf('Permutation experiment for d = %d\n', d);
            fprintf('------------------------------------------------------------\n');
            fprintf('Using L = %d, #permutations = %d, GH nodes = %d\n', ...
                L, nPerm, size(Xnodes,1));
        end

        %% Build layers from J_1,...,J_L
        Jcells = cell(L,1);
        for k = 1:L
            Jcells{k} = jacobian_Tk_perm(theta, perms_mat, k, fd_eps);
        end

        [U_cells, V_cells] = build_layers_from_J(Jcells, d, tol_rank, tol_null);
        rmax = numel(U_cells);

        dimsU = zeros(rmax,1);
        for k = 1:rmax
            dimsU(k) = size(U_cells{k}, 2);
        end

        Uall = [];
        Gamma_cells = cell(rmax,1);
        for k = 1:rmax
            Uk = U_cells{k};
            Uall = [Uall, Uk]; 
            Gk = (1/factorial(k)) * (Uk' * (Jcells{k}' * Jcells{k}) * Uk);
            Gk = (Gk + Gk') / 2;
            Gamma_cells{k} = Gk;
        end
        Gamma = blkdiag(Gamma_cells{:});

        if verbose
            fprintf('Extracted r_max = %d\n', rmax);
            for k = 1:rmax
                fprintf('dim(U_%d) = %d\n', k, dimsU(k));
            end
            fprintf('\n');
        end

        %% Storage for full matrix
        full_results = zeros(numel(t_list), 8);

        %% Storage for diagonal/off-diagonal block errors
        block_data = cell(rmax, rmax);

        for k = 1:rmax
            for ell = 1:rmax
                block_data{k,ell} = struct( ...
                    'obs_err', zeros(numel(t_list),1), ...
                    'gmm_err', zeros(numel(t_list),1), ...
                    'target_power', [], ...
                    'predicted_slope', [], ...
                    'obs_slope', NaN, ...
                    'gmm_slope', NaN, ...
                    'obs_fit_used', false(numel(t_list),1), ...
                    'gmm_fit_used', false(numel(t_list),1), ...
                    'obs_is_numerically_zero', false, ...
                    'gmm_is_numerically_zero', false, ...
                    'obs_status', '', ...
                    'gmm_status', '');
            end
        end

        I_obs_cell = cell(numel(t_list),1);
        I_gmm_cell = cell(numel(t_list),1);

        %% Main t-loop
        for it = 1:numel(t_list)
            t = t_list(it);
            snr = t^2;

            I_obs = observed_fisher_perm(theta, t, perms_mat, Xnodes, Wnodes);
            Sigma = feature_covariance_perm(theta, t, L, perms_mat, Xnodes, Wnodes);
            Dmat  = jacobian_population_moments_perm(theta, t, L, perms_mat, fd_eps);

            Sigma = (Sigma + Sigma') / 2;
            reg = reg_factor * max(1, norm(Sigma, 'fro'));
            Sigma_reg = Sigma + reg * eye(size(Sigma));

            I_gmm = Dmat' * (Sigma_reg \ Dmat);

            I_obs = (I_obs + I_obs') / 2;
            I_gmm = (I_gmm + I_gmm') / 2;

            I_obs_cell{it} = I_obs;
            I_gmm_cell{it} = I_gmm;

            %% Whole normalized matrix
            Iobs_W = Uall' * I_obs * Uall;
            Igmm_W = Uall' * I_gmm * Uall;

            Iobs_W = (Iobs_W + Iobs_W') / 2;
            Igmm_W = (Igmm_W + Igmm_W') / 2;

            Lambda = build_lambda_from_dims(dimsU, t);

            Nobs = Lambda \ Iobs_W / Lambda;
            Ngmm = Lambda \ Igmm_W / Lambda;
            Ndiff = Lambda \ (Iobs_W - Igmm_W) / Lambda;

            Nobs = (Nobs + Nobs') / 2;
            Ngmm = (Ngmm + Ngmm') / 2;
            Ndiff = (Ndiff + Ndiff') / 2;

            errObsFull = opnorm_sym(Nobs - Gamma);
            errGmmFull = opnorm_sym(Ngmm - Gamma);
            errDiffFull = opnorm_sym(Ndiff);

            full_results(it,1) = t;
            full_results(it,2) = snr;
            full_results(it,3) = errObsFull;
            full_results(it,4) = errObsFull / t;
            full_results(it,5) = errGmmFull;
            full_results(it,6) = errGmmFull / t;
            full_results(it,7) = errDiffFull;
            full_results(it,8) = errDiffFull / t;

            %% Blockwise quantities
            for k = 1:rmax
                Uk = U_cells{k};
                Gk = Gamma_cells{k};

                for ell = 1:rmax
                    Uell = U_cells{ell};

                    Bobs = Uk' * I_obs * Uell;
                    Bgmm = Uk' * I_gmm * Uell;

                    if k == ell
                        Bobs = (Bobs + Bobs') / 2;
                        Bgmm = (Bgmm + Bgmm') / 2;
                    end

                    if k == ell
                        Nobs_blk = Bobs / (t^(2*k));
                        Ngmm_blk = Bgmm / (t^(2*k));

                        errObsBlk = opnorm_sym(Nobs_blk - Gk);
                        errGmmBlk = opnorm_sym(Ngmm_blk - Gk);

                        block_data{k,ell}.target_power = 2;
                        block_data{k,ell}.predicted_slope = 2;
                    else
                        Nobs_blk = Bobs / (t^(k+ell));
                        Ngmm_blk = Bgmm / (t^(k+ell));

                        errObsBlk = opnorm_rect(Nobs_blk);
                        errGmmBlk = opnorm_rect(Ngmm_blk);

                        if abs(k-ell) == 1
                            block_data{k,ell}.target_power = 1;
                            block_data{k,ell}.predicted_slope = 1;
                        else
                            block_data{k,ell}.target_power = 2;
                            block_data{k,ell}.predicted_slope = 2;
                        end
                    end

                    block_data{k,ell}.obs_err(it) = errObsBlk;
                    block_data{k,ell}.gmm_err(it) = errGmmBlk;
                end
            end

            if verbose
                fprintf('t = %.3f | full obs err = %.4e | full gmm err = %.4e | full diff err = %.4e\n', ...
                    t, errObsFull, errGmmFull, errDiffFull);
            end
        end

        %% Fit slopes blockwise with zero-block detection
        for k = 1:rmax
            for ell = 1:rmax
                bd = block_data{k,ell};

                [obs_slope, obs_used, obs_zero, obs_status] = fit_loglog_slope_with_threshold( ...
                    t_list(:), bd.obs_err(:), zero_block_tol, slope_fit_tol, min_points_for_slope);

                [gmm_slope, gmm_used, gmm_zero, gmm_status] = fit_loglog_slope_with_threshold( ...
                    t_list(:), bd.gmm_err(:), zero_block_tol, slope_fit_tol, min_points_for_slope);

                bd.obs_slope = obs_slope;
                bd.gmm_slope = gmm_slope;
                bd.obs_fit_used = obs_used;
                bd.gmm_fit_used = gmm_used;
                bd.obs_is_numerically_zero = obs_zero;
                bd.gmm_is_numerically_zero = gmm_zero;
                bd.obs_status = obs_status;
                bd.gmm_status = gmm_status;

                block_data{k,ell} = bd;
            end
        end

        %% Full slopes
        slopeFullObs  = polyfit(log(full_results(:,1)), log(full_results(:,3)), 1);
        slopeFullGmm  = polyfit(log(full_results(:,1)), log(full_results(:,5)), 1);
        slopeFullDiff = polyfit(log(full_results(:,1)), log(full_results(:,7)), 1);

        Tfull = array2table(full_results, 'VariableNames', ...
            {'t','SNR','obs_err_full','obs_err_full_over_t', ...
             'gmm_err_full','gmm_err_full_over_t', ...
             'diff_err_full','diff_err_full_over_t'});

        if verbose
            fprintf('\nFull-matrix slopes:\n');
            fprintf('  obs  slope = %.4f\n', slopeFullObs(1));
            fprintf('  gmm  slope = %.4f\n', slopeFullGmm(1));
            fprintf('  diff slope = %.4f\n\n', slopeFullDiff(1));

            disp(Tfull);

            fprintf('\nBlockwise slopes/status:\n');
            for k = 1:rmax
                for ell = 1:rmax
                    bd = block_data{k,ell};
                    pred = bd.predicted_slope;

                    fprintf('  block (%d,%d): pred = %d | ', k, ell, pred);

                    if bd.obs_is_numerically_zero
                        fprintf('obs: numerically zero | ');
                    elseif isnan(bd.obs_slope)
                        fprintf('obs: no reliable slope | ');
                    else
                        fprintf('obs slope = %.4f | ', bd.obs_slope);
                    end

                    if bd.gmm_is_numerically_zero
                        fprintf('gmm: numerically zero\n');
                    elseif isnan(bd.gmm_slope)
                        fprintf('gmm: no reliable slope\n');
                    else
                        fprintf('gmm slope = %.4f\n', bd.gmm_slope);
                    end
                end
            end
            fprintf('\n');
        end

        %% Plots
        if make_plots
            % Full normalized matrix error (generic expected O(t))
            figure('Name', sprintf('Permutation d=%d full normalized matrix errors', d));
            loglog(full_results(:,1), full_results(:,3), 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
            loglog(full_results(:,1), full_results(:,5), 's-', 'LineWidth', 1.5, 'MarkerSize', 8);
            loglog(full_results(:,1), full_results(:,7), 'd-', 'LineWidth', 1.5, 'MarkerSize', 8);
            refC = full_results(end,3) / full_results(end,1);
            loglog(full_results(:,1), refC * full_results(:,1), '--', 'LineWidth', 1.5);
            grid on;
            xlabel('t = \beta/\sigma');
            ylabel('operator norm');
            title(sprintf('Permutation d=%d: full normalized matrix error', d));
            legend('||N_{obs}-\Gamma||', '||N_{gmm}-\Gamma||', ...
                   '||N_{obs}-N_{gmm}||', 'reference t', 'Location', 'best');

            % Blockwise plots: skip numerically zero blocks
            for k = 1:rmax
                for ell = 1:rmax
                    bd = block_data{k,ell};

                    if bd.obs_is_numerically_zero && bd.gmm_is_numerically_zero
                        continue;
                    end

                    figure('Name', sprintf('Permutation d=%d block (%d,%d)', d, k, ell));
                    if ~bd.obs_is_numerically_zero
                        loglog(t_list, bd.obs_err, 'o-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
                    end
                    if ~bd.gmm_is_numerically_zero
                        loglog(t_list, bd.gmm_err, 's-', 'LineWidth', 1.5, 'MarkerSize', 8); hold on;
                    end

                    refPow = bd.predicted_slope;
                    ref_source = [];
                    if ~bd.obs_is_numerically_zero
                        ref_source = bd.obs_err;
                    elseif ~bd.gmm_is_numerically_zero
                        ref_source = bd.gmm_err;
                    end
                    if ~isempty(ref_source)
                        refC = ref_source(end) / (t_list(end)^refPow);
                        loglog(t_list, refC * (t_list.^refPow), '--', 'LineWidth', 1.5);
                    end

                    grid on;
                    xlabel('t = \beta/\sigma');
                    ylabel('operator norm');

                    if k == ell
                        ttl = sprintf('Permutation d=%d: diagonal block (%d,%d), expected t^2', d, k, ell);
                    elseif abs(k-ell) == 1
                        ttl = sprintf('Permutation d=%d: adjacent block (%d,%d), expected t', d, k, ell);
                    else
                        ttl = sprintf('Permutation d=%d: separated block (%d,%d), expected t^2', d, k, ell);
                    end
                    title(ttl);

                    lgd = {};
                    if ~bd.obs_is_numerically_zero, lgd{end+1} = 'obs'; end 
                    if ~bd.gmm_is_numerically_zero, lgd{end+1} = 'gmm'; end 
                    if ~isempty(ref_source), lgd{end+1} = sprintf('reference t^{%d}', refPow); end 
                    legend(lgd, 'Location', 'best');
                end
            end
        end

        %% Save output
        out.by_dimension{id} = struct( ...
            'd', d, ...
            'L', L, ...
            'theta', theta, ...
            'nGH', nGH, ...
            'nPerm', nPerm, ...
            'U_cells', {U_cells}, ...
            'V_cells', {V_cells}, ...
            'dimsU', dimsU, ...
            'Uall', Uall, ...
            'Gamma_cells', {Gamma_cells}, ...
            'Gamma', Gamma, ...
            'full_results', full_results, ...
            'full_table', Tfull, ...
            'full_slopes', struct('obs', slopeFullObs(1), 'gmm', slopeFullGmm(1), 'diff', slopeFullDiff(1)), ...
            'block_data', {block_data}, ...
            'I_obs_cell', {I_obs_cell}, ...
            'I_gmm_cell', {I_gmm_cell});
    end
end

%% ========================= Helpers =========================

function [slope, used_mask, is_zero, status] = fit_loglog_slope_with_threshold(tvals, errs, zero_tol, fit_tol, min_points)
    errs = errs(:);
    tvals = tvals(:);

    is_zero = all(errs <= zero_tol);
    if is_zero
        slope = NaN;
        used_mask = false(size(errs));
        status = 'numerically zero';
        return;
    end

    used_mask = errs > fit_tol;
    if nnz(used_mask) < min_points
        slope = NaN;
        status = 'insufficient reliable points';
        return;
    end

    coeff = polyfit(log(tvals(used_mask)), log(errs(used_mask)), 1);
    slope = coeff(1);
    status = 'fitted';
end

function Lambda = build_lambda_from_dims(dimsU, t)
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
            A = [A; Jcells{j}]; 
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

function Iobs = observed_fisher_perm(theta, t, perms_mat, Xnodes, Wnodes)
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

function s = score_perm_model(y, t, perms_mat, MU)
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

function a = softmax_stable(v)
    vmax = max(v);
    u = exp(v - vmax);
    a = u / sum(u);
end

function Sigma = feature_covariance_perm(theta, t, L, perms_mat, Xnodes, Wnodes)
    muPsi = population_feature_mean_perm(theta, t, L, perms_mat);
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
            psi = hermite_feature_stack(y, L);
            z = psi - muPsi;
            Sigma = Sigma + (Wnodes(i) / nPerm) * (z * z.');
        end
    end

    Sigma = (Sigma + Sigma.') / 2;
end

function muPsi = population_feature_mean_perm(theta, t, L, perms_mat)
    nPerm = size(perms_mat, 1);
    d = numel(theta);

    muPsi = [];

    if L >= 1
        T1 = zeros(d,1);
        for pidx = 1:nPerm
            mu = theta(perms_mat(pidx,:));
            mu = mu(:);
            T1 = T1 + mu;
        end
        T1 = T1 / nPerm;
        muPsi = [muPsi; t * T1];
    end

    if L >= 2
        T2 = zeros(d*d,1);
        for pidx = 1:nPerm
            mu = theta(perms_mat(pidx,:));
            mu = mu(:);
            T2 = T2 + kron(mu, mu);
        end
        T2 = T2 / nPerm;
        muPsi = [muPsi; t^2 * T2];
    end

    if L >= 3
        T3 = zeros(d*d*d,1);
        for pidx = 1:nPerm
            mu = theta(perms_mat(pidx,:));
            mu = mu(:);
            T3 = T3 + kron(kron(mu, mu), mu);
        end
        T3 = T3 / nPerm;
        muPsi = [muPsi; t^3 * T3];
    end

    if L >= 4
        T4 = zeros(d^4,1);
        for pidx = 1:nPerm
            mu = theta(perms_mat(pidx,:));
            mu = mu(:);
            T4 = T4 + kron(kron(kron(mu, mu), mu), mu);
        end
        T4 = T4 / nPerm;
        muPsi = [muPsi; t^4 * T4];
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
    if L >= 4
        psi = [psi; hermite4_fullvec(y)];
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

function h4 = hermite4_fullvec(y)
    d = numel(y);
    H4 = zeros(d,d,d,d);

    for i = 1:d
        for j = 1:d
            for k = 1:d
                for l = 1:d
                    val = y(i)*y(j)*y(k)*y(l);

                    val = val ...
                        - double(i==j)*y(k)*y(l) ...
                        - double(i==k)*y(j)*y(l) ...
                        - double(i==l)*y(j)*y(k) ...
                        - double(j==k)*y(i)*y(l) ...
                        - double(j==l)*y(i)*y(k) ...
                        - double(k==l)*y(i)*y(j);

                    val = val ...
                        + double(i==j)*double(k==l) ...
                        + double(i==k)*double(j==l) ...
                        + double(i==l)*double(j==k);

                    H4(i,j,k,l) = val;
                end
            end
        end
    end

    h4 = H4(:);
end

function D = jacobian_population_moments_perm(theta, t, L, perms_mat, epsFD)
    p = numel(theta);
    M0 = population_feature_mean_perm(theta, t, L, perms_mat);
    q = numel(M0);
    D = zeros(q, p);

    for j = 1:p
        e = zeros(p,1);
        e(j) = 1;
        Mp = population_feature_mean_perm(theta + epsFD*e, t, L, perms_mat);
        Mm = population_feature_mean_perm(theta - epsFD*e, t, L, perms_mat);
        D(:,j) = (Mp - Mm) / (2*epsFD);
    end
end

function J = jacobian_Tk_perm(theta, perms_mat, k, epsFD)
    p = numel(theta);
    T0 = Tk_mean_perm(theta, perms_mat, k);
    q = numel(T0);
    J = zeros(q, p);

    for j = 1:p
        e = zeros(p,1);
        e(j) = 1;
        Tp = Tk_mean_perm(theta + epsFD*e, perms_mat, k);
        Tm = Tk_mean_perm(theta - epsFD*e, perms_mat, k);
        J(:,j) = (Tp - Tm) / (2*epsFD);
    end
end

function Tk = Tk_mean_perm(theta, perms_mat, k)
    nPerm = size(perms_mat, 1);
    d = numel(theta);

    switch k
        case 1
            Tk = zeros(d,1);
            for pidx = 1:nPerm
                mu = theta(perms_mat(pidx,:));
                mu = mu(:);
                Tk = Tk + mu;
            end
            Tk = Tk / nPerm;

        case 2
            Tk = zeros(d*d,1);
            for pidx = 1:nPerm
                mu = theta(perms_mat(pidx,:));
                mu = mu(:);
                Tk = Tk + kron(mu,mu);
            end
            Tk = Tk / nPerm;

        case 3
            Tk = zeros(d*d*d,1);
            for pidx = 1:nPerm
                mu = theta(perms_mat(pidx,:));
                mu = mu(:);
                Tk = Tk + kron(kron(mu,mu),mu);
            end
            Tk = Tk / nPerm;

        case 4
            Tk = zeros(d^4,1);
            for pidx = 1:nPerm
                mu = theta(perms_mat(pidx,:));
                mu = mu(:);
                Tk = Tk + kron(kron(kron(mu,mu),mu),mu);
            end
            Tk = Tk / nPerm;

        otherwise
            error('Only k=1,2,3,4 supported.');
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

function nrm = opnorm_rect(A)
    if isempty(A)
        nrm = 0;
        return;
    end
    s = svd(A);
    nrm = s(1);
end