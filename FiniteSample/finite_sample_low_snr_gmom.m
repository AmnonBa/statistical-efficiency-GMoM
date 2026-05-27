function results = finite_sample_low_snr_gmom()
% FINITE_SAMPLE_LOW_SNR_GMM_COMPARE_MLE_M2_M3
%
% Finite-sample local comparison for a small equal-weight spherical GMM.
%
% Compares:
%   1) MLE
%   2) feasible GMM using moments up to order 3
%   3) naive GMM using moments up to order 3
%   4) feasible GMM using moments up to order 2
%   5) naive GMM using moments up to order 2
%
% Model:
%   X ~ (1/K) sum_{k=1}^K N(t * mu_k, I_d)
%
% Main purpose:
%   Compare the correctly specified third-order GMM with the truncated
%   second-order GMM, and see how both behave relative to MLE.
%
% Outputs:
%   In addition to the scaled MSE diagnostics, the code also reports the
%   ordinary normalized MSE
%
%       E ||theta_hat - theta_true||^2 / ||theta_true||^2
%
%   estimated empirically across Monte Carlo trials after alignment.
%
% Notes:
%   - For K = 3, the locally informative order is typically r = 3.
%   - Thus, GMM up to order 3 is the natural efficient candidate.
%   - GMM up to order 2 is intentionally truncated and may fail,
%     especially when the initialization is less protected.
%
% All estimators are initialized from the SAME theta_init in each trial.
%
% To run:
%   results = finite_sample_low_snr_gmm_compare_mle_m2_m3();

    clc;
    rng(1);

    fprintf('============================================================\n');
    fprintf('Finite-sample local low-SNR comparison\n');
    fprintf('MLE vs GMM(1:3) vs GMM(1:2)\n');
    fprintf('============================================================\n\n');

    % ------------------------------------------------------------
    % Problem setup
    % ------------------------------------------------------------
    K = 3;
    d = 4;   % change freely

    % Either set means manually:
    % means_true = [
    %      1.20,  0.10,  0.00,  0.30;
    %     -0.70,  0.80,  0.20, -0.50;
    %     -0.30, -1.10, -0.40,  0.90];

    % Or sample a random configuration:
    means_true = randn(K,d);
    theta_true = means_true(:);
    thetaTrueNorm2 = norm(theta_true)^2;

    % Low-SNR values
    tList = [0.8, 0.56, 0.4, 0.28, 0.2, 0.14];

    % Sample sizes
    nList = [5000, 10000, 20000, 40000] * 10;

    % Monte Carlo trials
    nTrials = 200;

    % Initialization controls
    initInflation = 30.0;
    initStdCap    = 15.0;
    initStdFloor  = 0.00;   % can set e.g. 0.05 if desired

    % Ridge for feasible covariance weights
    ridgeScale = 1e-4;

    % Permutations for alignment
    allPerms = perms(1:K);

    fprintf('K = %d, d = %d, trials per setting = %d\n', K, d, nTrials);
    fprintf('Feature dimension q2 = d + d^2       = %d\n', d + d^2);
    fprintf('Feature dimension q3 = d + d^2 + d^3 = %d\n', d + d^2 + d^3);
    fprintf('||theta_true||^2 = %.4e\n', thetaTrueNorm2);
    fprintf('True means:\n');
    disp(means_true);

    results = struct();
    idxRes = 0;

    for it = 1:numel(tList)
        t = tList(it);

        fprintf('\n============================================================\n');
        fprintf('t = %.3f, SNR = %.3e\n', t, t^2);
        fprintf('============================================================\n');

        for in = 1:numel(nList)
            n = nList(in);
            effInfo_r3 = n * t^6;
            effInfo_r2 = n * t^4;

            initNoiseStd = max(initStdFloor, ...
                min(initStdCap, initInflation / max(sqrt(n) * t^3, 1e-12)));

            fprintf('  n = %6d | n*t^6 = %.3e | n*t^4 = %.3e | initStd = %.3e ...\n', ...
                n, effInfo_r3, effInfo_r2, initNoiseStd);

            % --------------------------------------------------------
            % Per-trial storage
            % --------------------------------------------------------
            p = K*d;

            err2_mle       = zeros(nTrials,1);
            err2_gmm3_feas = zeros(nTrials,1);
            err2_gmm3_naiv = zeros(nTrials,1);
            err2_gmm2_feas = zeros(nTrials,1);
            err2_gmm2_naiv = zeros(nTrials,1);

            rescaledErr3_mle       = zeros(nTrials, p);
            rescaledErr3_gmm3_feas = zeros(nTrials, p);
            rescaledErr3_gmm3_naiv = zeros(nTrials, p);
            rescaledErr3_gmm2_feas = zeros(nTrials, p);
            rescaledErr3_gmm2_naiv = zeros(nTrials, p);

            rescaledErr2_mle       = zeros(nTrials, p);
            rescaledErr2_gmm3_feas = zeros(nTrials, p);
            rescaledErr2_gmm3_naiv = zeros(nTrials, p);
            rescaledErr2_gmm2_feas = zeros(nTrials, p);
            rescaledErr2_gmm2_naiv = zeros(nTrials, p);

            obj_mle       = zeros(nTrials,1);
            obj_gmm3_feas = zeros(nTrials,1);
            obj_gmm3_naiv = zeros(nTrials,1);
            obj_gmm2_feas = zeros(nTrials,1);
            obj_gmm2_naiv = zeros(nTrials,1);

            % --------------------------------------------------------
            % Monte Carlo trials
            % --------------------------------------------------------
            for tr = 1:nTrials
                % ----------------------------------------------------
                % Generate data
                % ----------------------------------------------------
                X = sample_gmm_standardized(means_true, t, n);

                % ----------------------------------------------------
                % Empirical moments / feature covariances
                % ----------------------------------------------------
                [mhat2, Psi2] = empirical_hermite_moments_up_to_2(X);
                SigmaHat2 = empirical_feature_covariance(Psi2);
                q2 = numel(mhat2);
                ridge2 = ridgeScale * trace(SigmaHat2) / max(q2,1);
                Wfeas2 = pinv(SigmaHat2 + ridge2 * eye(q2));

                [mhat3, Psi3] = empirical_hermite_moments_up_to_3(X);
                SigmaHat3 = empirical_feature_covariance(Psi3);
                q3 = numel(mhat3);
                ridge3 = ridgeScale * trace(SigmaHat3) / max(q3,1);
                Wfeas3 = pinv(SigmaHat3 + ridge3 * eye(q3));

                % ----------------------------------------------------
                % Common initialization for all methods
                % ----------------------------------------------------
                theta_init = theta_true + initNoiseStd * randn(size(theta_true));

                % ----------------------------------------------------
                % Naive GMM up to order 2
                % ----------------------------------------------------
                objGMM2naive = @(th) gmm_objective_up_to_2(mhat2, reshape(th, K, d), t, []);
                theta_gmm2_naive = minimize_objective(objGMM2naive, theta_init);
                obj_gmm2_naiv(tr) = objGMM2naive(theta_gmm2_naive);

                % ----------------------------------------------------
                % Feasible GMM up to order 2
                % ----------------------------------------------------
                objGMM2feas = @(th) gmm_objective_up_to_2(mhat2, reshape(th, K, d), t, Wfeas2);
                theta_gmm2_feas = minimize_objective(objGMM2feas, theta_init);
                obj_gmm2_feas(tr) = objGMM2feas(theta_gmm2_feas);

                % ----------------------------------------------------
                % Naive GMM up to order 3
                % ----------------------------------------------------
                objGMM3naive = @(th) gmm_objective_up_to_3(mhat3, reshape(th, K, d), t, []);
                theta_gmm3_naive = minimize_objective(objGMM3naive, theta_init);
                obj_gmm3_naiv(tr) = objGMM3naive(theta_gmm3_naive);

                % ----------------------------------------------------
                % Feasible GMM up to order 3
                % ----------------------------------------------------
                objGMM3feas = @(th) gmm_objective_up_to_3(mhat3, reshape(th, K, d), t, Wfeas3);
                theta_gmm3_feas = minimize_objective(objGMM3feas, theta_init);
                obj_gmm3_feas(tr) = objGMM3feas(theta_gmm3_feas);

                % ----------------------------------------------------
                % MLE
                % ----------------------------------------------------
                objMLE = @(th) negloglik_gmm_standardized(X, reshape(th, K, d), t);
                theta_mle = minimize_objective(objMLE, theta_init);
                obj_mle(tr) = objMLE(theta_mle);

                % ----------------------------------------------------
                % Align for evaluation
                % ----------------------------------------------------
                [theta_mle_aligned,       err2_mle(tr)]       = align_theta(theta_mle,        theta_true, K, d, allPerms);
                [theta_gmm3_feas_aligned, err2_gmm3_feas(tr)] = align_theta(theta_gmm3_feas,  theta_true, K, d, allPerms);
                [theta_gmm3_naiv_aligned, err2_gmm3_naiv(tr)] = align_theta(theta_gmm3_naive, theta_true, K, d, allPerms);
                [theta_gmm2_feas_aligned, err2_gmm2_feas(tr)] = align_theta(theta_gmm2_feas,  theta_true, K, d, allPerms);
                [theta_gmm2_naiv_aligned, err2_gmm2_naiv(tr)] = align_theta(theta_gmm2_naive, theta_true, K, d, allPerms);

                % ----------------------------------------------------
                % Rescaled errors
                % ----------------------------------------------------
                scale3 = sqrt(n) * t^3;
                scale2 = sqrt(n) * t^2;

                rescaledErr3_mle(tr,:)       = scale3 * (theta_mle_aligned(:)       - theta_true(:)).';
                rescaledErr3_gmm3_feas(tr,:) = scale3 * (theta_gmm3_feas_aligned(:) - theta_true(:)).';
                rescaledErr3_gmm3_naiv(tr,:) = scale3 * (theta_gmm3_naiv_aligned(:) - theta_true(:)).';
                rescaledErr3_gmm2_feas(tr,:) = scale3 * (theta_gmm2_feas_aligned(:) - theta_true(:)).';
                rescaledErr3_gmm2_naiv(tr,:) = scale3 * (theta_gmm2_naiv_aligned(:) - theta_true(:)).';

                rescaledErr2_mle(tr,:)       = scale2 * (theta_mle_aligned(:)       - theta_true(:)).';
                rescaledErr2_gmm3_feas(tr,:) = scale2 * (theta_gmm3_feas_aligned(:) - theta_true(:)).';
                rescaledErr2_gmm3_naiv(tr,:) = scale2 * (theta_gmm3_naiv_aligned(:) - theta_true(:)).';
                rescaledErr2_gmm2_feas(tr,:) = scale2 * (theta_gmm2_feas_aligned(:) - theta_true(:)).';
                rescaledErr2_gmm2_naiv(tr,:) = scale2 * (theta_gmm2_naiv_aligned(:) - theta_true(:)).';
            end

            % --------------------------------------------------------
            % Ordinary normalized MSE
            % --------------------------------------------------------
            normMSE_mle       = mean(err2_mle)       / max(thetaTrueNorm2, eps);
            normMSE_gmm3_feas = mean(err2_gmm3_feas) / max(thetaTrueNorm2, eps);
            normMSE_gmm3_naiv = mean(err2_gmm3_naiv) / max(thetaTrueNorm2, eps);
            normMSE_gmm2_feas = mean(err2_gmm2_feas) / max(thetaTrueNorm2, eps);
            normMSE_gmm2_naiv = mean(err2_gmm2_naiv) / max(thetaTrueNorm2, eps);

            % --------------------------------------------------------
            % Summaries under r = 3 scaling
            % --------------------------------------------------------
            stats3_mle       = summarize_rescaled_errors(rescaledErr3_mle);
            stats3_gmm3_feas = summarize_rescaled_errors(rescaledErr3_gmm3_feas);
            stats3_gmm3_naiv = summarize_rescaled_errors(rescaledErr3_gmm3_naiv);
            stats3_gmm2_feas = summarize_rescaled_errors(rescaledErr3_gmm2_feas);
            stats3_gmm2_naiv = summarize_rescaled_errors(rescaledErr3_gmm2_naiv);

            % --------------------------------------------------------
            % Summaries under r = 2 scaling
            % --------------------------------------------------------
            stats2_mle       = summarize_rescaled_errors(rescaledErr2_mle);
            stats2_gmm3_feas = summarize_rescaled_errors(rescaledErr2_gmm3_feas);
            stats2_gmm3_naiv = summarize_rescaled_errors(rescaledErr2_gmm3_naiv);
            stats2_gmm2_feas = summarize_rescaled_errors(rescaledErr2_gmm2_feas);
            stats2_gmm2_naiv = summarize_rescaled_errors(rescaledErr2_gmm2_naiv);

            % Relative comparisons to MLE under r=3 scaling
            ratio3_gmm3_feas = stats3_gmm3_feas.traceCov / max(stats3_mle.traceCov, eps);
            ratio3_gmm3_naiv = stats3_gmm3_naiv.traceCov / max(stats3_mle.traceCov, eps);
            ratio3_gmm2_feas = stats3_gmm2_feas.traceCov / max(stats3_mle.traceCov, eps);
            ratio3_gmm2_naiv = stats3_gmm2_naiv.traceCov / max(stats3_mle.traceCov, eps);

            covErr3_gmm3_feas = norm(stats3_gmm3_feas.Cov - stats3_mle.Cov, 'fro') / max(norm(stats3_mle.Cov, 'fro'), eps);
            covErr3_gmm3_naiv = norm(stats3_gmm3_naiv.Cov - stats3_mle.Cov, 'fro') / max(norm(stats3_mle.Cov, 'fro'), eps);
            covErr3_gmm2_feas = norm(stats3_gmm2_feas.Cov - stats3_mle.Cov, 'fro') / max(norm(stats3_mle.Cov, 'fro'), eps);
            covErr3_gmm2_naiv = norm(stats3_gmm2_naiv.Cov - stats3_mle.Cov, 'fro') / max(norm(stats3_mle.Cov, 'fro'), eps);

            fprintf('    norm. MSE      : MLE = %.3e | GMM3-feas = %.3e | GMM3-naive = %.3e | GMM2-feas = %.3e | GMM2-naive = %.3e\n', ...
                normMSE_mle, normMSE_gmm3_feas, normMSE_gmm3_naiv, normMSE_gmm2_feas, normMSE_gmm2_naiv);

            fprintf('    [r=3] scaled MSE : MLE = %.3e | GMM3-feas = %.3e | GMM3-naive = %.3e | GMM2-feas = %.3e | GMM2-naive = %.3e\n', ...
                stats3_mle.scaledMSE, stats3_gmm3_feas.scaledMSE, stats3_gmm3_naiv.scaledMSE, ...
                stats3_gmm2_feas.scaledMSE, stats3_gmm2_naiv.scaledMSE);

            fprintf('    [r=3] trace(cov) : MLE = %.3e | GMM3-feas = %.3e | GMM3-naive = %.3e | GMM2-feas = %.3e | GMM2-naive = %.3e\n', ...
                stats3_mle.traceCov, stats3_gmm3_feas.traceCov, stats3_gmm3_naiv.traceCov, ...
                stats3_gmm2_feas.traceCov, stats3_gmm2_naiv.traceCov);

            fprintf('    [r=3] rel eff    : GMM3-feas/MLE = %.3f | GMM3-naive/MLE = %.3f | GMM2-feas/MLE = %.3f | GMM2-naive/MLE = %.3f\n', ...
                ratio3_gmm3_feas, ratio3_gmm3_naiv, ratio3_gmm2_feas, ratio3_gmm2_naiv);

            fprintf('    [r=3] cov gap    : GMM3-feas = %.3e | GMM3-naive = %.3e | GMM2-feas = %.3e | GMM2-naive = %.3e\n', ...
                covErr3_gmm3_feas, covErr3_gmm3_naiv, covErr3_gmm2_feas, covErr3_gmm2_naiv);

            fprintf('    [r=2] scaled MSE : MLE = %.3e | GMM3-feas = %.3e | GMM3-naive = %.3e | GMM2-feas = %.3e | GMM2-naive = %.3e\n', ...
                stats2_mle.scaledMSE, stats2_gmm3_feas.scaledMSE, stats2_gmm3_naiv.scaledMSE, ...
                stats2_gmm2_feas.scaledMSE, stats2_gmm2_naiv.scaledMSE);

            % --------------------------------------------------------
            % Save results
            % --------------------------------------------------------
            idxRes = idxRes + 1;

            results(idxRes).t = t;
            results(idxRes).n = n;
            results(idxRes).SNR = t^2;
            results(idxRes).effectiveInfo_r3 = effInfo_r3;
            results(idxRes).effectiveInfo_r2 = effInfo_r2;
            results(idxRes).initNoiseStd = initNoiseStd;

            results(idxRes).means_true = means_true;
            results(idxRes).theta_true = theta_true;
            results(idxRes).thetaTrueNorm2 = thetaTrueNorm2;

            results(idxRes).normMSE_mle       = normMSE_mle;
            results(idxRes).normMSE_gmm3_feas = normMSE_gmm3_feas;
            results(idxRes).normMSE_gmm3_naiv = normMSE_gmm3_naiv;
            results(idxRes).normMSE_gmm2_feas = normMSE_gmm2_feas;
            results(idxRes).normMSE_gmm2_naiv = normMSE_gmm2_naiv;

            results(idxRes).stats3_mle       = stats3_mle;
            results(idxRes).stats3_gmm3_feas = stats3_gmm3_feas;
            results(idxRes).stats3_gmm3_naiv = stats3_gmm3_naiv;
            results(idxRes).stats3_gmm2_feas = stats3_gmm2_feas;
            results(idxRes).stats3_gmm2_naiv = stats3_gmm2_naiv;

            results(idxRes).stats2_mle       = stats2_mle;
            results(idxRes).stats2_gmm3_feas = stats2_gmm3_feas;
            results(idxRes).stats2_gmm3_naiv = stats2_gmm3_naiv;
            results(idxRes).stats2_gmm2_feas = stats2_gmm2_feas;
            results(idxRes).stats2_gmm2_naiv = stats2_gmm2_naiv;

            results(idxRes).ratio3_gmm3_feas = ratio3_gmm3_feas;
            results(idxRes).ratio3_gmm3_naiv = ratio3_gmm3_naiv;
            results(idxRes).ratio3_gmm2_feas = ratio3_gmm2_feas;
            results(idxRes).ratio3_gmm2_naiv = ratio3_gmm2_naiv;

            results(idxRes).covErr3_gmm3_feas = covErr3_gmm3_feas;
            results(idxRes).covErr3_gmm3_naiv = covErr3_gmm3_naiv;
            results(idxRes).covErr3_gmm2_feas = covErr3_gmm2_feas;
            results(idxRes).covErr3_gmm2_naiv = covErr3_gmm2_naiv;

            results(idxRes).obj_mle       = obj_mle;
            results(idxRes).obj_gmm3_feas = obj_gmm3_feas;
            results(idxRes).obj_gmm3_naiv = obj_gmm3_naiv;
            results(idxRes).obj_gmm2_feas = obj_gmm2_feas;
            results(idxRes).obj_gmm2_naiv = obj_gmm2_naiv;

            results(idxRes).err2_mle       = err2_mle;
            results(idxRes).err2_gmm3_feas = err2_gmm3_feas;
            results(idxRes).err2_gmm3_naiv = err2_gmm3_naiv;
            results(idxRes).err2_gmm2_feas = err2_gmm2_feas;
            results(idxRes).err2_gmm2_naiv = err2_gmm2_naiv;
        end
    end

    make_plots_compare_all(results, tList, nList);

    fprintf('\nDone.\n');
end

% ======================================================================
% Data generation
% ======================================================================

function X = sample_gmm_standardized(means, t, n)
    [K, ~] = size(means);
    z = randi(K, n, 1);
    X = randn(n, size(means,2));
    for i = 1:n
        X(i,:) = X(i,:) + t * means(z(i), :);
    end
end

% ======================================================================
% MLE objective
% ======================================================================

function val = negloglik_gmm_standardized(X, means, t)
    [K, ~] = size(means);

    logTerms = zeros(size(X,1), K);
    for k = 1:K
        mu = means(k,:);
        quad = sum((X - t*mu).^2, 2);
        logTerms(:,k) = -0.5 * quad;
    end

    m = max(logTerms, [], 2);
    lse = m + log(sum(exp(logTerms - m), 2));
    val = -sum(lse - log(K));
end

% ======================================================================
% GMM objectives
% ======================================================================

function val = gmm_objective_up_to_2(mhat, means, t, W)
    mth = population_hermite_moments_up_to_2(means, t);
    diff = mhat - mth;
    if isempty(W)
        val = diff' * diff;
    else
        val = diff' * W * diff;
    end
end

function val = gmm_objective_up_to_3(mhat, means, t, W)
    mth = population_hermite_moments_up_to_3(means, t);
    diff = mhat - mth;
    if isempty(W)
        val = diff' * diff;
    else
        val = diff' * W * diff;
    end
end

% ======================================================================
% Empirical Hermite moments
% ======================================================================

function [mhat, Psi] = empirical_hermite_moments_up_to_2(X)
    [n, d] = size(X);
    q = d + d^2;
    Psi = zeros(q, n);

    for i = 1:n
        Psi(:,i) = hermite_features_up_to_2(X(i,:).');
    end

    mhat = mean(Psi, 2);
end

function [mhat, Psi] = empirical_hermite_moments_up_to_3(X)
    [n, d] = size(X);
    q = d + d^2 + d^3;
    Psi = zeros(q, n);

    for i = 1:n
        Psi(:,i) = hermite_features_up_to_3(X(i,:).');
    end

    mhat = mean(Psi, 2);
end

function SigmaHat = empirical_feature_covariance(Psi)
    mhat = mean(Psi, 2);
    C = Psi - mhat;
    SigmaHat = (C * C.') / size(Psi, 2);
end

% ======================================================================
% Population moments
% ======================================================================

function m = population_hermite_moments_up_to_2(means, t)
    [K, d] = size(means);

    m1 = t * mean(means, 1).';

    M2 = zeros(d, d);
    for k = 1:K
        mu = means(k,:).';
        M2 = M2 + (mu * mu.') / K;
    end

    m2 = (t^2) * M2(:);
    m = [m1; m2];
end

function m = population_hermite_moments_up_to_3(means, t)
    [K, d] = size(means);

    m1 = t * mean(means, 1).';

    M2 = zeros(d, d);
    M3 = zeros(d, d, d);
    for k = 1:K
        mu = means(k,:).';
        M2 = M2 + (mu * mu.') / K;
        M3 = M3 + outer3(mu) / K;
    end

    m2 = (t^2) * M2(:);
    m3 = (t^3) * M3(:);

    m = [m1; m2; m3];
end

% ======================================================================
% Hermite features
% ======================================================================

function feat = hermite_features_up_to_2(x)
    x = x(:);
    d = numel(x);

    H1 = x;
    H2 = x * x.' - eye(d);

    feat = [H1; H2(:)];
end

function feat = hermite_features_up_to_3(x)
    x = x(:);
    d = numel(x);

    H1 = x;
    H2 = x * x.' - eye(d);

    H3 = zeros(d,d,d);
    for i = 1:d
        for j = 1:d
            for k = 1:d
                H3(i,j,k) = x(i)*x(j)*x(k) ...
                    - double(i==j)*x(k) ...
                    - double(i==k)*x(j) ...
                    - double(j==k)*x(i);
            end
        end
    end

    feat = [H1; H2(:); H3(:)];
end

% ======================================================================
% Optimization helper
% ======================================================================

function theta_hat = minimize_objective(obj, theta_init)
    if license('test', 'optimization_toolbox')
        opts = optimoptions('fminunc', ...
            'Algorithm', 'quasi-newton', ...
            'Display', 'off', ...
            'MaxIterations', 300, ...
            'MaxFunctionEvaluations', 5e4, ...
            'OptimalityTolerance', 1e-8, ...
            'StepTolerance', 1e-10);
        theta_hat = fminunc(obj, theta_init, opts);
    else
        opts = optimset('Display','off', ...
            'MaxIter',3000, ...
            'MaxFunEvals',5e4, ...
            'TolX',1e-8, ...
            'TolFun',1e-8);
        theta_hat = fminsearch(obj, theta_init, opts);
    end
end

% ======================================================================
% Alignment
% ======================================================================

function [theta_aligned, bestErr2] = align_theta(theta_hat, theta_true, K, d, allPerms)
    means_hat  = reshape(theta_hat,  K, d);
    means_true = reshape(theta_true, K, d);

    bestErr2 = inf;
    theta_aligned = theta_hat;

    for p = 1:size(allPerms,1)
        perm = allPerms(p,:);
        cand = means_hat(perm, :);
        err2 = sum((cand(:) - means_true(:)).^2);
        if err2 < bestErr2
            bestErr2 = err2;
            theta_aligned = cand(:);
        end
    end
end

% ======================================================================
% Summaries
% ======================================================================

function stats = summarize_rescaled_errors(E)
    meanRes = mean(E, 1).';
    CovMat = cov(E, 1);

    stats.mean = meanRes;
    stats.biasNorm = norm(meanRes);
    stats.Cov = CovMat;
    stats.traceCov = trace(CovMat);
    stats.scaledMSE = mean(sum(E.^2, 2));
end

% ======================================================================
% Plotting
% ======================================================================

function make_plots_compare_all(results, tList, nList)
    nt = numel(tList);
    nn = numel(nList);

    scaledMSE3_mle       = zeros(nt, nn);
    scaledMSE3_gmm3_feas = zeros(nt, nn);
    scaledMSE3_gmm3_naiv = zeros(nt, nn);
    scaledMSE3_gmm2_feas = zeros(nt, nn);
    scaledMSE3_gmm2_naiv = zeros(nt, nn);

    scaledMSE2_mle       = zeros(nt, nn);
    scaledMSE2_gmm3_feas = zeros(nt, nn);
    scaledMSE2_gmm3_naiv = zeros(nt, nn);
    scaledMSE2_gmm2_feas = zeros(nt, nn);
    scaledMSE2_gmm2_naiv = zeros(nt, nn);

    normMSE_mle       = zeros(nt, nn);
    normMSE_gmm3_feas = zeros(nt, nn);
    normMSE_gmm3_naiv = zeros(nt, nn);
    normMSE_gmm2_feas = zeros(nt, nn);
    normMSE_gmm2_naiv = zeros(nt, nn);

    ratio3_gmm3_feas = zeros(nt, nn);
    ratio3_gmm3_naiv = zeros(nt, nn);
    ratio3_gmm2_feas = zeros(nt, nn);
    ratio3_gmm2_naiv = zeros(nt, nn);

    covErr3_gmm3_feas = zeros(nt, nn);
    covErr3_gmm3_naiv = zeros(nt, nn);
    covErr3_gmm2_feas = zeros(nt, nn);
    covErr3_gmm2_naiv = zeros(nt, nn);

    effInfo_r3 = zeros(nt, nn);
    effInfo_r2 = zeros(nt, nn);

    idx = 0;
    for it = 1:nt
        for in = 1:nn
            idx = idx + 1;

            scaledMSE3_mle(it,in)       = results(idx).stats3_mle.scaledMSE;
            scaledMSE3_gmm3_feas(it,in) = results(idx).stats3_gmm3_feas.scaledMSE;
            scaledMSE3_gmm3_naiv(it,in) = results(idx).stats3_gmm3_naiv.scaledMSE;
            scaledMSE3_gmm2_feas(it,in) = results(idx).stats3_gmm2_feas.scaledMSE;
            scaledMSE3_gmm2_naiv(it,in) = results(idx).stats3_gmm2_naiv.scaledMSE;

            scaledMSE2_mle(it,in)       = results(idx).stats2_mle.scaledMSE;
            scaledMSE2_gmm3_feas(it,in) = results(idx).stats2_gmm3_feas.scaledMSE;
            scaledMSE2_gmm3_naiv(it,in) = results(idx).stats2_gmm3_naiv.scaledMSE;
            scaledMSE2_gmm2_feas(it,in) = results(idx).stats2_gmm2_feas.scaledMSE;
            scaledMSE2_gmm2_naiv(it,in) = results(idx).stats2_gmm2_naiv.scaledMSE;

            normMSE_mle(it,in)       = results(idx).normMSE_mle;
            normMSE_gmm3_feas(it,in) = results(idx).normMSE_gmm3_feas;
            normMSE_gmm3_naiv(it,in) = results(idx).normMSE_gmm3_naiv;
            normMSE_gmm2_feas(it,in) = results(idx).normMSE_gmm2_feas;
            normMSE_gmm2_naiv(it,in) = results(idx).normMSE_gmm2_naiv;

            ratio3_gmm3_feas(it,in) = results(idx).ratio3_gmm3_feas;
            ratio3_gmm3_naiv(it,in) = results(idx).ratio3_gmm3_naiv;
            ratio3_gmm2_feas(it,in) = results(idx).ratio3_gmm2_feas;
            ratio3_gmm2_naiv(it,in) = results(idx).ratio3_gmm2_naiv;

            covErr3_gmm3_feas(it,in) = results(idx).covErr3_gmm3_feas;
            covErr3_gmm3_naiv(it,in) = results(idx).covErr3_gmm3_naiv;
            covErr3_gmm2_feas(it,in) = results(idx).covErr3_gmm2_feas;
            covErr3_gmm2_naiv(it,in) = results(idx).covErr3_gmm2_naiv;

            effInfo_r3(it,in) = results(idx).effectiveInfo_r3;
            effInfo_r2(it,in) = results(idx).effectiveInfo_r2;
        end
    end

    % 1) r=3 scaling
    figure('Color','w', 'Name', 'Scaled MSE under r=3 scaling');
    tiledlayout(1, nt, 'Padding', 'compact', 'TileSpacing', 'compact');
    for it = 1:nt
        nexttile;
        semilogx(effInfo_r3(it,:), scaledMSE3_mle(it,:),       '-o', 'LineWidth',1.8, 'MarkerSize',7); hold on;
        semilogx(effInfo_r3(it,:), scaledMSE3_gmm3_feas(it,:), '-s', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), scaledMSE3_gmm3_naiv(it,:), '-d', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), scaledMSE3_gmm2_feas(it,:), '-^', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), scaledMSE3_gmm2_naiv(it,:), '-v', 'LineWidth',1.8, 'MarkerSize',7);
        grid on;
        xlabel('n t^6');
        ylabel('E || \surd{n} t^3 (\hat\theta - \theta^*) ||^2');
        title(sprintf('r=3 scaling, t = %.2f', tList(it)));
        legend({'MLE','GMM3-feas','GMM3-naive','GMM2-feas','GMM2-naive'}, 'Location','best');
    end

    % 2) r=2 scaling
    figure('Color','w', 'Name', 'Scaled MSE under r=2 scaling');
    tiledlayout(1, nt, 'Padding', 'compact', 'TileSpacing', 'compact');
    for it = 1:nt
        nexttile;
        semilogx(effInfo_r2(it,:), scaledMSE2_mle(it,:),       '-o', 'LineWidth',1.8, 'MarkerSize',7); hold on;
        semilogx(effInfo_r2(it,:), scaledMSE2_gmm3_feas(it,:), '-s', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r2(it,:), scaledMSE2_gmm3_naiv(it,:), '-d', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r2(it,:), scaledMSE2_gmm2_feas(it,:), '-^', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r2(it,:), scaledMSE2_gmm2_naiv(it,:), '-v', 'LineWidth',1.8, 'MarkerSize',7);
        grid on;
        xlabel('n t^4');
        ylabel('E || \surd{n} t^2 (\hat\theta - \theta^*) ||^2');
        title(sprintf('r=2 scaling, t = %.2f', tList(it)));
        legend({'MLE','GMM3-feas','GMM3-naive','GMM2-feas','GMM2-naive'}, 'Location','best');
    end

    % 3) Ordinary normalized MSE
    figure('Color','w', 'Name', 'Normalized ordinary MSE');
    tiledlayout(1, nt, 'Padding', 'compact', 'TileSpacing', 'compact');
    for it = 1:nt
        nexttile;
        semilogx(effInfo_r3(it,:), normMSE_mle(it,:),       '-o', 'LineWidth',1.8, 'MarkerSize',7); hold on;
        semilogx(effInfo_r3(it,:), normMSE_gmm3_feas(it,:), '-s', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), normMSE_gmm3_naiv(it,:), '-d', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), normMSE_gmm2_feas(it,:), '-^', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), normMSE_gmm2_naiv(it,:), '-v', 'LineWidth',1.8, 'MarkerSize',7);
        grid on;
        xlabel('n t^6');
        ylabel('E||\hat{\theta}-\theta^*||^2 / ||\theta^*||^2');
        title(sprintf('Normalized MSE, t = %.2f', tList(it)));
        legend({'MLE','GMM3-feas','GMM3-naive','GMM2-feas','GMM2-naive'}, 'Location','best');
    end

    % 4) Relative efficiency vs MLE under r=3 scaling
    figure('Color','w', 'Name', 'Relative efficiency proxy under r=3 scaling');
    tiledlayout(1, nt, 'Padding', 'compact', 'TileSpacing', 'compact');
    for it = 1:nt
        nexttile;
        semilogx(effInfo_r3(it,:), ratio3_gmm3_feas(it,:), '-s', 'LineWidth',1.8, 'MarkerSize',7); hold on;
        semilogx(effInfo_r3(it,:), ratio3_gmm3_naiv(it,:), '-d', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), ratio3_gmm2_feas(it,:), '-^', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), ratio3_gmm2_naiv(it,:), '-v', 'LineWidth',1.8, 'MarkerSize',7);
        yline(1, '--k');
        grid on;
        xlabel('n t^6');
        ylabel('trace(Cov) / trace(Cov_{MLE})');
        title(sprintf('Efficiency ratio, t = %.2f', tList(it)));
        legend({'GMM3-feas','GMM3-naive','GMM2-feas','GMM2-naive','1'}, 'Location','best');
    end

    % 5) Covariance gap relative to MLE under r=3 scaling
    figure('Color','w', 'Name', 'Covariance error vs MLE under r=3 scaling');
    tiledlayout(1, nt, 'Padding', 'compact', 'TileSpacing', 'compact');
    for it = 1:nt
        nexttile;
        semilogx(effInfo_r3(it,:), covErr3_gmm3_feas(it,:), '-s', 'LineWidth',1.8, 'MarkerSize',7); hold on;
        semilogx(effInfo_r3(it,:), covErr3_gmm3_naiv(it,:), '-d', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), covErr3_gmm2_feas(it,:), '-^', 'LineWidth',1.8, 'MarkerSize',7);
        semilogx(effInfo_r3(it,:), covErr3_gmm2_naiv(it,:), '-v', 'LineWidth',1.8, 'MarkerSize',7);
        grid on;
        xlabel('n t^6');
        ylabel('|| Cov - Cov_{MLE} ||_F / ||Cov_{MLE}||_F');
        title(sprintf('Covariance gap, t = %.2f', tList(it)));
        legend({'GMM3-feas','GMM3-naive','GMM2-feas','GMM2-naive'}, 'Location','best');
    end
end

% ======================================================================
% Small helper
% ======================================================================

function T = outer3(a)
    a = a(:);
    d = numel(a);
    T = zeros(d,d,d);
    for i = 1:d
        for j = 1:d
            for k = 1:d
                T(i,j,k) = a(i) * a(j) * a(k);
            end
        end
    end
end