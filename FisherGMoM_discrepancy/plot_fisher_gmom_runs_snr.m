function plot_fisher_gmom_runs_snr(varargin)
%PLOT_FISHER_GMOM_RUNS_SNR
% on common SNR-based plots.
%
% Usage:
%   plot_fisher_gmom_runs_snr(out3, out4, out5)

    if nargin < 1
        error('Provide at least one output struct.');
    end

    figure('Name', 'Fisher-GMM scaling vs SNR'); hold on;
    grid on;

    legends = cell(1, nargin);

    for k = 1:nargin
        out = varargin{k};
        snr = out.results(:,2);
        diffv = out.results(:,5);

        loglog(snr, diffv, 'o-', 'LineWidth', 1.5, 'MarkerSize', 8);
        legends{k} = sprintf('L = %d', out.L);
    end

    xlabel('SNR = (\beta / \sigma)^2');
    ylabel('||I_{obs} - I_{GMM}||_{op}');
    title('Fisher--GMM discrepancy vs SNR');
    legend(legends, 'Location', 'best');

    figure('Name', 'Normalized Fisher-GMM discrepancy vs SNR'); hold on;
    grid on;

    legends = cell(1, nargin);

    for k = 1:nargin
        out = varargin{k};
        snr = out.results(:,2);
        diffv = out.results(:,5);
        ref_power_snr = out.L + 1;
        normdiff = diffv ./ (snr .^ ref_power_snr);

        plot(snr, normdiff, 'o-', 'LineWidth', 1.5, 'MarkerSize', 8);
        legends{k} = sprintf('L = %d', out.L);
    end

    xlabel('SNR = (\beta / \sigma)^2');
    ylabel('||I_{obs} - I_{GMM}||_{op} / SNR^{L+1}');
    title('Normalized Fisher--GMM discrepancy vs SNR');
    legend(legends, 'Location', 'best');
end