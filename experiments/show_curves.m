function show_curves(cfg, ser, paper_perfect, paper_noisy, file)
%SHOW_CURVES  Print and plot the error rates of one detector and the paper's.
%
%   show_curves(cfg, ser, paper_perfect, paper_noisy, file)
%
%   ser             error rates with dimensions (seed, gamma, snr, tap error)
%   paper_perfect   the paper's curve with perfect CSI, from paper_fig6
%   paper_noisy     the paper's curve with noisy CSI, from paper_fig6
%   file            PNG file to write
%
%   Averages over gamma within each seed. The points are then the mean over the
%   seeds, with 95% confidence intervals.

num_snr = numel(cfg.snr_db);
num_errors = numel(cfg.tap_errors);
m = zeros(num_errors, num_snr);
half_width = m;
for c = 1:num_errors
    per_seed = reshape(mean(ser(:,:,:,c), 2), [], num_snr);
    [m(c,:), half_width(c,:)] = mean_ci95(per_seed);
end

%% Table
paper = paper_fig6();
fprintf('\nSymbol error rate (+- 95%% interval) for each tap error, and the paper\n SNR')
fprintf('   %-18s', cfg.tap_errors{:})
fprintf('   %-10s', 'perfect', 'noisy')
fprintf('\n')
for n = 1:num_snr
    fprintf('%4d', cfg.snr_db(n))
    fprintf('   %-8.3g+- %-7.1g', [m(:,n)'; half_width(:,n)'])
    at = paper.snr_db == cfg.snr_db(n);
    fprintf('   %-10.3g', paper_perfect(at), paper_noisy(at))
    fprintf('\n')
end

%% Plot
colors = [0.04, 0.33, 0.58; 0.71, 0.33, 0.04; 0.45, 0.45, 0.45];
fig = figure('Units', 'inches', 'Position', [1, 1, 5, 4], ...
    'PaperUnits', 'inches', 'PaperPosition', [0, 0, 5, 4]);
if ~isempty(which('theme'))
    theme(fig, 'light')                      % white, even in MATLAB's dark mode
end
hold on
styles = {'-', '-', '--'};
curves = [];
for c = 1:num_errors
    curve = errorbar(cfg.snr_db, m(c,:), half_width(c,:));
    set(curve, 'Color', colors(c,:), 'LineStyle', styles{c}, ...
        'LineWidth', 1.2, 'Marker', '.', 'MarkerSize', 12)
    curves = [curves, curve]; %#ok<AGROW>
end
perfect = plot(paper.snr_db, paper_perfect, 'o', 'Color', colors(1,:), ...
    'MarkerSize', 10);
noisy = plot(paper.snr_db, paper_noisy, 'ks', 'MarkerSize', 10);
set(gca, 'YScale', 'log', 'XTick', cfg.snr_db, 'FontSize', 11, 'Box', 'on')
grid on
xlim([min(cfg.snr_db) - 1, max(cfg.snr_db) + 1])
xlabel('SNR [dB]')
ylabel('Symbol error rate')
legend([curves, perfect, noisy], [strcat({'Tap error: '}, cfg.tap_errors), ...
    {'Paper, perfect CSI', 'Paper, noisy CSI'}], 'Location', 'southwest')
print(fig, file, '-dpng', '-r300')
end
