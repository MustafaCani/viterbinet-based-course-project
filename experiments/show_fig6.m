function show_fig6()
%SHOW_FIG6  Our version of Fig. 6 with all three detectors, next to the paper's.
%
%   Open this file and press Run, after exp_viterbi_curves.m, exp_sbrnn_curves.py
%   and   cfg = default_config(); cfg.training = 'own';
%         exp_viterbinet_curves(cfg, 'own')
%   Writes fig6.png to results/.
%
%   Lines: our mean over 5 seeds with 95% intervals, averaged over gamma as in the
%   paper. Open markers: values read from the paper's figure. The paper has one
%   noisy curve per detector, so it is shown with both kinds of tap error.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
v = load(fullfile(results, 'viterbi_curves.mat'));
net = load(fullfile(results, 'viterbinet_own.mat'));
cfg = v.cfg;
f = fopen(fullfile(results, 'sbrnn_curves.csv'));
rows = textscan(f, '%f %f %f %s %f', 'Delimiter', ',', 'HeaderLines', 1);
fclose(f);
[~, k] = ismember(rows{1}, cfg.seeds);
[~, n] = ismember(rows{2}, cfg.snr_db);
[~, g] = ismember(round(10*rows{3}), round(10*cfg.gammas));
[~, c] = ismember(rows{4}, cfg.tap_errors);
sbrnn = nan(size(v.ser));                    % (seed, gamma, snr, tap error)
sbrnn(sub2ind(size(sbrnn), k, g, n, c)) = rows{5};
assert(~any(isnan([sbrnn(:); net.ser(:)])), 'One of the runs is not finished.')

ser = {v.ser, net.ser, sbrnn};
paper = paper_fig6();
perfect = {paper.viterbi_perfect, paper.viterbinet_perfect, paper.sbrnn_perfect};
noisy = {paper.viterbi_noisy, paper.viterbinet_noisy, paper.sbrnn_noisy};
names = {'Viterbi', 'ViterbiNet', 'SBRNN'};
colors = [0.04, 0.33, 0.58; 0.71, 0.33, 0.04; 0.35, 0.35, 0.35];
lines = {'-', '--', ':'};
markers = {'o', 's', '^'};
titles = {'Exact taps', 'Additive tap errors', 'Scaled tap errors'};

fig = figure('Units', 'inches', 'Position', [1, 1, 7.2, 3.4], ...
    'PaperUnits', 'inches', 'PaperPosition', [0, 0, 7.2, 3.4]);
if ~isempty(which('theme'))
    theme(fig, 'light')                      % white, even in MATLAB's dark mode
end
for c = 1:3
    subplot('Position', [0.09 + (c-1)*0.305, 0.15, 0.29, 0.75])
    hold on
    curves = [];
    for d = 1:3
        [m, half_width] = mean_ci95(reshape(mean(ser{d}(:,:,:,c), 2), [], ...
            numel(cfg.snr_db)));
        curve = errorbar(cfg.snr_db, m, half_width);
        set(curve, 'Color', colors(d,:), 'LineStyle', lines{d}, 'LineWidth', 1.3)
        curves = [curves, curve]; %#ok<AGROW>
        if c == 1, points = perfect{d}; else, points = noisy{d}; end
        plot(paper.snr_db, points, markers{d}, 'Color', colors(d,:), 'MarkerSize', 6)
    end
    set(gca, 'YScale', 'log', 'XTick', cfg.snr_db(1:2:end), 'FontSize', 9, ...
        'Box', 'on', 'YGrid', 'on', 'YMinorGrid', 'off')
    xlim([-7, 11])
    ylim([3e-4, 0.6])
    title(titles{c}, 'FontWeight', 'normal', 'FontSize', 10)
    if c == 1, ylabel('Symbol error rate'), else, set(gca, 'YTickLabel', {}), end
    if c == 2, xlabel('SNR [dB]'), end
    if c == 2                                % the panel with room for the legend
        for d = 1:3                          % entries for the paper's points
            curves = [curves, plot(nan, nan, markers{d}, 'Color', colors(d,:), ...
                'MarkerSize', 6)]; %#ok<AGROW>
        end
        legend(curves, [names, strcat(names, ', paper')], 'Location', ...
            'southwest', 'FontSize', 8)
    end
end
print(fig, fullfile(results, 'fig6.png'), '-dpng', '-r300')
end
