function show_mismatch_snr(gammas, shown_lengths, tap_errors)
%SHOW_MISMATCH_SNR  The wrong memory length study against the SNR.
%
%   show_mismatch_snr()        gamma 0.5 and 2, assumed lengths 2, 4 and 8, exact
%                              taps and additive errors
%   show_mismatch_snr(gammas, shown_lengths, tap_errors)
%                              for example ([0.5 2], [1 4 6], {'scaled'})
%
%   Reads the files of exp_memory_mismatch.m and writes mismatch_snr.png to
%   results/. Error rates with Algorithm 1, mean over the seeds with 95% intervals.
%   An SNR is shown once all its seeds are finished.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
if nargin < 1, gammas = [0.5, 2]; end
if nargin < 2, shown_lengths = [2, 4, 8]; end
if nargin < 3, tap_errors = {'none', 'additive'}; end
titles = struct('none', 'exact taps', 'additive', 'additive tap errors', ...
    'scaled', 'scaled tap errors');
detectors = {'viterbi', 'viterbinet'};
names = {'Viterbi', 'ViterbiNet'};
colors = [0.04, 0.33, 0.58; 0.71, 0.33, 0.04];
lines = {'--', '-', ':'};                    % one per length
markers = {'o', 's', '^'};

rows = numel(tap_errors);
columns = numel(gammas);
height = 0.4 + 2.4*rows;
fig = figure('Units', 'inches', 'Position', [1, 1, 7.2, height], ...
    'PaperUnits', 'inches', 'PaperPosition', [0, 0, 7.2, height]);
if ~isempty(which('theme'))
    theme(fig, 'light')                      % white, even in MATLAB's dark mode
end
panels = cell(rows, columns);
limits = [inf, 0];
for g = 1:columns
    r = load(fullfile(results, sprintf('memory_length_g%02d.mat', round(10*gammas(g)))));
    finished = find(~any(isnan(reshape(r.attempts(:,1,:,1), [], numel(r.cfg.snr_db))), 1));
    snr_db = r.cfg.snr_db(finished);
    for p = 1:rows
        c = find(strcmp(r.cfg.tap_errors, tap_errors{p}));
        fprintf('\ngamma %.1f, %s: SER +- 95%% interval\n', gammas(g), ...
            titles.(tap_errors{p}))
        fprintf('                      ')
        fprintf('%4d dB               ', snr_db)
        fprintf('\n')
        panels{p,g} = subplot('Position', [0.1 + (g-1)*0.9/columns, ...
            (0.55 + (rows-p)*2.4)/height, 0.9/columns - 0.07, 1.9/height]);
        hold on
        curves = [];
        entries = {};
        for d = 1:2
            for j = 1:numel(shown_lengths)
                a = find(r.cfg.memory_assumed == shown_lengths(j));
                x = r.(detectors{d})(:,a,finished,c,1);
                [m, half_width] = mean_ci95(reshape(x, [], numel(finished)));
                curve = errorbar(snr_db, m, half_width);
                set(curve, 'Color', colors(d,:), 'LineStyle', lines{j}, ...
                    'LineWidth', 1.2, 'Marker', markers{j}, 'MarkerSize', 5)
                curves = [curves, curve]; %#ok<AGROW>
                entries{end+1} = sprintf('%s, length %d', names{d}, shown_lengths(j)); %#ok<AGROW>
                fprintf('%-22s', entries{end})
                fprintf('%-8.3g+- %-11.1g', [m; half_width])
                fprintf('\n')
                limits = [min([limits(1), m]), max([limits(2), m])];
            end
        end
        set(gca, 'YScale', 'log', 'XTick', snr_db, 'FontSize', 9, 'Box', 'on', ...
            'YGrid', 'on', 'YMinorGrid', 'off')
        xlim([min(snr_db) - 0.5, max(snr_db) + 0.5])
        title(sprintf('\\gamma = %g, %s', gammas(g), titles.(tap_errors{p})), ...
            'FontWeight', 'normal', 'FontSize', 10)
        if p == rows, xlabel('SNR [dB]'), end
        if g == 1, ylabel('Symbol error rate'), end
        if g == 1 && p == rows               % the panel with the most room
            legend(curves, entries, 'Location', 'southwest', 'FontSize', 8)
        end
    end
end
for p = 1:numel(panels)
    set(panels{p}, 'YLim', limits .* [0.6, 1.6])     % the same axis everywhere
end
print(fig, fullfile(results, 'mismatch_snr.png'), '-dpng', '-r300')
end
