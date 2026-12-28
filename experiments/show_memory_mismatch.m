function show_memory_mismatch(gammas, snr_db, tap_errors)
%SHOW_MEMORY_MISMATCH  Table and figure of the wrong memory length study.
%
%   show_memory_mismatch()                 gamma 0.5 and 2, 8 dB, exact taps and
%                                          additive errors
%   show_memory_mismatch(gammas, snr_db, tap_errors)
%                                          for example ([0.5 2], 10, {'scaled'})
%
%   Reads the files of exp_memory_mismatch.m and exp_sbrnn_curves.py. Writes
%   memory_mismatch_<snr>dB.png to results/. Only finished seeds are used.
%
%   One panel for every gamma and tap error: error rate with Algorithm 1 against
%   the assumed length, as mean over the seeds with 95% intervals. SBRNN does not
%   use the length, so it is a flat line with its interval as a band.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
if nargin < 1, gammas = [0.5, 2]; end
if nargin < 2, snr_db = 8; end
if nargin < 3, tap_errors = {'none', 'additive'}; end
titles = struct('none', 'exact taps', 'additive', 'additive tap errors', ...
    'scaled', 'scaled tap errors');

f = fopen(fullfile(results, 'sbrnn_curves.csv'));
sbrnn = textscan(f, '%f %f %f %s %f', 'Delimiter', ',', 'HeaderLines', 1);
fclose(f);

rows = numel(tap_errors);
columns = numel(gammas);
fig = figure('Units', 'inches', 'Position', [1, 1, 7.2, 0.4 + 2.4*rows], ...
    'PaperUnits', 'inches', 'PaperPosition', [0, 0, 7.2, 0.4 + 2.4*rows]);
if ~isempty(which('theme'))
    theme(fig, 'light')                      % white, even in MATLAB's dark mode
end
blue = [0.04, 0.33, 0.58];
orange = [0.71, 0.33, 0.04];
gray = [0.45, 0.45, 0.45];
styles = { ...
    {'Color', blue, 'LineStyle', '-', 'LineWidth', 1.2, 'Marker', '.', 'MarkerSize', 13}, ...
    {'Color', blue, 'LineStyle', '--', 'LineWidth', 1.2, 'Marker', 'o', 'MarkerSize', 5}, ...
    {'Color', orange, 'LineStyle', '-', 'LineWidth', 1.2, 'Marker', 's', 'MarkerSize', 7}, ...
    {'Color', gray, 'LineStyle', ':', 'LineWidth', 1.5}};
names = {'Viterbi', 'Viterbi, errors on added taps too', 'ViterbiNet', 'SBRNN'};
panels = cell(rows, columns);
limits = [inf, 0];

for g = 1:columns
    r = load(fullfile(results, sprintf('memory_length_g%02d.mat', round(10*gammas(g)))));
    lengths = r.cfg.memory_assumed;
    n = find(r.cfg.snr_db == snr_db);
    done = ~isnan(r.attempts(:,1,n,1));
    for p = 1:rows
        c = find(strcmp(r.cfg.tap_errors, tap_errors{p}));
        [viterbi, viterbi_ci] = mean_ci95(r.viterbi(done,:,n,c,1));
        [extra, extra_ci] = mean_ci95(r.viterbi_extra(done,:,n,c,1));
        [net, net_ci] = mean_ci95(r.viterbinet(done,:,n,c,1));
        same = round(10*sbrnn{3}) == round(10*gammas(g)) & sbrnn{2} == snr_db & ...
            strcmp(sbrnn{4}, tap_errors{p});
        [flat, flat_ci] = mean_ci95(sbrnn{5}(same));

        %% Table
        fprintf('\ngamma %.1f, %d dB, %s, %d seeds (SBRNN: %d)\n', gammas(g), ...
            snr_db, titles.(tap_errors{p}), nnz(done), nnz(same))
        fprintf('length   Viterbi             Viterbi, errors     ViterbiNet\n')
        fprintf('                             on added taps too\n')
        for a = 1:numel(lengths)
            fprintf('%6d', lengths(a))
            fprintf('   %-7.3g+- %-7.1g', [viterbi(a), extra(a), net(a); ...
                viterbi_ci(a), extra_ci(a), net_ci(a)])
            fprintf('\n')
        end
        fprintf(' SBRNN   %-7.3g+- %-7.1g\n', flat, flat_ci)

        %% Panel
        panels{p,g} = subplot('Position', [0.1 + (g-1)*0.9/columns, ...
            (0.55 + (rows-p)*2.4)/(0.4 + 2.4*rows), 0.9/columns - 0.07, ...
            1.9/(0.4 + 2.4*rows)]);
        hold on
        x = [0.6, 8.4];
        patch(x([1 2 2 1]), flat + flat_ci*[-1 -1 1 1], 0.88*[1 1 1], ...
            'EdgeColor', 'none')
        plot(x, [flat, flat], styles{4}{:})
        added = lengths >= r.cfg.memory_true;
        if strcmp(tap_errors{p}, 'additive')     % otherwise the same as Viterbi
            set(errorbar(lengths(added), extra(added), extra_ci(added)), styles{2}{:})
        end
        set(errorbar(lengths, viterbi, viterbi_ci), styles{1}{:})
        set(errorbar(lengths, net, net_ci), styles{3}{:})
        set(gca, 'YScale', 'log', 'XTick', lengths, 'FontSize', 9, 'Box', 'on', ...
            'YGrid', 'on', 'YMinorGrid', 'off', 'Layer', 'top')
        xlim(x)
        title(sprintf('\\gamma = %g, %s', gammas(g), titles.(tap_errors{p})), ...
            'FontWeight', 'normal', 'FontSize', 10)
        if p == rows, xlabel('Assumed memory length (true length: 4)'), end
        if g == 1, ylabel('Symbol error rate'), end
        low = [viterbi - viterbi_ci, net - net_ci, flat - flat_ci];
        high = [viterbi + viterbi_ci, extra + extra_ci, net + net_ci];
        limits = [min(limits(1), min(low)), max(limits(2), max(high))];
    end
end

%% The same vertical axis in all panels, and one legend, in the last panel on top
for p = 1:numel(panels)
    set(panels{p}, 'YLim', limits .* [0.8, 1.25])
end
axes(panels{1,columns})
entries = [];
shown = find([true, any(strcmp(tap_errors, 'additive')), true, true]);
for k = shown
    entries = [entries, plot(nan, nan, styles{k}{:})]; %#ok<AGROW>
end
legend(entries, names(shown), 'Location', 'northeast', 'FontSize', 8)
print(fig, fullfile(results, sprintf('memory_mismatch_%ddB.png', snr_db)), ...
    '-dpng', '-r300')
end
