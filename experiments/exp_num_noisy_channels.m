function exp_num_noisy_channels()
%EXP_NUM_NOISY_CHANNELS  Why the noisy-CSI curve uses 50 noisy channels.
%
%   Open this file and press Run. With noisy CSI, the error rate depends on
%   which wrong taps the receiver happens to get. This script repeats the
%   10 dB point of the curve 40 times with K noisy channels per gamma, for
%   several K, and shows how much the repetitions differ.
%   Writes num_noisy_channels.mat and num_noisy_channels.png to results/.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
if ~exist(results, 'dir'), mkdir(results), end
cfg = default_config();
cfg.snr_db = 10;                             % where the repetitions differ most
counts = [1, 2, 5, 10, 20, 50, 100];         % the values of K to compare
num_runs = 40;                               % enough for 8 five-seed experiments

%% Simulate the noisy channels
% ser(channel, gamma, run)
ser = zeros(max(counts), numel(cfg.gammas), num_runs);
start = tic;
for r = 1:num_runs
    ser(:,:,r) = run_channels(cfg, max(counts), r);
    if mod(r, 10) == 0
        fprintf('run %d of %d: %.0f s\n', r, num_runs, toc(start))
    end
end

%% One point of the curve per run and K: average the run's first K channels
points = zeros(num_runs, numel(counts));
for i = 1:numel(counts)
    points(:,i) = squeeze(mean(mean(ser(1:counts(i),:,:), 1), 2));
end
save(fullfile(results, 'num_noisy_channels.mat'), 'ser', 'points', 'counts', 'cfg')

% The error bar that five seeds would give, averaged over 8 such experiments
fprintf('\n   K   lowest run  highest run  95%% error bar, 5 seeds\n')
for i = 1:numel(counts)
    [m, half_width] = mean_ci95(reshape(points(:,i), numel(cfg.seeds), []));
    fprintf('%4d   %-10.3g  %-11.3g  +-%.0f%%\n', counts(i), ...
        min(points(:,i)), max(points(:,i)), 100*mean(half_width)/mean(m))
end

%% Plot
grey = [0.55, 0.55, 0.55];
brown = [0.71, 0.33, 0.04];
paper = paper_fig6();
chosen = counts == cfg.num_noisy;
fig = figure('Units', 'inches', 'Position', [1, 1, 5, 4], ...
    'PaperUnits', 'inches', 'PaperPosition', [0, 0, 5, 4]);
if ~isempty(which('theme'))
    theme(fig, 'light')                      % white, even in MATLAB's dark mode
end
hold on
runs = plot(repmat(counts, num_runs, 1), points, 'o', 'Color', grey, ...
    'MarkerSize', 4);
ours = plot(repmat(counts(chosen), num_runs, 1), points(:,chosen), 'o', ...
    'Color', brown, 'MarkerSize', 4, 'LineWidth', 1);
theirs = plot([0.7, 150], [1, 1]*paper.viterbi_noisy(paper.snr_db == cfg.snr_db), ...
    'k--', 'LineWidth', 1);
set(gca, 'XScale', 'log', 'XTick', counts, 'FontSize', 11, 'Box', 'on', ...
    'XTickLabel', arrayfun(@num2str, counts, 'UniformOutput', false))
xlim([0.7, 150])
grid on
xlabel('Noisy channels per \gamma')
ylabel(sprintf('Symbol error rate at %d dB', cfg.snr_db))
legend([runs(1), ours, theirs], 'One run', ...
    sprintf('Our choice (%d)', cfg.num_noisy), 'Paper', 'Location', 'northeast')
print(fig, fullfile(results, 'num_noisy_channels.png'), '-dpng', '-r300')
end


function ser = run_channels(cfg, num_channels, seed)
% Error rate with each of num_channels noisy channels, for every gamma.
rng(seed, 'twister');
block_length = cfg.num_test / cfg.num_noisy;     % as in exp_viterbi_curves
ser = zeros(num_channels, numel(cfg.gammas));
for g = 1:numel(cfg.gammas)
    h = exp(-cfg.gammas(g) * (0:cfg.memory_true-1));
    for b = 1:num_channels
        s = 2*randi([0, 1], block_length, 1) - 1;
        y = simulate_isi(s, h, cfg.snr_db);
        e = sqrt(cfg.tap_error_var) * randn(size(h));
        costs = gaussian_costs(y, noisy_taps(h, e, 'additive'), cfg.snr_db);
        ser(b,g) = mean(viterbi_detect(costs, cfg.decision_rule) ~= s);
    end
end
end
