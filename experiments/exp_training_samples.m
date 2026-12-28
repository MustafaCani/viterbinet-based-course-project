function exp_training_samples(cfg)
%EXP_TRAINING_SAMPLES  Ablation: why does too long a memory hurt ViterbiNet?
%
%   Open this file and press Run. With 5,000 training samples, ViterbiNet gets
%   worse when it assumes more than the true 4 taps. Every extra tap doubles the
%   windows that share these samples. If that is the reason, more samples must
%   help. Three ways of training are compared at 8 dB:
%
%     1   5,000 samples, 100 epochs    as in all other experiments
%     2  20,000 samples,  25 epochs    more samples, the same number of updates
%     3  20,000 samples, 100 epochs    more samples and 4 times the updates
%
%   The 5,000 samples are part of the 20,000, both come from the same 10 noisy
%   channels, and all three start from the same random weights.
%
%   Writes training_samples.mat and training_samples.png to results/. The results
%   are saved after every 4 seeds, so you can stop and start again.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
file = fullfile(results, 'training_samples');
if nargin == 0
    cfg = default_config();
    cfg.training = 'own';
    cfg.seeds = 1:20;
    cfg.max_attempts = 20;
    cfg.snr_db = 8;
    cfg.gammas = [0.5, 2];
    cfg.tap_errors = {'none', 'additive'};
    cfg.memory_assumed = 4:8;
    cfg.num_train = [5000, 20000, 20000];
    cfg.max_epochs = [100, 25, 100];
end

%% Continue an unfinished run, or start a new one
grid = [numel(cfg.num_train), numel(cfg.memory_assumed), numel(cfg.gammas), ...
    numel(cfg.tap_errors)];
if exist([file '.mat'], 'file')
    r = load([file '.mat']);
    assert(isequal(r.cfg, cfg), 'training_samples.mat was made with other settings.')
else
    r.cfg = cfg;
    r.ser = nan([numel(cfg.seeds), grid]);   % (seed, training, length, gamma, error)
    r.attempts = r.ser;
    r.learned = r.ser;
end

%% Train and test the networks
if ~isempty(which('gcp')), gcp; end          % so that its start is not timed
missing = find(isnan(r.ser(:,1)))';
while ~isempty(missing)
    start = tic;
    block = missing(1:min(4, end));
    all_jobs = [numel(block), grid];
    out = zeros(prod(all_jobs), 3);
    parfor job = 1:prod(all_jobs)
        [k, t, a, g, c] = ind2sub(all_jobs, job);
        out(job,:) = run_network(cfg, cfg.seeds(block(k)), t, a, g, c);
    end
    r.ser(block,:,:,:,:) = reshape(out(:,1), all_jobs);
    r.attempts(block,:,:,:,:) = reshape(out(:,2), all_jobs);
    r.learned(block,:,:,:,:) = reshape(out(:,3), all_jobs);
    save([file '.mat'], '-struct', 'r')
    missing = find(isnan(r.ser(:,1)))';
    fprintf('%d of %d seeds, about %.0f min left\n', numel(cfg.seeds) - ...
        numel(missing), numel(cfg.seeds), numel(missing)/numel(block)*toc(start)/60)
end
fprintf('%d of %d networks were trained again, %d never learned\n', ...
    nnz(r.attempts > 1), numel(r.attempts), nnz(r.learned == 0))

show_results(r, [file '.png'])
end


function out = run_network(cfg, seed, t, a, g, c)
% Train and test one network. Returns its error rate with Algorithm 1, how often
% it was trained, and whether it learned anything.
L = cfg.memory_assumed(a);
longest = max(cfg.memory_assumed);
h = exp(-cfg.gammas(g) * (0:cfg.memory_true-1));

% The random numbers do not depend on the training, the length or the tap error.
rng(1e6*seed + 5e5 + round(10*cfg.gammas(g)), 'twister');
largest = max(cfg.num_train) / cfg.num_subsets;
used = cfg.num_train(t) / cfg.num_subsets;
y_train = [];
w_train = [];
for b = 1:cfg.num_subsets
    e = sqrt(cfg.tap_error_var) * randn(size(h));
    s = 2*randi([0, 1], largest + longest - 1, 1) - 1;
    y = simulate_isi(s, noisy_taps(h, e, cfg.tap_errors{c}), cfg.snr_db);
    w = window_numbers(s, L);
    y_train = [y_train; y(longest-1+(1:used))]; %#ok<AGROW>
    w_train = [w_train; w(longest-1+(1:used))]; %#ok<AGROW>
end
s = 2*randi([0, 1], cfg.num_test, 1) - 1;
y = simulate_isi(s, h, cfg.snr_db);

cfg.memory_assumed = L;
cfg.max_epochs = cfg.max_epochs(t);
for attempt = 1:cfg.max_attempts
    net = train_viterbinet_own(y_train, w_train, cfg);
    costs = network_costs(y, net);
    learned = max(max(costs) - min(costs)) > 1e-3;   % output depends on the sample
    if learned
        break
    end
end
out = [mean(viterbi_detect(costs, 'fixed_delay') ~= s), attempt, learned];
end


function show_results(r, file)
% Table and figure of the error rate against the assumed length
cfg = r.cfg;
lengths = cfg.memory_assumed;
titles = struct('none', 'exact taps', 'additive', 'additive tap errors', ...
    'scaled', 'scaled tap errors');
colors = [0.71, 0.33, 0.04; 0.04, 0.33, 0.58; 0.45, 0.45, 0.45];
markers = {'s', 'o', '^'};
names = cell(1, numel(cfg.num_train));
for t = 1:numel(names)
    names{t} = sprintf('%d samples, %d epochs', cfg.num_train(t), cfg.max_epochs(t));
end
rows = numel(cfg.tap_errors);
columns = numel(cfg.gammas);
height = 0.4 + 2.4*rows;
fig = figure('Units', 'inches', 'Position', [1, 1, 7.2, height], ...
    'PaperUnits', 'inches', 'PaperPosition', [0, 0, 7.2, height]);
if ~isempty(which('theme'))
    theme(fig, 'light')                      % white, even in MATLAB's dark mode
end
for g = 1:columns
    for c = 1:rows
        x = r.ser(:,:,:,g,c);
        fprintf('\ngamma %.1f, %d dB, %s: SER +- 95%% interval\n', cfg.gammas(g), ...
            cfg.snr_db, titles.(cfg.tap_errors{c}))
        fprintf('length')
        fprintf('   %-26s', names{:})
        fprintf('\n')
        subplot('Position', [0.1 + (g-1)*0.9/columns, (0.55 + (rows-c)*2.4)/height, ...
            0.9/columns - 0.07, 1.9/height])
        hold on
        m = zeros(numel(names), numel(lengths));
        half_width = m;
        curves = [];
        for t = 1:numel(names)
            [m(t,:), half_width(t,:)] = mean_ci95(reshape(x(:,t,:), [], numel(lengths)));
            curve = errorbar(lengths, m(t,:), half_width(t,:));
            set(curve, 'Color', colors(t,:), 'LineStyle', '-', 'LineWidth', 1.2, ...
                'Marker', markers{t}, 'MarkerSize', 6)
            curves = [curves, curve]; %#ok<AGROW>
        end
        for a = 1:numel(lengths)
            fprintf('%6d', lengths(a))
            fprintf('   %-8.3g+- %-15.1g', [m(:,a)'; half_width(:,a)'])
            fprintf('\n')
        end
        % How much of the loss from the true to the longest length is left?
        loss = m(:,end) - m(:,1);
        fprintf('Loss from length %d to %d, in %% of the first training:', ...
            lengths(1), lengths(end))
        fprintf(' %.0f', 100*loss/loss(1))
        fprintf('\n')
        set(gca, 'YScale', 'log', 'XTick', lengths, 'FontSize', 9, 'Box', 'on', ...
            'YGrid', 'on', 'YMinorGrid', 'off')
        xlim([min(lengths) - 0.3, max(lengths) + 0.3])
        ylim([0.6*min(m(:)), 2.5*max(m(:))])
        title(sprintf('\\gamma = %g, %s', cfg.gammas(g), titles.(cfg.tap_errors{c})), ...
            'FontWeight', 'normal', 'FontSize', 10)
        if c == rows, xlabel('Assumed memory length (true length: 4)'), end
        if g == 1, ylabel('Symbol error rate'), end
        if g == 1 && c == 1
            legend(curves, names, 'Location', 'northwest', 'FontSize', 8)
        end
    end
end
print(fig, file, '-dpng', '-r300')
end
