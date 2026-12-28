function exp_training_functions()
%EXP_TRAINING_FUNCTIONS  Compare our own training function with the toolbox.
%
%   Open this file and press Run, after exp_viterbinet_curves has finished.
%
%   1. Trains every network of Fig. 6 again, now with train_viterbinet_own.
%      Writes viterbinet_own.mat and viterbinet_own.png to results/.
%   2. Measures the training time of both on this computer, one network at a
%      time. Leave the computer alone during this part.
%   3. Compares the error rates seed by seed. That is fair because both
%      functions get the same training and test samples.
%   Writes training_functions.mat to results/.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
cfg = default_config();
num_seeds = numel(cfg.seeds);
num_snr = numel(cfg.snr_db);
num_errors = numel(cfg.tap_errors);

%% 1. All networks with our own function
toolbox = load(fullfile(results, 'viterbinet_default.mat'));
assert(~any(isnan(toolbox.ser(:))), 'First let exp_viterbinet_curves finish.')
cfg.training = 'own';
exp_viterbinet_curves(cfg, 'own')
own = load(fullfile(results, 'viterbinet_own.mat'));

%% 2. Training time for one network per seed (8 dB, gamma 0.5)
fprintf('\nMeasuring the training time (a few minutes)\n')
short = cfg;
short.max_epochs = 1;
functions = {@train_viterbinet, @train_viterbinet_own};
seconds = zeros(num_seeds, 2);
for k = 1:num_seeds
    rng(cfg.seeds(k), 'twister');
    s = 2*randi([0, 1], cfg.num_train + cfg.memory_assumed - 1, 1) - 1;
    y = simulate_isi(s, exp(-0.5*(0:cfg.memory_true-1)), 8);
    w = window_numbers(s, cfg.memory_assumed);
    for j = 1:2
        train = functions{j};
        train(y, w, short);                  % loads the code before timing
        start = tic;
        train(y, w, cfg);
        seconds(k,j) = toc(start);
    end
end
[m, half_width] = mean_ci95(seconds);
fprintf('Toolbox:      %6.2f +- %.2f s per network\n', m(1), half_width(1))
fprintf('Own function: %6.2f +- %.2f s per network, %.0f times faster\n', ...
    m(2), half_width(2), m(1)/m(2))

%% 3. Error rates, averaged over gamma, as a change in percent per seed
ser_toolbox = reshape(mean(toolbox.ser, 2), num_seeds, num_snr, num_errors);
ser_own = reshape(mean(own.ser, 2), num_seeds, num_snr, num_errors);
change = 100 * (ser_own ./ ser_toolbox - 1);
fprintf('\nError rate with our own function, compared with the toolbox\n SNR')
fprintf('   %-18s', cfg.tap_errors{:})
fprintf('\n')
[m, half_width] = mean_ci95(reshape(change, num_seeds, []));
m = reshape(m, num_snr, num_errors);
half_width = reshape(half_width, num_snr, num_errors);
for n = 1:num_snr
    fprintf('%4d', cfg.snr_db(n))
    fprintf('   %+5.1f +- %4.1f %%   ', [m(n,:); half_width(n,:)])
    fprintf('\n')
end
save(fullfile(results, 'training_functions.mat'), 'cfg', 'seconds', 'change')
end
