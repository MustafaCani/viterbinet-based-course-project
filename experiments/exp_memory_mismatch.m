function exp_memory_mismatch(gammas, cfg)
%EXP_MEMORY_MISMATCH  Extension: receivers that assume a wrong memory length.
%
%   exp_memory_mismatch()              gamma 0.5 and 2
%   exp_memory_mismatch(1)             another gamma, or several: [0.1 1]
%   exp_memory_mismatch(gammas, cfg)   with other settings
%
%   The channel always has 4 taps. The receivers assume 1 to 8.
%     Viterbi      too short: the last taps are left out.
%                  too long: taps that are zero are added.
%     ViterbiNet   is trained on samples of the real channel, but with the
%                  windows of the assumed length.
%
%   The SNRs from 4 dB up come first, for all gammas. The lower ones follow. They
%   take much longer, because long memories then often need many attempts, and
%   they show less, so you can stop the script there or leave it for the night.
%
%   Every gamma has its own file in results/, for example memory_length_g05.mat,
%   which is saved after every seed. You can stop the script with Ctrl+C.
%   Started again, it continues, and it leaves finished parts alone.
%
%   What is saved, each with the dimensions (seed, length, snr, tap error, rule),
%   where rule 1 is Algorithm 1 and rule 2 is the full traceback:
%     viterbinet      error rates of ViterbiNet
%     viterbi         error rates of Viterbi, where added taps are exactly zero
%     viterbi_extra   the same, but added taps also get an additive error, as if
%                     the receiver had estimated them like the others
%     viterbinet_first   ViterbiNet, with the first attempt of every network
%     attempts        how often each network was trained (without rule)
%     learned         0 if a network learned nothing in any attempt (without rule)
%
%   Networks that learn nothing are trained again, as in exp_viterbinet_curves.
%   This happens more often for long memories, so up to 20 attempts are allowed.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
if ~exist(results, 'dir'), mkdir(results), end
if nargin < 1
    gammas = [0.5, 2];
end
if nargin < 2
    cfg = default_config();
    cfg.training = 'own';
    cfg.seeds = 1:20;                        % one gamma is noisier than a mean
    cfg.max_attempts = 20;
end
cfg.memory_assumed = 1:8;

high = find(cfg.snr_db >= 4);
low = find(cfg.snr_db < 4);
for part = {high, low}
    start = tic;
    for gamma = gammas
        r = run_gamma(cfg, gamma, part{1}, fullfile(results, ...
            sprintf('memory_length_g%02d.mat', round(10*gamma))));
        if isequal(part{1}, high)
            show_table(r, 8)
        end
    end
    fprintf('\nFinished %s dB in %.0f min\n', ...
        strjoin(arrayfun(@num2str, cfg.snr_db(part{1}), 'UniformOutput', false), ', '), ...
        toc(start)/60)
end
end


function r = run_gamma(cfg, gamma, snrs, file)
% All seeds of one gamma, for the SNRs with the numbers snrs in cfg.snr_db. Loads
% what is already done.
cfg.gammas = gamma;
lengths = cfg.memory_assumed;
grid = [numel(lengths), numel(cfg.snr_db), numel(cfg.tap_errors)];
if exist(file, 'file')
    r = load(file);
    assert(isequal(r.cfg, cfg), '%s was made with other settings.', file)
else
    r.cfg = cfg;
    r.viterbinet = nan([numel(cfg.seeds), grid, 2]);
    r.viterbi = r.viterbinet;
    r.viterbi_extra = r.viterbinet;
    r.viterbinet_first = r.viterbinet;
    r.attempts = nan([numel(cfg.seeds), grid]);
    r.learned = r.attempts;
end
if ~isempty(which('gcp')), gcp; end          % so that its start is not timed

fprintf('\ngamma %.1f, %d to %d dB\n', gamma, cfg.snr_db(snrs([1, end])))
part = [numel(lengths), numel(snrs), numel(cfg.tap_errors)];
for k = find(isnan(r.attempts(:,1,snrs(1))))'
    start = tic;
    out = zeros(prod(part), 10);
    parfor job = 1:prod(part)
        [a, n, c] = ind2sub(part, job);
        out(job,:) = run_job(cfg, cfg.seeds(k), gamma, lengths(a), snrs(n), c);
    end
    r.viterbinet(k,:,snrs,:,:) = reshape(out(:,1:2), [part, 2]);
    r.viterbi(k,:,snrs,:,:) = reshape(out(:,3:4), [part, 2]);
    r.viterbi_extra(k,:,snrs,:,:) = reshape(out(:,5:6), [part, 2]);
    r.viterbinet_first(k,:,snrs,:,:) = reshape(out(:,7:8), [part, 2]);
    r.attempts(k,:,snrs,:) = reshape(out(:,9), part);
    r.learned(k,:,snrs,:) = reshape(out(:,10), part);
    save(file, '-struct', 'r')
    left = nnz(isnan(r.attempts(:,1,snrs(1))));
    fprintf('seed %d: %.0f s, about %.0f min left for these SNRs\n', ...
        cfg.seeds(k), toc(start), left*toc(start)/60)
end
a = reshape(permute(r.attempts(:,:,snrs,:), [2, 1, 3, 4]), numel(lengths), []);
l = reshape(permute(r.learned(:,:,snrs,:), [2, 1, 3, 4]), numel(lengths), []);
again = sum(a > 1, 2);
never = sum(l == 0, 2);
fprintf('Networks per length: %d. Learned nothing at first, and in no attempt:\n', ...
    size(a, 2))
fprintf('   length %d: %4d, %d\n', [lengths; again'; never'])
end


function out = run_job(cfg, seed, gamma, L, n, c)
% Both receivers for one seed, assumed length L, SNR and tap error.
true_length = cfg.memory_true;
longest = max(cfg.memory_assumed);
snr_db = cfg.snr_db(n);
error_type = cfg.tap_errors{c};
h = exp(-gamma * (0:true_length-1));

%% Data. The random numbers do not depend on L or on the tap error, so that all
% lengths are compared on the same samples with the same tap errors.
rng(1e6*seed + 1e3*n + round(10*gamma), 'twister');
subset_length = cfg.num_train / cfg.num_subsets;
y_train = [];
w_train = [];
for b = 1:cfg.num_subsets
    e = sqrt(cfg.tap_error_var) * randn(size(h));
    s = 2*randi([0, 1], subset_length + longest - 1, 1) - 1;
    y = simulate_isi(s, noisy_taps(h, e, error_type), snr_db);
    w = window_numbers(s, L);
    y_train = [y_train; y(longest:end)]; %#ok<AGROW>
    w_train = [w_train; w(longest:end)]; %#ok<AGROW>
end
s = 2*randi([0, 1], cfg.num_test, 1) - 1;
y = simulate_isi(s, h, snr_db);
e = sqrt(cfg.tap_error_var) * randn(cfg.num_noisy, longest);

%% ViterbiNet
cfg.memory_assumed = L;
for attempt = 1:cfg.max_attempts
    net = train_viterbinet_own(y_train, w_train, cfg);
    costs = network_costs(y, net);
    learned = max(max(costs) - min(costs)) > 1e-3;   % output depends on the sample
    if attempt == 1
        first = error_rates(costs, s);
    end
    if learned
        break
    end
end
network = error_rates(costs, s);

%% Viterbi, with new tap errors for every block
padded = [h, zeros(1, longest - true_length)];
known = (1:longest) <= true_length;
block_length = cfg.num_test / cfg.num_noisy;
viterbi = [0, 0];
extra = [0, 0];
for b = 1:cfg.num_noisy
    k = (b-1)*block_length + (1:block_length);
    taps = noisy_taps(padded, e(b,:) .* known, error_type);
    costs = gaussian_costs(y(k), taps(1:L), snr_db);
    viterbi = viterbi + error_rates(costs, s(k)) / cfg.num_noisy;
    taps = noisy_taps(padded, e(b,:), error_type);
    costs = gaussian_costs(y(k), taps(1:L), snr_db);
    extra = extra + error_rates(costs, s(k)) / cfg.num_noisy;
end
out = [network, viterbi, extra, first, attempt, learned];
end


function rates = error_rates(costs, s)
% Error rates with Algorithm 1 and with the full traceback
rates = [mean(viterbi_detect(costs, 'fixed_delay') ~= s), ...
         mean(viterbi_detect(costs, 'traceback') ~= s)];
end


function show_table(r, snr_db)
% Error rates of both receivers at one SNR, for every assumed length
n = find(r.cfg.snr_db == snr_db);
rules = {'Algorithm 1', 'full traceback'};
for rule = 1:2
    fprintf('\ngamma %.1f, %d dB, %s: SER +- 95%% interval\n', ...
        r.cfg.gammas, snr_db, rules{rule})
    names = [strcat({'Viterbi '}, r.cfg.tap_errors), ...
             strcat({'ViterbiNet '}, r.cfg.tap_errors)];
    fprintf('length')
    fprintf('   %-20s', names{:})
    fprintf('\n')
    for a = 1:numel(r.cfg.memory_assumed)
        fprintf('%6d', r.cfg.memory_assumed(a))
        for receiver = {r.viterbi, r.viterbinet}
            for c = 1:numel(r.cfg.tap_errors)
                [m, half_width] = mean_ci95(receiver{1}(:,a,n,c,rule));
                fprintf('   %-8.3g+- %-9.1g', m, half_width)
            end
        end
        fprintf('\n')
    end
end
end
