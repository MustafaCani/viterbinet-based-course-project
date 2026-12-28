function exp_viterbinet_curves(cfg, name)
%EXP_VITERBINET_CURVES  The ViterbiNet curves of Fig. 6.
%
%   exp_viterbinet_curves()             with the settings of default_config
%   exp_viterbinet_curves(cfg, name)    with other settings, for example
%       addpath('../src')
%       cfg = default_config();
%       cfg.learn_rate = 0.001;
%       exp_viterbinet_curves(cfg, 'lr0001')
%
%   Trains and tests one network for every seed, SNR, gamma and tap error,
%   several at a time if Parallel Computing Toolbox is installed.
%   Writes viterbinet_<name>.mat and viterbinet_<name>.png to results/.
%
%   With the toolbox, this takes hours. The results are saved after every SNR,
%   so you can stop the script with Ctrl+C. Started again, it continues where
%   it stopped.
%
%   Networks that learn nothing: sometimes no ReLU unit of a network is ever
%   active, so that its output is the same for every sample. Such a network is
%   trained again from new random weights, up to cfg.max_attempts times. The
%   error rate of the first attempt is saved too.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
if ~exist(results, 'dir'), mkdir(results), end
if nargin == 0
    cfg = default_config();
    name = 'default';
end
file = fullfile(results, ['viterbinet_' name]);
num_gamma = numel(cfg.gammas);
num_errors = numel(cfg.tap_errors);

%% Continue an unfinished run, or start a new one
% The arrays have the dimensions (seed, gamma, snr, tap error).
if exist([file '.mat'], 'file')
    r = load([file '.mat']);
    if ~isfield(r.cfg, 'training')
        r.cfg.training = 'toolbox';          % saved before there was a choice
    end
    assert(isequal(r.cfg, cfg), ...
        'viterbinet_%s.mat was made with other settings. Use another name.', name)
else
    r.cfg = cfg;
    r.ser = nan(numel(cfg.seeds), num_gamma, numel(cfg.snr_db), num_errors);
    r.ser_traceback = r.ser;                 % same networks, full traceback
    r.ser_first = r.ser;                     % first attempt of each network
    r.attempts = r.ser;                      % how often it was trained
end

%% Train and test the networks
if ~isempty(which('gcp'))
    pool = gcp;
    fprintf('%d networks are trained at a time\n', pool.NumWorkers)
end
fprintf('SER is listed for the tap errors: %s\n', strjoin(cfg.tap_errors, ', '))
for k = 1:numel(cfg.seeds)
    for n = 1:numel(cfg.snr_db)
        if ~any(isnan(reshape(r.ser(k,:,n,:), 1, [])))
            continue                         % done in an earlier run
        end
        start = tic;
        out = zeros(num_gamma*num_errors, 4);
        parfor job = 1:num_gamma*num_errors
            [g, c] = ind2sub([num_gamma, num_errors], job);
            out(job,:) = run_network(cfg, cfg.seeds(k), g, n, c);
        end
        out = reshape(out, num_gamma, num_errors, 4);
        r.ser(k,:,n,:) = out(:,:,1);
        r.ser_traceback(k,:,n,:) = out(:,:,2);
        r.ser_first(k,:,n,:) = out(:,:,3);
        r.attempts(k,:,n,:) = out(:,:,4);
        save([file '.mat'], '-struct', 'r')

        steps_left = nnz(any(any(isnan(r.ser), 2), 4));
        fprintf('seed %d, %3d dB: SER', cfg.seeds(k), cfg.snr_db(n))
        fprintf(' %.3g', mean(out(:,:,1), 1))
        fprintf('  (%.0f s, about %.1f h left)\n', toc(start), ...
            steps_left*toc(start)/3600)
    end
end
fprintf('\n%d of %d networks learned nothing at first and were trained again\n', ...
    nnz(r.attempts > 1), numel(r.attempts))

paper = paper_fig6();
show_curves(cfg, r.ser, paper.viterbinet_perfect, paper.viterbinet_noisy, ...
    [file '.png'])
end


function out = run_network(cfg, seed, g, n, c)
% Train and test one network. Returns its error rate with cfg.decision_rule,
% the same with traceback, that of the first attempt, and the attempts needed.

% Every seed, SNR and gamma has its own random numbers. The tap errors share
% them, so that their networks differ only in the kind of error.
rng(1e6*seed + 1e3*n + g, 'twister');
h = exp(-cfg.gammas(g) * (0:cfg.memory_true-1));
snr_db = cfg.snr_db(n);
[y_train, w_train] = training_data(h, snr_db, cfg.tap_errors{c}, cfg);
s = 2*randi([0, 1], cfg.num_test, 1) - 1;
y = simulate_isi(s, h, snr_db);              % tests use the true channel

for attempt = 1:cfg.max_attempts
    switch cfg.training
        case 'toolbox'
            net = train_viterbinet(y_train, w_train, cfg);
        case 'own'
            net = train_viterbinet_own(y_train, w_train, cfg);
        otherwise
            error('cfg.training must be ''toolbox'' or ''own''.')
    end
    costs = network_costs(y, net);
    ser = mean(viterbi_detect(costs, cfg.decision_rule) ~= s);
    if attempt == 1
        ser_first = ser;
    end
    if max(max(costs) - min(costs)) > 1e-3
        break                                % the output depends on the sample
    end
end
ser_traceback = mean(viterbi_detect(costs, 'traceback') ~= s);
out = [ser, ser_traceback, ser_first, attempt];
end


function [y, w] = training_data(h, snr_db, error_type, cfg)
% Training samples and their window numbers. As in the paper, they come in
% subsets, each sent over a channel with its own random tap errors.
L = cfg.memory_assumed;
subset_length = cfg.num_train / cfg.num_subsets;
y = [];
w = [];
for b = 1:cfg.num_subsets
    e = sqrt(cfg.tap_error_var) * randn(size(h));
    s = 2*randi([0, 1], subset_length + L - 1, 1) - 1;
    y = [y; simulate_isi(s, noisy_taps(h, e, error_type), snr_db)]; %#ok<AGROW>
    w = [w; window_numbers(s, L)]; %#ok<AGROW>
end
end
