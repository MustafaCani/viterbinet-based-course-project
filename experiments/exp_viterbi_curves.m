function exp_viterbi_curves()
%EXP_VITERBI_CURVES  The classical Viterbi curves of Fig. 6.
%
%   Open this file and press Run. It tests the detector with perfect CSI and
%   with both kinds of tap error, and compares the result with the paper.
%   Writes viterbi_curves.mat and viterbi_curves.png to results/.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
if ~exist(results, 'dir'), mkdir(results), end
cfg = default_config();

% ser(seed, gamma, snr, tap error)
ser = zeros(numel(cfg.seeds), numel(cfg.gammas), numel(cfg.snr_db), ...
    numel(cfg.tap_errors));
for k = 1:numel(cfg.seeds)
    start = tic;
    ser(k,:,:,:) = run_seed(cfg, cfg.seeds(k));
    fprintf('seed %d of %d: %.0f s\n', k, numel(cfg.seeds), toc(start))
end
save(fullfile(results, 'viterbi_curves.mat'), 'ser', 'cfg')

paper = paper_fig6();
show_curves(cfg, ser, paper.viterbi_perfect, paper.viterbi_noisy, ...
    fullfile(results, 'viterbi_curves.png'))
end


function ser = run_seed(cfg, seed)
% Symbol error rate for every gamma, SNR and tap error, with one seed.
rng(seed, 'twister');
block_length = cfg.num_test / cfg.num_noisy;
ser = zeros(numel(cfg.gammas), numel(cfg.snr_db), numel(cfg.tap_errors));
for g = 1:numel(cfg.gammas)
    h = exp(-cfg.gammas(g) * (0:cfg.memory_true-1));
    for n = 1:numel(cfg.snr_db)
        for b = 1:cfg.num_noisy
            s = 2*randi([0, 1], block_length, 1) - 1;
            y = simulate_isi(s, h, cfg.snr_db(n));
            e = sqrt(cfg.tap_error_var) * randn(size(h));

            % All receivers get the same samples and the same random errors e.
            for c = 1:numel(cfg.tap_errors)
                taps = noisy_taps(h, e, cfg.tap_errors{c});
                costs = gaussian_costs(y, taps, cfg.snr_db(n));
                s_hat = viterbi_detect(costs, cfg.decision_rule);
                ser(g,n,c) = ser(g,n,c) + mean(s_hat ~= s) / cfg.num_noisy;
            end
        end
    end
end
end
