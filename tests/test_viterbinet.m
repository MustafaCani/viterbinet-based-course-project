function test_viterbinet()
%TEST_VITERBINET  Check the ViterbiNet files on a small example.
%
%   Open this file and press Run. It trains one network with the toolbox and
%   one with our own function, so it takes longer than the other tests. It
%   stops with an error if a check fails.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src'));
cfg = default_config();
L = cfg.memory_assumed;
h = exp(-0.5*(0:cfg.memory_true-1));
rng(1, 'twister');

%% 1. Labels: with almost no noise (60 dB), they match the cheapest window
s = random_symbols(1000);
[~, cheapest] = min(gaussian_costs(simulate_isi(s, h, 60), h, 60), [], 2);
w = window_numbers(s, L);
assert(all(isnan(w(1:L-1))) && isequal(w(L:end), cheapest(L:end)))
fprintf('window_numbers: passed\n')

%% 2. The gradients of train_viterbinet_own match a numerical derivative
% Moves every weight of a small random network a little, one at a time, and
% measures how much the loss changes.
gradients = train_viterbinet_own();
net = {randn(5,1), randn(5,1), randn(4,5), randn(4,1), randn(16,4), randn(16,1)};
y = 2*randn(8, 1);
target = (1:16)' == randi(16, 1, 8);
loss = @(net) mean(sum(network_costs(y, net)' .* target));
g = gradients(net, y', target);
d = 1e-5;
for k = 1:6
    for j = 1:numel(net{k})
        above = net;
        above{k}(j) = above{k}(j) + d;
        below = net;
        below{k}(j) = below{k}(j) - d;
        slope = (loss(above) - loss(below)) / (2*d);
        assert(abs(g{k}(j) - slope) < 1e-6)
    end
end
fprintf('gradients of train_viterbinet_own: passed\n')

%% 3. Networks from both training functions come close to classical Viterbi
% Usually within 20% at 6 dB. The limit is wider because single networks vary.
snr_db = 6;
s = random_symbols(cfg.num_train + L - 1);
y_train = simulate_isi(s, h, snr_db);
w_train = window_numbers(s, L);
s = random_symbols(cfg.num_test);
y = simulate_isi(s, h, snr_db);
viterbi = mean(viterbi_detect(gaussian_costs(y, h, snr_db), cfg.decision_rule) ~= s);
fprintf('classical Viterbi at %d dB: SER %.4f\n', snr_db, viterbi)

short = cfg;
short.max_epochs = 1;
functions = {@train_viterbinet, @train_viterbinet_own};
for k = 1:2
    train = functions{k};
    train(y_train, w_train, short);          % loads the code before timing
    start = tic;
    net = train(y_train, w_train, cfg);
    seconds = toc(start);
    ser = mean(viterbi_detect(network_costs(y, net), cfg.decision_rule) ~= s);
    fprintf('%s: SER %.4f, trained in %.1f s\n', func2str(train), ser, seconds)
    assert(ser < 1.5*viterbi, 'ViterbiNet should be close to Viterbi here.')
end
fprintf('viterbinet: all tests passed\n')
end


function s = random_symbols(T)
s = 2*randi([0, 1], T, 1) - 1;
end
