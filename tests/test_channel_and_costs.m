function test_channel_and_costs()
%TEST_CHANNEL_AND_COSTS  Check simulate_isi and gaussian_costs.
%
%   Open this file and press Run. It stops with an error if a check fails.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src'));
rng(1);

%% 1. Cost table of the hand example: taps (1, 0.8), SNR 0 dB
y = [0.9; 0.9; 0.3; 1.5];
predicted = [-1.8, 0.2, -0.2, 1.8];          % windows (-,-) (-,+) (+,-) (+,+)
difference = gaussian_costs(y, [1, 0.8], 0) - (y - predicted).^2/2;
assert(max(abs(difference(:))) < 1e-12)

%% 2. Almost no noise (60 dB): the cheapest window is the one that was sent
T = 1000;
taps = exp(-0.5*(0:3));
s = 2*randi([0, 1], T, 1) - 1;
costs = gaussian_costs(simulate_isi(s, taps, 60), taps, 60);
[~, cheapest] = min(costs, [], 2);
for i = 4:T
    bits = (s(i-3:i)' + 1)/2;
    assert(cheapest(i) == 1 + bits*[8; 4; 2; 1])
end
assert(isequal(viterbi_detect(costs, 'traceback'), s))

%% 3. No signal (-Inf dB): only noise is left, with variance 1
noise = simulate_isi(ones(1e5, 1), taps, -Inf);
assert(abs(mean(noise)) < 0.02 && abs(var(noise) - 1) < 0.02)

fprintf('simulate_isi and gaussian_costs: all tests passed\n')
end
