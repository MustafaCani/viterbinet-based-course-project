function test_viterbi_detect()
%TEST_VITERBI_DETECT  Check viterbi_detect against answers we already know.
%
%   Open this file and press Run. It stops with an error if a check fails.

addpath(fullfile(fileparts(mfilename('fullpath')), '..', 'src'));

%% 1. Hand example: L = 2, y[i] = s[i] + 0.8 s[i-1] + noise
% Sent: +1 -1 +1 +1, with nothing before it.
y = [0.9; 0.9; 0.3; 1.5];
predicted = [-1.8, 0.2, -0.2, 1.8];          % windows (-,-) (-,+) (+,-) (+,+)
costs = (y - predicted).^2;
costs(1,:) = (y(1) - [-1, 1, -1, 1]).^2;     % first sample: no earlier symbol

% Traceback recovers the sent symbols. Algorithm 1 decides the second symbol
% too early and gets it wrong.
assert(isequal(viterbi_detect(costs, 'traceback'),   [1; -1; 1; 1]))
assert(isequal(viterbi_detect(costs, 'fixed_delay'), [1;  1; 1; 1]))

%% 2. Brute force: random cost tables, L = 1 to 4
rng(1);
T = 8;
for L = 1:4
    for trial = 1:20
        costs = rand(T, 2^L);

        % Traceback must find the cheapest of all possible sequences.
        s_best = cheapest_sequence(costs);
        assert(isequal(viterbi_detect(costs, 'traceback'), s_best))

        % Algorithm 1 decides s[i-L+1] from the first i samples only.
        s_hat = viterbi_detect(costs, 'fixed_delay');
        for i = L:T
            s_best = cheapest_sequence(costs(1:i,:));
            assert(s_hat(i-L+1) == s_best(i-L+1))
        end
        assert(isequal(s_hat(T-L+1:T), s_best(T-L+1:T)))
    end
end
fprintf('viterbi_detect: all tests passed\n')
end


function s_best = cheapest_sequence(costs)
% Try every sequence, including the L-1 unknown symbols before the block.
[T, num_windows] = size(costs);
L = log2(num_windows);
N = T + L - 1;
S = 2*(dec2bin(0:2^N-1, N) - '0') - 1;       % one sequence per row, oldest first
total = zeros(2^N, 1);
for i = 1:T
    bits = (S(:, i:i+L-1) + 1)/2;
    window = 1 + bits * 2.^(L-1:-1:0)';
    total = total + costs(i, window)';
end
[~, best] = min(total);
s_best = S(best, L:end)';                    % keep the symbols inside the block
end
