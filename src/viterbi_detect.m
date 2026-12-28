function s_hat = viterbi_detect(costs, decision_rule)
%VITERBI_DETECT  Detect symbols from a table of window costs.
%
%   s_hat = viterbi_detect(costs, decision_rule)
%
%   costs          T-by-2^L table. costs(i,j) says how badly window j explains
%                  sample i. A window is the last L symbols, s[i-L+1] ... s[i],
%                  where L is the memory length that the receiver assumes.
%   decision_rule  'fixed_delay'  Algorithm 1 of the paper: at step i, decide
%                                 s[i-L+1] from the best path so far.
%                  'traceback'    Wait until the end of the block, then follow
%                                 the best path backwards.
%   s_hat          T-by-1 vector of detected symbols, each -1 or +1.
%
%   Window numbering, which every cost table must follow: read the window from
%   its oldest to its newest symbol as a binary number, with -1 as 0 and +1 as
%   1, then add 1. For L = 2:
%       1: (-1,-1)    2: (-1,+1)    3: (+1,-1)    4: (+1,+1)
%
%   Nothing here depends on the channel, so classical Viterbi and ViterbiNet
%   share exactly the same search.

[T, num_windows] = size(costs);
L = log2(num_windows);
decision_rule = validatestring(decision_rule, {'fixed_delay', 'traceback'});
assert(L >= 1 && L == round(L), 'costs must have 2^L columns, with L >= 1.')
assert(T >= L, 'The block must have at least L samples.')
assert(~any(isnan(costs(:))), 'costs contains NaN.')

% Which windows can come just before window j? One step ahead, the oldest
% symbol drops out and a new one enters. So there are two candidates, which
% differ only in the symbol that dropped out.
j = 1:num_windows;
prev_minus = ceil(j/2);                      % the dropped symbol was -1
prev_plus  = prev_minus + num_windows/2;     % the dropped symbol was +1

decide_early = strcmp(decision_rule, 'fixed_delay');
path_cost = zeros(1, num_windows);           % cheapest path into each window
from_plus = false(T, num_windows);           % which candidate that path used
s_hat     = zeros(T, 1);

for i = 1:T
    % Keep the cheaper of the two ways in, then add the window's own cost.
    from_plus(i,:) = path_cost(prev_plus) < path_cost(prev_minus);
    path_cost = min(path_cost(prev_minus), path_cost(prev_plus)) + costs(i,:);

    if decide_early && i >= L
        [~, best] = min(path_cost);
        s_hat(i-L+1) = 2*(best > num_windows/2) - 1;     % its oldest symbol
    end
end

[~, best] = min(path_cost);
if decide_early
    % The last L symbols are read off the final best window.
    s_hat(T-L+1:T) = 2*bitget(best-1, L:-1:1) - 1;
else
    for i = T:-1:1
        s_hat(i) = 2*mod(best-1, 2) - 1;                 % its newest symbol
        if from_plus(i, best)
            best = prev_plus(best);
        else
            best = prev_minus(best);
        end
    end
end
end
