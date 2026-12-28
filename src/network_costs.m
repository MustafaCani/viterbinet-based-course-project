function costs = network_costs(y, net)
%NETWORK_COSTS  Cost table from a trained ViterbiNet network.
%
%   costs = network_costs(y, net)
%
%   y       T-by-1 received samples
%   net     network from train_viterbinet or train_viterbinet_own
%   costs   T-by-2^L table for viterbi_detect
%
%   costs(i,j) = -log p(window j | y[i]). By Bayes' rule, this is the cost
%   -log p(y[i] | window j) plus a term that is the same for every window. That
%   term changes no decision, so the paper's mixture model for p(y) is left out.

if iscell(net)                               % from train_viterbinet_own
    [W1, b1, W2, b2, W3, b3] = net{:};
    a1 = 1 ./ (1 + exp(-(W1*y(:)' + b1)));
    z3 = W3*max(W2*a1 + b2, 0) + b3;
    p = exp(z3 - max(z3));
    p = (p ./ sum(p))';
else
    p = minibatchpredict(net, y(:), 'MiniBatchSize', numel(y), ...
        'ExecutionEnvironment', 'cpu');
end
p = max(double(p), double(realmin('single')));       % avoids log(0)
costs = -log(p);
end
