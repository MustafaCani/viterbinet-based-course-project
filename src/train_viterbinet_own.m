function net = train_viterbinet_own(y, w, cfg)
%TRAIN_VITERBINET_OWN  The same training as train_viterbinet, without the toolbox.
%
%   net = train_viterbinet_own(y, w, cfg)
%
%   Same network, same kind of starting weights, same Adam steps and same
%   settings, but with the gradients written out. This is much faster for so
%   small a network, see exp_training_functions.m.
%
%   y     training samples
%   w     their window numbers, from window_numbers. Samples whose window is
%         not known (NaN) are left out.
%   cfg   settings from default_config; cfg.memory_assumed is L
%   net   trained weights and biases {W1, b1, W2, b2, W3, b3}, for
%         network_costs
%
%   Call rng first for repeatable results. Without inputs, it returns its
%   gradient function, so that test_viterbinet can check it.

if nargin == 0
    net = @gradients;
    return
end
num_windows = 2^cfg.memory_assumed;
known = ~isnan(w);
x = single(y(known))';                       % one column per sample
target = single((1:num_windows)' == w(known)');      % 1 at the right window
num_samples = numel(x);

%% Starting weights: Glorot's uniform distribution, and zero biases
sizes = [1, cfg.hidden_sizes, num_windows];
net = cell(1, 6);
for k = 1:3
    limit = sqrt(6 / (sizes(k) + sizes(k+1)));
    net{2*k-1} = single(limit * (2*rand(sizes(k+1), sizes(k)) - 1));
    net{2*k} = zeros(sizes(k+1), 1, 'single');
end

%% Adam, with the toolbox's default values 0.9, 0.999 and 1e-8
m = cellfun(@(a) zeros(size(a), 'single'), net, 'UniformOutput', false);
v = m;                                       % running means of g and g.^2
step = 0;
for epoch = 1:cfg.max_epochs
    if epoch == 1 || strcmp(cfg.shuffle, 'every-epoch')
        order = randperm(num_samples);
    end
    % An incomplete last batch is left out, as in the toolbox
    for first = 1:cfg.batch_size:num_samples-cfg.batch_size+1
        batch = order(first:first+cfg.batch_size-1);
        g = gradients(net, x(batch), target(:,batch));
        step = step + 1;
        step_size = cfg.learn_rate * sqrt(1 - 0.999^step) / (1 - 0.9^step);
        for k = 1:6
            if mod(k, 2) == 1
                g{k} = g{k} + cfg.l2 * net{k};       % weights, not biases
            end
            length_g = norm(g{k}(:));
            if length_g > cfg.gradient_clip
                g{k} = g{k} * (cfg.gradient_clip / length_g);
            end
            m{k} = 0.9*m{k} + 0.1*g{k};
            v{k} = 0.999*v{k} + 0.001*g{k}.^2;
            net{k} = net{k} - step_size * m{k} ./ (sqrt(v{k}) + 1e-8);
        end
    end
    % The weights of unused units shrink towards zero. Computing with numbers
    % below 1e-38 is very slow on some processors, so they are set to zero.
    for k = 1:6
        net{k}(abs(net{k}) < 1e-20) = 0;
        m{k}(abs(m{k}) < 1e-20) = 0;
    end
end
end


function g = gradients(net, x, target)
% Gradients of the mean cross-entropy over the samples x, in the order of net
[W1, b1, W2, b2, W3, b3] = net{:};

% Forward: from the samples to the probability of each window
a1 = 1 ./ (1 + exp(-(W1*x + b1)));           % sigmoid layer
z2 = W2*a1 + b2;
a2 = max(z2, 0);                             % ReLU layer
z3 = W3*a2 + b3;
p = exp(z3 - max(z3));
p = p ./ sum(p);                             % softmax

% Backward: derivative of the loss with respect to the input of each layer
d3 = (p - target) / numel(x);
d2 = (W3'*d3) .* (z2 > 0);
d1 = (W2'*d2) .* a1 .* (1 - a1);
g = {d1*x', sum(d1, 2), d2*a1', sum(d2, 2), d3*a2', sum(d3, 2)};
end
