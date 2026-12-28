function net = train_viterbinet(y, w, cfg)
%TRAIN_VITERBINET  Train the network that replaces the channel formula.
%
%   net = train_viterbinet(y, w, cfg)
%
%   The network reads one received sample and gives the probability of each of
%   the 2^L windows. Its size and all training settings come from cfg.
%
%   y     training samples
%   w     their window numbers, from window_numbers. Samples whose window is
%         not known (NaN) are left out.
%   cfg   settings from default_config; cfg.memory_assumed is L
%   net   the trained network, for network_costs
%
%   Needs Deep Learning Toolbox. Call rng first for repeatable results.

num_windows = 2^cfg.memory_assumed;
layers = [
    featureInputLayer(1, 'Normalization', 'none')
    dense_layer(cfg.hidden_sizes(1))
    sigmoidLayer
    dense_layer(cfg.hidden_sizes(2))
    reluLayer
    dense_layer(num_windows)
    softmaxLayer];

options = trainingOptions('adam', ...
    'InitialLearnRate', cfg.learn_rate, ...
    'MiniBatchSize', cfg.batch_size, ...
    'MaxEpochs', cfg.max_epochs, ...
    'GradientThreshold', cfg.gradient_clip, ...
    'Shuffle', cfg.shuffle, ...
    'L2Regularization', cfg.l2, ...
    'ExecutionEnvironment', 'cpu', ...
    'Verbose', false);

known = ~isnan(w);
labels = categorical(w(known), 1:num_windows);
net = trainnet(y(known), labels, layers, 'crossentropy', options);
end


function layer = dense_layer(num_outputs)
% Fully connected layer with its initialization written out
layer = fullyConnectedLayer(num_outputs, ...
    'WeightsInitializer', 'glorot', 'BiasInitializer', 'zeros');
end
