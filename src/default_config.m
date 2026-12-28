function cfg = default_config()
%DEFAULT_CONFIG  Settings shared by all experiments.
%
%   cfg = default_config()
%
%   To use another value in one experiment, load the defaults and change that
%   copy, for example: cfg.snr_db = [8 10];
%   The source of each value is listed in README.md.

% Channel (paper, Sec. V)
cfg.memory_true    = 4;
cfg.gammas         = 0.1:0.1:2;       % grid from the authors' code
cfg.snr_db         = -6:2:10;

% Receiver
cfg.memory_assumed = 4;               % changed only in the extension
cfg.decision_rule  = 'fixed_delay';   % Algorithm 1; or 'traceback'

% Noisy CSI
cfg.tap_error_var  = 0.1;
cfg.tap_errors     = {'none', 'additive', 'scaled'};    % see noisy_taps.m
cfg.num_noisy      = 50;              % justified by exp_num_noisy_channels.m

% ViterbiNet (paper, Sec. V)
cfg.training       = 'toolbox';       % train_viterbinet.m; or 'own', which is
                                      % train_viterbinet_own.m
cfg.hidden_sizes   = [100, 50];       % sigmoid layer, then ReLU layer
cfg.num_train      = 5000;            % training samples
cfg.num_subsets    = 10;              % each from its own noisy channel
cfg.learn_rate     = 0.01;            % Adam
cfg.batch_size     = 27;
cfg.max_epochs     = 100;

% Training options that the paper does not give, as in the authors' code
cfg.gradient_clip  = 1;
cfg.shuffle        = 'once';          % MATLAB's default; or 'every-epoch'
cfg.l2             = 1e-4;            % MATLAB's default

% Our own rule for networks that learn nothing, see exp_viterbinet_curves.m
cfg.max_attempts   = 5;

% Monte Carlo
cfg.num_test       = 50000;           % symbols per gamma and SNR
cfg.seeds          = 1:5;
end
