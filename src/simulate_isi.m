function y = simulate_isi(s, taps, snr_db)
%SIMULATE_ISI  Send symbols through the ISI channel with Gaussian noise.
%
%   y = simulate_isi(s, taps, snr_db)
%
%   Eq. (7) of the paper, with rho = 10^(snr_db/10) and noise variance 1:
%       y[i] = sqrt(rho) * (taps(1)*s[i] + taps(2)*s[i-1] + ...) + noise
%
%   s        T-by-1 symbols, each -1 or +1
%   taps     the true channel taps; taps(1) multiplies the current symbol
%   snr_db   SNR in dB
%   y        T-by-1 received samples
%
%   The first samples also contain symbols sent before the block. The paper
%   does not specify those, so they are random here. The receiver does not
%   know them, which is why viterbi_detect starts with equal path costs.

L = numel(taps);
earlier = 2*randi([0, 1], L-1, 1) - 1;
clean = filter(taps, 1, [earlier; s(:)]);
clean = clean(L:end);                        % keep only this block's samples
y = sqrt(10^(snr_db/10)) * clean + randn(numel(s), 1);
end
