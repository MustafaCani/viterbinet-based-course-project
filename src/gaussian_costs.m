function costs = gaussian_costs(y, taps, snr_db)
%GAUSSIAN_COSTS  Cost table of a receiver that assumes Gaussian noise.
%
%   costs = gaussian_costs(y, taps, snr_db)
%
%   y        T-by-1 received samples
%   taps     the taps the receiver believes in, which may be wrong. Their
%            number L is the memory length that it assumes.
%   snr_db   SNR in dB
%   costs    T-by-2^L table for viterbi_detect, with its window numbering
%
%   costs(i,j) = (y[i] - predicted(j))^2 / 2, where predicted(j) is the sample
%   that window j would give without noise. This is -log p(y[i] | window j),
%   up to a constant that is the same for every window.

L = numel(taps);
windows = 2*(dec2bin(0:2^L-1, L) - '0') - 1;     % one per row, oldest first
oldest_first = flipud(taps(:));                  % the last tap meets the oldest
predicted = sqrt(10^(snr_db/10)) * windows * oldest_first;
costs = (y(:) - predicted').^2 / 2;
end
