function w = window_numbers(s, L)
%WINDOW_NUMBERS  Which window is behind each sample: the training labels.
%
%   w = window_numbers(s, L)
%
%   s   T-by-1 symbols, each -1 or +1
%   L   memory length
%   w   T-by-1 window numbers from 1 to 2^L, numbered as in viterbi_detect.
%       The first L-1 are NaN: those windows also contain symbols sent before
%       the block, which are not in s.

bits = (s(:) + 1)/2;
w = 1 + filter(2.^(0:L-1), 1, bits);         % the newest symbol counts 1
w(1:L-1) = NaN;
end
