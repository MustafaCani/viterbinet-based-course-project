function noisy = noisy_taps(taps, e, error_type)
%NOISY_TAPS  The taps that a receiver believes in.
%
%   noisy = noisy_taps(taps, e, error_type)
%
%   taps         the true taps
%   e            one random error per tap
%   error_type   'none'       tap              perfect CSI
%                'additive'   tap + e          noisy CSI in the paper's text
%                'scaled'     tap * (1 + e)    noisy CSI in the authors' code

switch error_type
    case 'none'
        noisy = taps;
    case 'additive'
        noisy = taps + e;
    case 'scaled'
        noisy = taps .* (1 + e);
    otherwise
        error('Unknown tap error: %s', error_type)
end
end
