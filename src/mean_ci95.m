function [m, half_width] = mean_ci95(x)
%MEAN_CI95  Mean over the seeds and its 95% confidence interval.
%
%   [m, half_width] = mean_ci95(x)
%
%   x has one row per seed. The interval is m - half_width to m + half_width.
%   It uses the t distribution because there are only a few seeds.

n = size(x, 1);
m = mean(x, 1);
if n < 2
    half_width = nan(size(m));               % one seed says nothing about spread
    return
end
t = sqrt((n-1) * (1/betaincinv(0.05, (n-1)/2, 1/2) - 1));    % 2.776 for 5 seeds
half_width = t * std(x, 0, 1) / sqrt(n);
end
