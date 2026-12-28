function show_sbrnn_curves()
%SHOW_SBRNN_CURVES  Table and figure of the SBRNN error rates.
%
%   Open this file and press Run, after exp_sbrnn_curves.py has finished.
%   Reads sbrnn_curves.csv and writes sbrnn_curves.png, both in results/.

root = fullfile(fileparts(mfilename('fullpath')), '..');
addpath(fullfile(root, 'src'));
results = fullfile(root, 'results');
cfg = default_config();

f = fopen(fullfile(results, 'sbrnn_curves.csv'));
rows = textscan(f, '%f %f %f %s %f', 'Delimiter', ',', 'HeaderLines', 1);
fclose(f);
[~, k] = ismember(rows{1}, cfg.seeds);
[~, n] = ismember(rows{2}, cfg.snr_db);
[~, g] = ismember(round(10*rows{3}), round(10*cfg.gammas));
[~, c] = ismember(rows{4}, cfg.tap_errors);

ser = nan(numel(cfg.seeds), numel(cfg.gammas), numel(cfg.snr_db), numel(cfg.tap_errors));
ser(sub2ind(size(ser), k, g, n, c)) = rows{5};
assert(~any(isnan(ser(:))), 'First let exp_sbrnn_curves.py finish.')

paper = paper_fig6();
show_curves(cfg, ser, paper.sbrnn_perfect, paper.sbrnn_noisy, ...
    fullfile(results, 'sbrnn_curves.png'))
end
