function p = paper_fig6()
%PAPER_FIG6  Symbol error rates plotted in Fig. 6 of the paper.
%
%   p = paper_fig6()
%
%   The paper gives no table. These values were read from the vector graphics
%   of the published PDF (p. 3326), which store the plotted points.

p.snr_db             = -6:2:10;
p.viterbi_perfect    = [0.302, 0.261, 0.216, 0.164, 0.108, 0.0578, 0.0217, 0.00475, 0.000484];
p.viterbi_noisy      = [0.324, 0.29, 0.255, 0.218, 0.182, 0.148, 0.121, 0.0992, 0.0849];
p.viterbinet_perfect = [0.313, 0.27, 0.222, 0.169, 0.112, 0.06, 0.0232, 0.0052, 0.000663];
p.viterbinet_noisy   = [0.311, 0.269, 0.222, 0.17, 0.115, 0.0641, 0.0257, 0.00658, 0.00148];
p.sbrnn_perfect      = [0.311, 0.261, 0.213, 0.161, 0.111, 0.0634, 0.0271, 0.00787, 0.00153];
p.sbrnn_noisy        = [0.318, 0.28, 0.239, 0.189, 0.131, 0.0889, 0.0537, 0.0474, 0.015];
end
