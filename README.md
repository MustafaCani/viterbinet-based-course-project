# ViterbiNet: reproduction and wrong memory length

EE 58009 term project, Mustafa Canıtez, Sabancı University.

This repository reproduces Fig. 6 of ViterbiNet [1], a Viterbi detector that learns its
branch costs from data. It then extends the study: what happens when the detectors
assume a wrong channel memory length?

| Reproduction of Fig. 6 | Extension: wrong memory length |
|---|---|
| ![Fig. 6](results/fig6.png) | ![Memory mismatch](results/memory_mismatch_8dB.png) |

## Requirements

- MATLAB R2026a. Deep Learning Toolbox is needed only for `train_viterbinet.m` and what
  uses it: `test_viterbinet`, the toolbox run and the comparison of training functions.
  Parallel Computing Toolbox is optional, but the times below need it.
- Python 3.14 for SBRNN [2]. We use its authors' code, which is not included here. From
  the main folder of this repository:

```
git clone https://github.com/nfarsad/SBRNN-Detector reference_code/SBRNN-Detector
pip install -r requirements.txt
```

We used commit `0cddfdb` of that repository, unchanged. `src/tf1_adapter.py` lets its
TensorFlow 1 code run on TensorFlow 2.

## Draw the figures from the saved results

All results are included in `results/`, so this takes seconds. In a terminal, from the
main folder:

```
matlab -batch "cd experiments; show_fig6"
matlab -batch "cd experiments; show_memory_mismatch"
matlab -batch "cd experiments; show_mismatch_snr"
matlab -batch "cd experiments; exp_training_samples"
```

Or open a file in MATLAB and press Run.

| Figure in `results/` | Drawn by | Data from |
|---|---|---|
| `fig6.png` | `show_fig6` | steps 1, 2 and 4 |
| `memory_mismatch_8dB.png` | `show_memory_mismatch` | steps 4 and 5 |
| `mismatch_snr.png` | `show_mismatch_snr` | step 5 |
| `training_samples.png` | `exp_training_samples` | step 6 |
| `num_noisy_channels.png` | `exp_num_noisy_channels` | itself |
| `viterbi_curves.png` | `exp_viterbi_curves` | itself |
| `viterbinet_own.png`, `viterbinet_default.png` | `exp_viterbinet_curves` | steps 2 and 7 |
| `sbrnn_curves.png` | `show_sbrnn_curves` | step 4 |

## Run everything again

**First move the files in `results/` to another folder.** Long runs save as they go and
skip what is already there, so with the old files they would compute nothing new.

Times are from a Ryzen 9 7950X (16 cores, 48 GB) with 16 networks at a time. "About"
marks estimates.

| Step | Command | Time |
|---|---|---|
| 1. Viterbi | `matlab -batch "cd experiments; exp_viterbi_curves"` | 5 min |
| 2. ViterbiNet, own training | `matlab -batch "cd experiments; addpath('../src'); cfg = default_config(); cfg.training = 'own'; exp_viterbinet_curves(cfg, 'own')"` | 6 min |
| 3. SBRNN settings (optional) | `python experiments/exp_sbrnn_tuning.py --workers 16` | about 3 h |
| 4. SBRNN | `python experiments/exp_sbrnn_curves.py --workers 16` | 3.5 h |
| 5. Wrong memory length | `matlab -batch "cd experiments; exp_memory_mismatch"` | about 30 min for 4 to 10 dB, then hours for −6 to 2 dB |
| 6. Ablation: training samples | `matlab -batch "cd experiments; exp_training_samples"` | about 10 min |
| 7. ViterbiNet, toolbox training (check) | `matlab -batch "cd experiments; exp_viterbinet_curves"` | 3.4 h |
| 8. Compare both training functions (after 2 and 7) | `matlab -batch "cd experiments; exp_training_functions"` | about 5 min |
| 9. Number of noisy channels | `matlab -batch "cd experiments; exp_num_noisy_channels"` | about 3 min |

- Steps 2 to 7 can be stopped with Ctrl+C and started again with the same command.
- Step 5 does 4 to 10 dB first. The figures need only those, so it can be stopped there.
- Step 3 only prints its ranking. The chosen settings are already in
  `exp_sbrnn_curves.py`.
- With less memory, use fewer SBRNN workers. Each needs about 1 GB.

## Tests

Each stops with an error if a check fails.

```
matlab -batch "cd tests; test_viterbi_detect; test_channel_and_costs; test_viterbinet"
python tests/test_sbrnn.py
```

## Seeds

| Experiment | Seeds |
|---|---|
| Fig. 6 (Viterbi, ViterbiNet, SBRNN) | 1 to 5 |
| SBRNN settings | 101 and 102, not used for any result |
| Wrong memory length, ablation | 1 to 20 |
| Number of noisy channels | 40 repetitions, seeds 1 to 40 |

Every network gets its own random numbers, computed from its seed, SNR and gamma. So the
results do not depend on the order or the number of workers. Error bars are 95%
confidence intervals of the mean over the seeds (t distribution).

## Settings

The channel is `y[i] = sqrt(rho) * (h1 s[i] + ... + h4 s[i-3]) + noise` with taps
`h_k = exp(-gamma (k-1))`, symbols ±1 and noise variance 1. All shared settings are in
`src/default_config.m`.

| Setting | Value | Source |
|---|---|---|
| Memory length | 4 | paper |
| SNR | −6 to 10 dB, steps of 2 dB | range: paper, steps: authors' code |
| gamma | 0.1, 0.2, ..., 2.0 | range and number: paper, grid: authors' code |
| Decision rule | Algorithm 1 | paper |
| Network | 1 → 100 (sigmoid) → 50 (ReLU) → 16 (softmax) | paper |
| Training | 5,000 samples, Adam, learning rate 0.01, batches of 27, 100 epochs | paper |
| Gradient clipping | 1 | authors' code |
| L2 regularization, shuffling | 1e-4, once | MATLAB's defaults, as in the authors' code |
| Noisy training | 10 subsets, each with its own tap errors | paper |
| Tap error `additive` | `h + e`, variance 0.1 | paper |
| Tap error `scaled` | `h (1 + e)`, variance 0.1 | authors' code |
| Test symbols | 50,000 per gamma, SNR and seed | authors' code |
| Noisy channels for Viterbi | 50 | our choice, see `exp_num_noisy_channels.m` |
| Networks that learn nothing | trained again, up to 5 times (20 in the extension) | our choice |
| SBRNN | 3 layers, learning rate 0.001 | SBRNN paper |
| SBRNN | 40 units, window 10, 50 epochs | our search, step 3 |

`src/paper_fig6.m` holds the paper's curves, read from the vector graphics of its PDF.

## Folders

| Folder | Content |
|---|---|
| `src/` | Channel, detectors and training. No file here runs an experiment |
| `experiments/` | `exp_*` run experiments, `show_*` draw figures |
| `tests/` | Checks against known answers |
| `results/` | Saved error rates (`.mat`, `.csv`) and figures |

## References

1. N. Shlezinger, N. Farsad, Y. C. Eldar and A. J. Goldsmith, "ViterbiNet: A deep learning
   based Viterbi algorithm for symbol detection," *IEEE Trans. Wireless Commun.*, 2020.
   [doi](https://doi.org/10.1109/TWC.2020.2972352),
   [authors' code](https://github.com/nirshlezinger1/ViterbiNet)
2. N. Farsad and A. Goldsmith, "Neural network detection of data sequences in
   communication systems," *IEEE Trans. Signal Process.*, 2018.
   [doi](https://doi.org/10.1109/TSP.2018.2868322),
   [authors' code](https://github.com/nfarsad/SBRNN-Detector)
