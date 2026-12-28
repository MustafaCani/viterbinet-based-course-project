"""The SBRNN curves of Fig. 6, with the authors' network.

    python experiments/exp_sbrnn_curves.py --workers 16

Trains and tests one network for every seed, SNR, gamma and tap error, like
exp_viterbinet_curves.m. Every finished network is added to
results/sbrnn_curves.csv. Started again, the script continues where it stopped.
Afterwards, show_sbrnn_curves.m prints the table and draws the figure.
"""
import argparse
import csv
import itertools
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / 'src'))
FILE = ROOT / 'results' / 'sbrnn_curves.csv'

# Chosen with exp_sbrnn_tuning.py, on seeds 101 and 102
SETTINGS = {'units': 40, 'window': 10, 'layers': 3, 'learn_rate': 1e-3, 'batch': 5}
EPOCHS = 50
# The same grid as in default_config.m
SEEDS = [1, 2, 3, 4, 5]
SNRS = [-6, -4, -2, 0, 2, 4, 6, 8, 10]
GAMMAS = [round(0.1 * k, 1) for k in range(1, 21)]
TAP_ERRORS = ['none', 'additive', 'scaled']
TEST_BLOCKS = 50                             # of 1,000 symbols each


def run(seed, snr_db, gamma, tap_error, threads):
    """Train and test one network. Returns its error rate."""
    import numpy as np
    import sbrnn
    # Same random numbers for all tap errors, so that they can be compared
    n, g = SNRS.index(snr_db), GAMMAS.index(gamma)
    rng = np.random.default_rng([seed, n, g])
    taps = np.exp(-gamma * np.arange(sbrnn.MEMORY))
    y, bits = sbrnn.training_data(taps, snr_db, tap_error, rng)
    y_test, bits_test = sbrnn.simulate(taps, snr_db, TEST_BLOCKS, 1000, rng)
    error_rates, _ = sbrnn.train_and_test(y, bits, y_test, bits_test, SETTINGS, [EPOCHS],
                                          1000000 * seed + 1000 * n + g, threads)
    return error_rates[EPOCHS]


def main(workers):
    done = set()
    if FILE.exists():
        with open(FILE, newline='') as f:
            done = {(int(r['seed']), int(r['snr_db']), float(r['gamma']), r['tap_error'])
                    for r in csv.DictReader(f)}
    else:
        FILE.parent.mkdir(exist_ok=True)
        with open(FILE, 'w', newline='') as f:
            csv.writer(f).writerow(['seed', 'snr_db', 'gamma', 'tap_error', 'ser'])
    jobs = [j for j in itertools.product(SEEDS, SNRS, GAMMAS, TAP_ERRORS) if j not in done]
    print('%d networks finished before, %d to go' % (len(done), len(jobs)), flush=True)
    threads = 1 if workers > 1 else 0
    start = time.time()
    with ProcessPoolExecutor(workers) as pool:
        running = {pool.submit(run, *j, threads): j for j in jobs}
        for k, future in enumerate(as_completed(running), 1):
            with open(FILE, 'a', newline='') as f:
                csv.writer(f).writerow([*running[future], future.result()])
            if k % 20 == 0 or k == len(jobs):
                hours = (time.time() - start) / k * (len(jobs) - k) / 3600
                print('%d of %d networks, about %.1f h left' % (k, len(jobs), hours), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=1, help='networks trained at a time')
    main(parser.parse_args().workers)
