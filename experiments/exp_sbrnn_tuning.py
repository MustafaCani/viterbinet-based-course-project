"""Choose the SBRNN settings, which neither paper gives for our channel.

    python experiments/exp_sbrnn_tuning.py --time --workers 16   time each setting
    python experiments/exp_sbrnn_tuning.py --workers 16          run the search

--workers is the number of networks trained at the same time. Every finished
network is added to results/sbrnn_tuning.csv. Started again, the search
continues where it stopped.

The search uses its own seeds (101, 102). The final results use seeds 1 to 5, so
the settings are never chosen on the data that they are judged on.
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
FILE = ROOT / 'results' / 'sbrnn_tuning.csv'

# What is searched
UNITS = [40, 80]                             # both sizes in the SBRNN paper
WINDOWS = [5, 10, 20]                        # symbols seen at once; channel memory is 4
EPOCHS = [25, 50, 100, 200]                  # one training is tested at each
# What is fixed: 3 layers and Adam with 0.001, as in both SBRNN experiments
FIXED = {'layers': 3, 'learn_rate': 1e-3, 'batch': 5}
# Where the settings are judged
SEEDS = [101, 102]
SNRS = [4, 8]
GAMMAS = [0.1, 0.7, 1.3, 2.0]
TAP_ERRORS = ['none', 'additive', 'scaled']
COLUMNS = ['units', 'window', 'tap_error', 'snr_db', 'gamma', 'seed', 'epochs', 'ser']


def run(job, epochs, threads):
    """Train and test one network of the search."""
    import numpy as np
    import sbrnn
    units, window, tap_error, snr_db, gamma, seed = job
    # Every setting gets the same samples
    rng = np.random.default_rng([seed, snr_db, round(10 * gamma), TAP_ERRORS.index(tap_error)])
    taps = np.exp(-gamma * np.arange(sbrnn.MEMORY))
    y, bits = sbrnn.training_data(taps, snr_db, tap_error, rng)
    y_test, bits_test = sbrnn.simulate(taps, snr_db, 20, 1000, rng)
    settings = dict(FIXED, units=units, window=window)
    return sbrnn.train_and_test(y, bits, y_test, bits_test, settings, epochs, seed, threads)


def time_settings(pool, workers, threads):
    """Keeps all workers busy with one setting at a time and times 5 epochs."""
    total = 0
    networks = len(SEEDS) * len(SNRS) * len(GAMMAS) * len(TAP_ERRORS)
    for units, window in itertools.product(UNITS, WINDOWS):
        job = (units, window, 'none', 8, 0.7, 101)
        jobs = [pool.submit(run, job, [6], threads) for _ in range(workers)]
        seconds = sum(j.result()[1] for j in jobs) / workers
        minutes = seconds * max(EPOCHS) / 60
        total += minutes * networks / workers / 60
        print('%d units, window %2d: %.2f s per epoch, %.1f min per network'
              % (units, window, seconds, minutes), flush=True)
    print('Whole search, %d networks, %d at a time: about %.1f h of training'
          % (networks * len(UNITS) * len(WINDOWS), workers, total))


def search(pool, threads):
    done = set()
    if FILE.exists():
        with open(FILE, newline='') as f:
            done = {(int(r['units']), int(r['window']), r['tap_error'], int(r['snr_db']),
                     float(r['gamma']), int(r['seed'])) for r in csv.DictReader(f)}
    else:
        FILE.parent.mkdir(exist_ok=True)
        with open(FILE, 'w', newline='') as f:
            csv.writer(f).writerow(COLUMNS)
    # Seed by seed, so that a stopped search still compares all settings
    jobs = [(u, w, t, s, g, k) for k, s, g, t, u, w in
            itertools.product(SEEDS, SNRS, GAMMAS, TAP_ERRORS, UNITS, WINDOWS)]
    jobs = [j for j in jobs if j not in done]
    start = time.time()
    running = {pool.submit(run, j, EPOCHS, threads): j for j in jobs}
    for n, future in enumerate(as_completed(running), 1):
        error_rates, _ = future.result()
        with open(FILE, 'a', newline='') as f:
            csv.writer(f).writerows([*running[future], e, ser] for e, ser in error_rates.items())
        print('%d of %d networks, about %.1f h left'
              % (n, len(jobs), (time.time() - start) / n * (len(jobs) - n) / 3600), flush=True)


def summary():
    """Ranks the settings by the geometric mean of their error rates.

    An ordinary mean would only see the conditions with many errors.
    """
    import numpy as np
    groups = {}
    with open(FILE, newline='') as f:
        for r in csv.DictReader(f):
            key = (int(r['units']), int(r['window']), int(r['epochs']))
            groups.setdefault(key, []).append((r['tap_error'], max(float(r['ser']), 1e-5)))

    def mean(rows, tap_error=None):
        return np.exp(np.mean([np.log(s) for t, s in rows if tap_error in (None, t)]))

    print('\nGeometric mean of the error rates, best setting first')
    print('units window epochs      all  ' + ''.join('%10s' % t for t in TAP_ERRORS))
    for key in sorted(groups, key=lambda k: mean(groups[k])):
        print('%5d %6d %6d ' % key + '%8.4f  ' % mean(groups[key])
              + ''.join('%10.4f' % mean(groups[key], t) for t in TAP_ERRORS))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--time', action='store_true', help='only time each setting')
    parser.add_argument('--workers', type=int, default=1, help='networks trained at a time')
    args = parser.parse_args()
    # Several networks at a time: one CPU thread each, so that they don't compete
    num_threads = 1 if args.workers > 1 else 0
    with ProcessPoolExecutor(args.workers) as workers_pool:
        if args.time:
            time_settings(workers_pool, args.workers, num_threads)
        else:
            search(workers_pool, num_threads)
    if not args.time:
        summary()
