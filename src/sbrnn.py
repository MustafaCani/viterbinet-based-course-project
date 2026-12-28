"""Our channel and training around the authors' SBRNN network (SBRNN_TF.py).

The channel follows simulate_isi.m and noisy_taps.m, and the training samples
follow exp_viterbinet_curves.m: 5,000 samples in 10 subsets, each sent over a
channel with its own tap errors.
"""
import logging
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')          # hides TensorFlow's notes
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')          # NumPy: saves much memory
warnings.filterwarnings('ignore')            # the old functions are all deprecated
logging.getLogger('tensorflow').setLevel(logging.ERROR)
sys.path.append(str(Path(__file__).resolve().parent.parent / 'reference_code' / 'SBRNN-Detector'))
import tf1_adapter                           # must come before SBRNN_TF
import numpy as np
import tensorflow as tf
from SBRNN_TF import ModelConfig, SBRNN_Detector

MEMORY = 4
BLOCK = 100                                  # training samples per block, as in the SBRNN paper


def simulate(taps, snr_db, num_blocks, length, rng):
    """Received blocks and their bits. Unknown random symbols come before each."""
    s = 2 * rng.integers(0, 2, (num_blocks, length + MEMORY - 1)) - 1
    clean = sum(taps[k] * s[:, MEMORY - 1 - k:length + MEMORY - 1 - k] for k in range(MEMORY))
    y = 10 ** (snr_db / 20) * clean + rng.standard_normal((num_blocks, length))
    return y[..., None], (s[:, MEMORY - 1:] > 0).astype(int)


def noisy_taps(taps, e, error_type):
    return {'none': taps, 'additive': taps + e, 'scaled': taps * (1 + e)}[error_type]


def training_data(taps, snr_db, error_type, rng):
    """50 blocks of 100 samples. Every 5 blocks share one noisy channel."""
    y, bits = [], []
    for _ in range(10):
        e = np.sqrt(0.1) * rng.standard_normal(MEMORY)
        subset = simulate(noisy_taps(taps, e, error_type), snr_db, 1, 500, rng)
        y.append(subset[0].reshape(5, BLOCK, 1))
        bits.append(subset[1].reshape(5, BLOCK))
    return np.concatenate(y), np.concatenate(bits)


def train_and_test(y, bits, y_test, bits_test, settings, test_after, seed, threads=0):
    """Train one network. Returns {epochs: error rate} and the seconds per epoch.

    settings     units, window, layers, batch (blocks per update), learn_rate
    test_after   the numbers of epochs after which the network is tested
    threads      CPU threads; 0 lets TensorFlow choose
    """
    tf.reset_default_graph()
    tf.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    detector = SBRNN_Detector(ModelConfig(hidden_size=settings['units'],
                                          numb_layers=settings['layers'], input_size=1))
    config = tf.ConfigProto(intra_op_parallelism_threads=threads,
                            inter_op_parallelism_threads=threads)
    config.gpu_options.allow_growth = True
    error_rates, seconds = {}, []
    with tf.Session(config=config) as session:
        session.run(tf.global_variables_initializer())
        for epoch in range(1, max(test_after) + 1):
            start = time.perf_counter()
            order = rng.permutation(len(y))
            for k in range(0, len(y), settings['batch']):
                b = order[k:k + settings['batch']]
                detector.train_on_samples(session, y[b], bits[b], settings['learn_rate'],
                                          settings['window'])
            seconds.append(time.perf_counter() - start)
            if epoch in test_after:
                # Block by block, because all blocks together need over 1 GB
                errors = sum(detector.test_on_sample(session, y_test[i:i + 1], bits_test[i:i + 1],
                                                     settings['window'])[1]
                             for i in range(len(y_test)))
                error_rates[epoch] = errors / bits_test.size
    # The first epoch also builds the graph, so it is left out of the time
    return error_rates, float(np.mean(seconds[1:]))
