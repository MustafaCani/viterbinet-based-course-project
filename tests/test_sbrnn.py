"""Check that the authors' SBRNN file runs here and learns our channel.

    python tests/test_sbrnn.py

Trains one small network on 5,000 samples at 8 dB with perfect CSI, then
compares it with classical Viterbi. The network settings are only for this test.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'reference_code' / 'SBRNN-Detector')]
import tf1_adapter                           # must come before SBRNN_TF
import numpy as np
import tensorflow as tf
from SBRNN_TF import ModelConfig, SBRNN_Detector

SNR_DB = 8
TAPS = np.exp(-0.5 * np.arange(4))
WINDOW = 10                                  # symbols that the network sees at once
rng = np.random.RandomState(1)
tf.set_random_seed(1)


def channel(num_blocks, length):
    """Received blocks and their symbols (0 or 1), as in simulate_isi.m."""
    s = 2 * rng.randint(0, 2, (num_blocks, length + 3)) - 1
    clean = sum(TAPS[k] * s[:, 3 - k:length + 3 - k] for k in range(4))
    y = 10 ** (SNR_DB / 20) * clean + rng.randn(num_blocks, length)
    return y[..., None], (s[:, 3:] > 0).astype(int)


def viterbi_errors(y, bits):
    """Errors of Algorithm 1 in one block, without its last three symbols."""
    j = np.arange(16)
    windows = 2 * (j[:, None] >> np.arange(4) & 1) - 1       # newest symbol first
    costs = 0.5 * (y - 10 ** (SNR_DB / 20) * windows @ TAPS) ** 2
    path, errors = np.zeros(16), 0
    for i in range(len(y)):
        path = np.minimum(path[j >> 1], path[(j >> 1) + 8]) + costs[i]
        if i >= 3:
            errors += (path.argmin() >= 8) != bits[i - 3]
    return errors


y_train, bits_train = channel(50, 100)
y_test, bits_test = channel(20, 1000)
detector = SBRNN_Detector(ModelConfig(hidden_size=40, input_size=1))
session = tf.Session()
session.run(tf.global_variables_initializer())

start = time.time()
for epoch in range(30):
    order = rng.permutation(50)
    for k in range(0, 50, 5):
        batch = order[k:k + 5]
        detector.train_on_samples(session, y_train[batch], bits_train[batch], 1e-3, WINDOW)
seconds = time.time() - start

_, errors = detector.test_on_sample(session, y_test, bits_test, WINDOW)
sbrnn = errors / bits_test.size
viterbi = sum(viterbi_errors(y, b) for y, b in zip(y_test, bits_test)) / bits_test.size
print('training one network: %.0f s' % seconds)
print('SER at %d dB: SBRNN %.4f, Viterbi %.4f' % (SNR_DB, sbrnn, viterbi))
assert sbrnn < 5 * viterbi, 'SBRNN has not learned the channel.'
print('sbrnn: test passed')
